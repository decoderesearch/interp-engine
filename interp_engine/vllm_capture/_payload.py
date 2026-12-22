"""The wire format between this process and the vLLM worker: addresses and tensor payloads.

A leaf of the package -- everything else imports this, and it imports nothing from its
siblings -- because both directions of every ``collective_rpc`` call are expressed in these
two vocabularies, and there is nowhere else for them to live without a cycle.
"""

from __future__ import annotations

import ctypes
import os
import threading
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor

import torch

from interp_engine.address import Address, format_address, parse_address

# =============================================================================
# The wire grammar
#
# Both processes address a capture with the canonical address string (`resid_post.5`,
# `resid_post.5.stream-2`): it is what crosses `collective_rpc` in either direction, and what keys
# every worker-side store. Two properties are the reason, and both were absent from the
# `f"{name}:{layer}"` key it replaces:
#
# - **It is parsed, not split.** `rsplit(":", 1)` cannot fail, so an address carrying a coordinate
#   the worker does not know became a valid-looking *wrong* key -- the caller asks for one stream
#   and silently receives another. `parse_address` is total and rejects, and it distinguishes a
#   malformed key from ordinary version skew (`UnknownCoordinate`), which is the difference between
#   a bug in the sender and a client newer than its worker.
# - **One emitter.** The grammar lives in `interp_engine.address` and both sides import it, so the
#   client can no longer hand-rebuild a key the worker mints differently.
#
# Attention payloads ride the same grammar (`q.5`, `k.5`, `v.5`, `sinks.5`) via
# `attn_payload_key`, rather than the private `q:{layer}` namespace they used to occupy.
# =============================================================================

#: Roles in an attention-recompute payload. Not capture points -- these are the raw post-rope
#: tensors the client rebuilds the softmax from -- but they share the address grammar so that one
#: parser reads every key coming off the wire.
ATTN_PAYLOAD_ROLES = ("q", "k", "v", "sinks")


def attn_payload_key(role: str, layer: int) -> str:
    """Wire key for one attention-recompute tensor.

    Exists so the client stops hand-rebuilding what the worker mints: both call this.
    """
    return format_address(Address(role, int(layer)))


def hook_site(address: Address) -> Address:
    """The part of ``address`` that identifies a *hook*, dropping the coordinates that only slice.

    A stream is an axis of the tensor a hook already sees, not a second place to hook, so two
    requests wanting different streams of ``resid_post.5`` must share one handle. Keying the
    refcount by the site rather than by the address is what makes that true -- and is why the
    refcount stayed two-dimensional when the address grew a third coordinate. Getting this wrong is
    not a slow path but a correctness bug: releasing a per-stream handle would tear down a hook the
    other stream's request still needs.
    """
    return address.replace(stream=None)


def select_stream(t: torch.Tensor, stream: int, what: str) -> torch.Tensor:
    """Slice one residual stream out of a hyper-connection activation.

    vLLM flattens the batch away, so a multi-stream activation reaches a hook as ``[num_tokens,
    n_streams, width]`` where a conventional one is ``[num_tokens, width]``. Refusing on the
    two-dimensional case rather than passing the tensor through is the point: a trunk with one
    residual stream has no stream to select, and returning the whole thing would answer a question
    the caller did not ask, in the right shape.

    Takes the same axis as :meth:`~interp_engine.residual_basis.ResidualBasis.select_stream`
    (second-from-last) and exists beside it because a worker holds the raw vLLM model rather than an
    ``InterpModel``, so it has no basis to ask. The client refuses an unservable stream before the
    request is sent; this is the backstop that keeps a wrong axis from being indexed quietly.
    """
    if t.dim() != 3:
        raise ValueError(
            f"{what} asks for stream {stream}, but this activation is {tuple(t.shape)} -- one "
            "residual stream, with no stream axis to index. Streams exist only on a "
            "hyper-connection trunk (DeepSeek-V4's mHC)."
        )
    n_streams = t.shape[1]
    if not 0 <= stream < n_streams:
        raise ValueError(f"{what}: stream {stream} is out of range for a trunk carrying {n_streams}.")
    return t[:, stream, :]


_PAYLOAD_DTYPES = {
    "torch.float64": torch.float64,
    "torch.float32": torch.float32,
    "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
    "torch.int64": torch.int64,
    "torch.int32": torch.int32,
    "torch.bool": torch.bool,
    "torch.uint8": torch.uint8,
}


def encode_tensor_payload(t: torch.Tensor) -> tuple[bytearray, tuple[int, ...], str]:
    """Encode a tensor as ``(buffer, shape, dtype_str)``, where ``buffer`` holds its bytes.

    The buffer is untyped bytes; ``shape``/``dtype_str`` are what make them readable again, and
    :func:`decode_tensor_payload` puts them back. The reinterpretation to uint8 stays on the torch
    side and numpy is never involved, deliberately: ``Tensor.numpy()`` refuses bfloat16, which is
    the dtype most captures arrive in.

    **The buffer must own its bytes -- never a ``memoryview``**, however tempting the saved copy is.
    A payload meets two different serializers on its way, and they disagree about what a buffer is.
    The client-to-engine-core hop is msgpack, which takes any buffer; the engine-core-to-worker hop
    is ``pickle`` (vLLM's ``shm_broadcast``), and ``pickle.dumps`` of a ``memoryview`` raises
    ``TypeError: cannot pickle memoryview objects``. That second hop exists only at
    ``tensor_parallel_size > 1``, so a view passes every single-GPU test and then, on the first
    multi-GPU capture, raises in the worker's output thread rather than in the request -- taking the
    engine down for every request after it, not just the one that asked.

    Paying for that safety with a ``tobytes()`` would copy the payload twice, which at these sizes
    is not a rounding error: a vocab-sized lens read-out runs 125-500 MiB depending on vocab and
    dtype, and the second copy was measured at ~5.5 GB/s. So the buffer is allocated first and the
    tensor is copied *into* it, landing in the object that goes on the wire. (A CUDA tensor stops on
    the way in a reused pinned buffer, because a pageable device-to-host copy is the slow copy here;
    see the section below.) ``bytearray`` rather than ``bytes`` is what makes the buffer writable;
    both encode to a msgpack ``bin`` and pickle in-band, so the wire format is byte-for-byte what it
    was. Owning the bytes also settles the aliasing question a view raised, where a caller mutating
    its tensor during the ``await`` before the send would have changed what left the process.

    Handing vLLM a bare tensor or ndarray would be zero-copy, since its encoder stashes those in
    out-of-band frames -- but ``collective_rpc`` results are decoded untyped, and without the type
    information both come back as the raw ``[dtype, shape, buffer_index]`` triple instead of an array.
    Bytes are what survive that round trip, which is why this encodes by hand at all.

    Encoding several tensors? :func:`encode_tensor_payloads` shares one device sync between them.
    """
    return encode_tensor_payloads([t])[0]


# =============================================================================
# The device-to-host copy
#
# Measured on an RTX 5090 for 32 bf16 tensors of [512, 2304] (75 MB), at the one torch thread a
# vLLM worker runs with: the encoder took ~13.8 ms, and the device-to-host DMA was the small part of
# it (~1.5 ms into pinned memory). The rest was the host: `bytearray(n)` zero-fills memory the
# allocator has just mapped, so every 4 KiB page faults and is zeroed by the kernel (~7 ms on its
# own), and the pageable copy then goes through the driver's own staging, single-threaded. So:
#
# - **No zero fill.** `PyByteArray_FromStringAndSize(NULL, n)` allocates without writing, and the
#   copy below overwrites every byte before the buffer escapes. The page faults move into the copy.
# - **Pinned staging, non-blocking.** Every tensor's DMA is issued into one reused pinned buffer
#   before anything waits, then one event sync per device -- a batch pays one sync, not one each.
# - **The host copy is split across a few threads.** torch releases the GIL in `copy_`, so the
#   page faults of the fresh buffers are taken in parallel; a vLLM worker runs at one torch thread,
#   which is why torch's own intra-op parallelism does not do this.
#
# Together: ~7.5 ms for the batch above, and ~35 ms instead of ~60 ms for one 311 MB tensor. What is
# left is mostly faulting in fresh pages, which an owned buffer cannot avoid: glibc returns freed
# large blocks to the kernel, so every payload starts from unmapped memory.
#
# The stage is capped (`IE_PAYLOAD_PINNED_MIB`), so a tensor larger than it -- a vocab-wide lens
# read-out runs to hundreds of MB -- streams through in stage-sized pieces rather than pinning its
# whole size once.
# =============================================================================

#: The largest pinned staging buffer this process keeps, in MiB. 0 turns staging off, which leaves
#: the pageable copy straight into the owned buffer.
PINNED_STAGING_MIB = int(os.environ.get("IE_PAYLOAD_PINNED_MIB", "128"))
#: Host copies below this many bytes run inline: the thread hand-off costs more than it saves.
_THREADED_MIN_BYTES = 1 << 20
_HOST_CHUNK_BYTES = 1 << 20
_HOST_COPY_THREADS = 4
#: Each tensor starts at a multiple of this in the stage: a view must sit at a multiple of its element
#: size, and the DMA engine is happier on a wide boundary anyway.
_STAGE_ALIGN = 256


def _aligned(n: int) -> int:
    return -(-n // _STAGE_ALIGN) * _STAGE_ALIGN


def _uninitialized_bytearray_factory():
    try:
        new = ctypes.pythonapi.PyByteArray_FromStringAndSize
    except AttributeError:  # not CPython
        return None
    new.restype = ctypes.py_object
    new.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t]
    return new


_new_bytearray = _uninitialized_bytearray_factory()


def _owned_buffer(n: int) -> bytearray:
    """A ``bytearray`` of ``n`` bytes whose contents are garbage until the caller writes all of them."""
    if _new_bytearray is None:
        return bytearray(n)
    return _new_bytearray(None, n)


class _Staging:
    """One pinned host buffer, grown on demand up to the cap and reused, and a small copy pool."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.buffer: torch.Tensor | None = None
        self.pool: ThreadPoolExecutor | None = None

    def get(self, nbytes: int) -> torch.Tensor:
        """At least ``nbytes`` of pinned memory (never more than the cap). Grows in powers of two, so
        a worker re-pins only a handful of times however its batch sizes wander."""
        if self.buffer is None or self.buffer.numel() < nbytes:
            size = min(1 << max((nbytes - 1).bit_length(), 20), max(PINNED_STAGING_MIB << 20, nbytes))
            self.buffer = None  # release the old one before pinning the larger
            self.buffer = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        return self.buffer

    def copy_out(self, jobs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        """``dst.copy_(src)`` for each host pair, split across the pool when there is enough of it."""
        total = sum(src.numel() for _, src in jobs)
        if total < _THREADED_MIN_BYTES:
            for dst, src in jobs:
                dst.copy_(src)
            return
        pieces = [
            (dst[i : i + _HOST_CHUNK_BYTES], src[i : i + _HOST_CHUNK_BYTES])
            for dst, src in jobs
            for i in range(0, src.numel(), _HOST_CHUNK_BYTES)
        ]
        if self.pool is None:
            self.pool = ThreadPoolExecutor(_HOST_COPY_THREADS, thread_name_prefix="ie-payload-copy")
        for f in [self.pool.submit(dst.copy_, src) for dst, src in pieces]:
            f.result()


_STAGING = _Staging()


def _bytes_view(buf: bytearray, src: torch.Tensor) -> torch.Tensor:
    return torch.frombuffer(buf, dtype=torch.uint8).view(src.dtype).reshape(src.shape)


def encode_tensor_payloads(tensors: Iterable[torch.Tensor]) -> list[tuple[bytearray, tuple[int, ...], str]]:
    """:func:`encode_tensor_payload` for each of ``tensors``, in order, sharing one sync per batch.

    Every buffer is an owned ``bytearray``, fully written and independent of its tensor by the time
    this returns: the CUDA copies are waited for here, so a caller may overwrite or free the sources
    the moment it gets the payloads back. The bytes are exactly what the single encoder produces.
    """
    srcs = [t.detach() for t in tensors]
    sizes = [src.numel() * src.element_size() for src in srcs]
    out: list = [None] * len(srcs)
    staged: list[tuple[torch.Tensor, int, int]] = []  # (destination bytes, offset into the stage, nbytes)
    events: dict[torch.device, torch.cuda.Event] = {}
    offset = 0

    def flush(stage: torch.Tensor) -> None:
        nonlocal offset
        if staged:
            for event in events.values():
                event.synchronize()
            _STAGING.copy_out([(dst, stage[o : o + n]) for dst, o, n in staged])
        staged.clear()
        events.clear()
        offset = 0

    def issue(stage: torch.Tensor, dst: torch.Tensor, src: torch.Tensor, nbytes: int) -> None:
        nonlocal offset
        stage[offset : offset + nbytes].view(src.dtype).view(src.shape).copy_(src, non_blocking=True)
        staged.append((dst, offset, nbytes))
        # Re-recorded after each copy, so the event per device marks the last copy issued to it.
        events.setdefault(src.device, torch.cuda.Event()).record(torch.cuda.current_stream(src.device))
        offset += _aligned(nbytes)

    with _STAGING.lock:
        # Sized once, before any copy is issued: growing it mid-batch would drop copies in flight.
        want = min(
            sum(_aligned(n) for src, n in zip(srcs, sizes, strict=True) if src.is_cuda), PINNED_STAGING_MIB << 20
        )
        stage = _STAGING.get(want) if want else None
        for i, (src, nbytes) in enumerate(zip(srcs, sizes, strict=True)):
            buf = _owned_buffer(nbytes)
            out[i] = (buf, tuple(src.shape), str(src.dtype))
            if nbytes == 0:
                continue
            if stage is None or not src.is_cuda:
                # frombuffer aliases `buf`, so `copy_` writes the payload in place, de-striding as
                # it goes. Synchronous: the pageable path waits for the device on its own.
                _bytes_view(buf, src).copy_(src)
                continue
            dst = torch.frombuffer(buf, dtype=torch.uint8)
            if nbytes <= stage.numel():
                if offset + nbytes > stage.numel():
                    flush(stage)
                issue(stage, dst, src, nbytes)
                continue
            # Larger than the stage (a vocab-wide lens read-out): its bytes stream through in
            # stage-sized pieces, each waited for before the next overwrites it.
            flush(stage)
            flat = src.contiguous().reshape(-1).view(torch.uint8)
            step = stage.numel()
            for lo in range(0, nbytes, step):
                n = min(step, nbytes - lo)
                issue(stage, dst[lo : lo + n], flat[lo : lo + n], n)
                flush(stage)
        if stage is not None:
            flush(stage)
    return out


def encode_payload_dict(tensors: Mapping[str, torch.Tensor]) -> dict[str, tuple[bytearray, tuple[int, ...], str]]:
    """``{key: encode_tensor_payload(t)}``, batched through :func:`encode_tensor_payloads`."""
    keys = list(tensors)
    return dict(zip(keys, encode_tensor_payloads(tensors[k] for k in keys), strict=True))


def decode_tensor_payload(payload: tuple) -> torch.Tensor:
    """Inverse of :func:`encode_tensor_payload`. Accepts any buffer: ``bytes`` off the wire, or the
    ``bytearray`` the encoder produces when both ends are in this process.

    The ``bytearray`` is a real copy and is deliberate, not an oversight to optimize away later.
    ``torch.frombuffer`` over the immutable ``bytes`` that msgpack hands back would alias it, and the
    tensors this returns are handed to callers who may write in place -- which would be mutating a
    ``bytes`` object, plus a warning on every capture. One copy buys a normally writable tensor.
    """
    raw, shape, dtype_str = payload
    dtype = _PAYLOAD_DTYPES.get(dtype_str, torch.float32)
    if not len(raw):
        # `frombuffer` refuses an empty buffer, and an empty capture is a legitimate thing to send.
        return torch.empty(tuple(shape), dtype=dtype)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dtype).reshape(shape)


def decode_capture_payload(payload: dict[str, tuple]) -> dict[Address, torch.Tensor]:
    """Client-side: turn ``worker_collect_capture`` output back into tensors keyed by address.

    Parsing rather than splitting is the whole point. The key it replaced was read with
    ``rsplit(":", 1)``, which cannot fail: a worker one version ahead, emitting a coordinate this
    client has no field for, produced a plausible key for the *wrong* tensor instead of an error.
    :func:`~interp_engine.address.parse_address` is total, so that case raises
    :class:`~interp_engine.address.UnknownCoordinate` and says which coordinate it was.
    """
    out: dict[Address, torch.Tensor] = {}
    for key, tup in payload.items():
        out[parse_address(key)] = decode_tensor_payload(tup)
    return out
