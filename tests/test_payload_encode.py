"""The tensor payload encoder: the bytes it emits, and what it owns when it returns.

``encode_tensor_payloads`` stages CUDA tensors through pinned memory with non-blocking copies and
fills buffers it allocates without zeroing. Neither may change a byte of what crosses the wire, nor
the contract the single encoder's docstring sets out: an owned ``bytearray`` that pickles, written
in full and independent of its source by the time the call returns. Every test compares against
the encoder as it was before staging existed, kept here as ``_reference``.

The CPU half runs everywhere; the CUDA half is marked ``gpu`` and skips without a device.
"""

from __future__ import annotations

import pickle
import sys

import pytest
import torch

from interp_engine.vllm_capture import _payload
from interp_engine.vllm_capture._payload import (
    decode_tensor_payload,
    encode_payload_dict,
    encode_tensor_payload,
    encode_tensor_payloads,
)

DTYPES = [torch.bfloat16, torch.float16, torch.float32, torch.bool, torch.int64, torch.uint8]
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _reference(t: torch.Tensor) -> tuple[bytearray, tuple[int, ...], str]:
    """The encoder before pinned staging: a zeroed bytearray, one pageable copy into it."""
    src = t.detach()
    buf = bytearray(src.numel() * src.element_size())
    if buf:
        torch.frombuffer(buf, dtype=torch.uint8).view(src.dtype).reshape(tuple(src.shape)).copy_(src)
    return (buf, tuple(src.shape), str(src.dtype))


def _sample(dtype: torch.dtype, shape: tuple[int, ...], device: str = "cpu") -> torch.Tensor:
    g = torch.Generator().manual_seed(sum(shape) * 31 + len(str(dtype)))
    if dtype == torch.bool:
        t = torch.rand(shape, generator=g) > 0.5
    elif dtype in (torch.int64, torch.uint8):
        t = torch.randint(0, 200, shape, generator=g).to(dtype)
    else:
        t = torch.randn(shape, generator=g).to(dtype)
    return t.to(device)


def _cases(device: str) -> list[torch.Tensor]:
    out = []
    for dtype in DTYPES:
        out.append(_sample(dtype, (7, 33), device))
        out.append(_sample(dtype, (33, 7), device).t())  # non-contiguous
        out.append(_sample(dtype, (4, 10, 6), device)[:, ::3, 1:])  # strided, with an offset
        out.append(_sample(dtype, (0, 5), device))  # empty
    out.append(_sample(torch.float32, (), device))  # a scalar
    return out


def _assert_same(got: tuple, want: tuple) -> None:
    assert isinstance(got[0], bytearray)
    assert got[1:] == want[1:]
    assert bytes(got[0]) == bytes(want[0])


# --- CPU ------------------------------------------------------------------------------------


def test_cpu_bytes_are_the_old_encoders() -> None:
    cases = _cases("cpu")
    for t in cases:
        _assert_same(encode_tensor_payload(t), _reference(t))
    for got, t in zip(encode_tensor_payloads(cases), cases, strict=True):
        _assert_same(got, _reference(t))


def test_the_buffer_is_an_owned_bytearray_that_pickles() -> None:
    """Protocol 5 is what vLLM's engine-core-to-worker hop uses at tensor_parallel_size > 1."""
    t = torch.randn(3, 5).bfloat16()
    payload = encode_tensor_payload(t)
    assert type(payload[0]) is bytearray
    back = pickle.loads(pickle.dumps(payload, protocol=5))
    assert torch.equal(decode_tensor_payload(back), t)


def test_the_unzeroed_buffer_is_a_plain_bytearray_with_one_reference() -> None:
    """The ctypes allocation hands over a new reference: one more would leak every payload."""
    buf = _payload._owned_buffer(1 << 16)
    assert type(buf) is bytearray and len(buf) == 1 << 16
    assert sys.getrefcount(buf) == 2  # the name, and getrefcount's own argument
    buf[:] = b"\x01" * len(buf)  # writable, resizable like any bytearray
    buf.extend(b"x")
    assert len(buf) == (1 << 16) + 1


def test_the_dict_form_keeps_keys_and_order() -> None:
    tensors = {"resid_post.3": torch.randn(4, 6), "q.0": torch.randn(2, 8).half(), "e": torch.zeros(0, 3)}
    got = encode_payload_dict(tensors)
    assert list(got) == list(tensors)
    for key, t in tensors.items():
        _assert_same(got[key], _reference(t))


def test_the_threaded_host_copy_is_the_serial_one() -> None:
    """Above the inline threshold the staging copy is split into chunks across a pool."""
    src = torch.randint(0, 255, (3 * _payload._HOST_CHUNK_BYTES + 17,), dtype=torch.uint8)
    small = torch.randint(0, 255, (1000,), dtype=torch.uint8)
    dst, dst_small = torch.empty_like(src), torch.empty_like(small)
    _payload._Staging().copy_out([(dst, src), (dst_small, small)])
    assert torch.equal(dst, src) and torch.equal(dst_small, small)


# --- CUDA -----------------------------------------------------------------------------------


@pytest.mark.gpu
@gpu
def test_cuda_bytes_are_the_old_encoders() -> None:
    cases = _cases("cuda")
    for t in cases:
        _assert_same(encode_tensor_payload(t), _reference(t))
    for got, t in zip(encode_tensor_payloads(cases), cases, strict=True):
        _assert_same(got, _reference(t))


@pytest.mark.gpu
@gpu
def test_a_mixed_batch_spanning_several_flushes_and_the_size_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 1 MiB cap: the 600 KB tensors fill the stage and flush between them, the 3 MB ones are
    larger than the stage and stream through it in pieces (one strided, one not ending on a piece
    boundary), and the CPU one never touches the stage."""
    monkeypatch.setattr(_payload, "PINNED_STAGING_MIB", 1)
    monkeypatch.setattr(_payload, "_STAGING", _payload._Staging())
    cases = [
        _sample(torch.bfloat16, (300, 1000), "cuda"),
        _sample(torch.float32, (150, 1000), "cuda"),
        _sample(torch.float32, (750, 1000), "cuda"),  # 3 MB, over the cap
        _sample(torch.bfloat16, (1500, 1001), "cuda").t(),  # 3 MB, strided, not a whole number of pieces
        _sample(torch.float16, (1000, 300), "cuda").t(),
        _sample(torch.float32, (10, 10)),
        _sample(torch.bool, (0, 4), "cuda"),
        _sample(torch.int64, (37000,), "cuda"),
    ]
    for got, t in zip(encode_tensor_payloads(cases), cases, strict=True):
        _assert_same(got, _reference(t))
    stage = _payload._STAGING.buffer
    assert stage is not None and stage.is_pinned() and stage.numel() == 1 << 20


@pytest.mark.gpu
@gpu
def test_staging_off_is_the_pageable_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_payload, "PINNED_STAGING_MIB", 0)
    monkeypatch.setattr(_payload, "_STAGING", _payload._Staging())
    t = _sample(torch.bfloat16, (64, 128), "cuda")
    _assert_same(encode_tensor_payload(t), _reference(t))
    assert _payload._STAGING.buffer is None


@pytest.mark.gpu
@gpu
def test_the_payload_is_complete_and_detached_when_encode_returns() -> None:
    """The sync is the whole correctness story for a non-blocking copy. A long kernel queued first
    makes the DMA start late, so a missing wait would read the stage before it lands; the source is
    then overwritten on the same stream, and the stage reused by a second encode."""
    a = torch.randn(4096, 4096, device="cuda")
    srcs = [torch.randn(512, 2304, device="cuda").bfloat16() for _ in range(4)]
    want = [bytes(_reference(s)[0]) for s in srcs]
    for _ in range(8):
        a = a @ a / 64  # keeps the stream busy ahead of the copies
    payloads = encode_tensor_payloads(srcs)
    for s in srcs:
        s.fill_(7)
    encode_tensor_payloads([torch.zeros(512, 2304, device="cuda").bfloat16() for _ in range(4)])
    torch.cuda.synchronize()
    for got, w in zip(payloads, want, strict=True):
        assert bytes(got[0]) == w
