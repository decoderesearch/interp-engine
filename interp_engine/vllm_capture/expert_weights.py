"""The expert weights the MoE rebuild multiplies by: one model-dtype view per block, whatever the checkpoint stores.

Everything downstream -- routing, the first GEMM, the family's activation, capture, steering -- sees
plain ``[2 * d_expert, d_model]`` / ``[d_model, d_expert]`` matrices from :class:`ExpertWeights` and never
asks how they were stored. There are two sources:

- **An unquantized block's own tensors.** A model-dtype ``w13_weight`` / ``w2_weight`` is the checkpoint's
  matrix stacked over experts; there is nothing to decode, and reading the checkpoint again would hold
  a second copy of every expert.
- **The checkpoint's safetensors, for anything quantized.** vLLM re-lays quantized experts per kernel
  and per GPU at load -- shuffled rows, swizzled block scales, Marlin repacks, exponents requantized
  for DeepGEMM -- and that layout changes between releases and cards. The checkpoint's layout is fixed
  by its format. So supporting a format is one decoder here, and a new kernel or GPU costs nothing.

A format is one pure function in :data:`DECODERS`, packed tensors and scales in, model dtype out, each
a library's own dequantizer where one exists. It is recognized by the tensors a layer's experts carry
(:func:`_detect`); a layer whose tensors match none is refused with what it does carry.

The packed tensors of the hooked layers are read once, on first use, onto the GPU where they fit next
to what vLLM has reserved and into pinned host memory where they do not; :func:`weight_cache_enabled`
additionally keeps every expert's decoded ``w13``.
"""

from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

# --- decoders: one per format, pure ------------------------------------------------------------------


def _nvfp4(
    packed: torch.Tensor, block_scale: torch.Tensor, amax: torch.Tensor, denominator: torch.Tensor
) -> torch.Tensor:
    """ModelOpt NVFP4 (Inkling 2): two e2m1 values a byte, one e4m3 scale per 16 along K, and a per-expert
    outer scale ``amax / denominator``. ``[n, N, K // 2]`` -> ``[n, N, K]``."""
    from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (  # pyright: ignore[reportMissingImports]
        dequantize_to_dtype,
    )

    outer = (amax.float() / denominator.float().reshape(())).reshape(-1)
    return torch.stack(
        [
            dequantize_to_dtype(
                packed[i], block_scale[i], outer[i : i + 1], torch.bfloat16, block_size=16, swizzle=False
            )
            for i in range(packed.shape[0])
        ]
    )


def _mxfp8(values: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    """OCP MXFP8: e4m3 values, one e8m0 (biased power of two) scale per 32 along K. ``[n, N, K]``."""
    n, rows, k = values.shape
    scale = torch.exp2(exponent.float() - 127.0).unsqueeze(-1)
    return (values.float().view(n, rows, k // 32, 32) * scale).view(n, rows, k).to(torch.bfloat16)


def _mxfp4(blocks: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    """OCP MXFP4 as gpt-oss stores it: ``[n, N, K // 32, 16]`` bytes of e2m1 pairs, one e8m0 scale per 32.
    transformers' own gpt-oss dequantizer, which returns ``[n, K, N]``; handed back as ``[n, N, K]``."""
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    return convert_moe_packed_tensors(blocks, exponent, dtype=torch.bfloat16).mT


def _fp8_block(weight: torch.Tensor, weight_scale_inv: torch.Tensor, block: tuple[int, int]) -> torch.Tensor:
    """FP8 with a scale per ``block`` tile (DeepSeek-V3, Qwen3 FP8): ``[n, N, K]`` e4m3, ``[n, N / bn, K / bk]``."""
    from transformers.integrations.finegrained_fp8 import _dequantize_fp8_weight

    return _dequantize_fp8_weight(weight, weight_scale_inv, list(block), torch.bfloat16)


def _dense(weight: torch.Tensor) -> torch.Tensor:
    """Unquantized experts, read from the checkpoint where the block's own copy is a shard (TP / EP)."""
    return weight


def _scaled(weight: torch.Tensor, weight_scale: torch.Tensor, block: tuple[int, int] | None = None) -> torch.Tensor:
    """compressed-tensors ``float-quantized`` / ``int-quantized`` (FP8 or INT8 values times a scale): the
    scale is per tensor (``[n]``), per output channel (``[n, N, 1]``), or per tile or group
    (``[n, N / bn, K / bk]``, broadcast over each tile; ``block`` is the tile, from the config, which the
    shapes alone cannot give when the last tile is partial)."""
    w = weight.float()
    n, rows, cols = w.shape
    scale = weight_scale.float()
    if scale.dim() < 3:
        scale = scale.reshape(n, 1, 1)
    elif scale.shape[-1] > 1:
        bn, bk = block or (-(-rows // scale.shape[1]), -(-cols // scale.shape[2]))
        scale = scale.repeat_interleave(bn, 1)[:, :rows].repeat_interleave(bk, 2)[:, :, :cols]
    return w * scale


def _affine(
    q: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor | None, g_idx: torch.Tensor | None
) -> torch.Tensor:
    """``(q - zero) * scale`` for integer weights ``q [n, N, K]`` with a scale (and zero) per group of input
    columns, ``[n, N, G]``: column ``k`` is in group ``g_idx[k]``, or ``k // ceil(K / G)`` without one."""
    n, rows, cols = q.shape
    scale = scale.float()
    if scale.dim() < 3:
        scale = scale.reshape(n, 1, 1)
    groups = scale.shape[-1]
    by_column = torch.arange(cols, device=q.device) // -(-cols // groups)
    g = by_column if g_idx is None else g_idx.to(q.device).long()
    g = g.reshape(-1, 1, cols).expand(n, scale.shape[1], cols)
    w = q.float()
    if zero is not None:
        w = w - torch.gather(zero.float(), 2, g[:, :1].expand(n, zero.shape[1], cols))
    return w * torch.gather(scale, 2, g)


def _int_packed(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_zero_point: torch.Tensor | None = None,
    weight_g_idx: torch.Tensor | None = None,
    *,
    bits: int = 4,
    symmetric: bool = True,
) -> torch.Tensor:
    """compressed-tensors ``pack-quantized`` (llm-compressor's W4A16 / W8A16, and most Hub "AWQ" repos made
    with it): ``bits``-wide ints packed into int32 along K, a scale per group (or channel), a packed zero
    point when asymmetric, and ``g_idx`` with group act-order. compressed-tensors' own unpacker."""
    from compressed_tensors.compressors.pack_quantized.helpers import (  # pyright: ignore[reportMissingImports]
        unpack_from_int32,
    )

    n, rows, words = weight_packed.shape
    cols = words * 32 // bits
    q = unpack_from_int32(weight_packed, bits, torch.Size((n, rows, cols)))
    zero = None
    if weight_zero_point is not None and not symmetric:
        zero = unpack_from_int32(weight_zero_point, bits, torch.Size((n, rows, weight_scale.shape[-1])), packed_dim=0)
    return _affine(q, weight_scale, zero, weight_g_idx)


def _unpack_int32(t: torch.Tensor, bits: int) -> torch.Tensor:
    """``[..., W]`` int32 -> ``[..., W, 32 // bits]``: value ``i`` of each word from bit ``i * bits`` (GPTQ, AWQ)."""
    shifts = torch.arange(0, 32, bits, device=t.device, dtype=torch.int32)
    return (t.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)


def _gptq(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor | None = None,
    *,
    bits: int = 4,
    zero_offset: int = 1,
) -> torch.Tensor:
    """GPTQ (AutoGPTQ / GPTQModel): ``qweight [n, K * bits / 32, N]`` packed along K, ``qzeros
    [n, G, N * bits / 32]`` packed along N, ``scales [n, G, N]``, ``g_idx [n, K]`` (act order). The v1
    format stores each zero point minus one (``zero_offset``); ``gptq_v2`` stores it as is."""
    n, words, rows = qweight.shape
    q = _unpack_int32(qweight.transpose(1, 2), bits).reshape(n, rows, -1)
    zero = _unpack_int32(qzeros, bits).reshape(n, qzeros.shape[1], -1)[..., :rows] + zero_offset
    return _affine(q, scales.transpose(1, 2), zero.transpose(1, 2), g_idx)


#: AutoAWQ packs the eight 4-bit columns of a word in the order 0 2 4 6 1 3 5 7; this undoes it.
_AWQ_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)


def _awq(qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """AutoAWQ GEMM: ``qweight [n, K, N / 8]`` and ``qzeros [n, G, N / 8]`` packed along N in AWQ's
    interleaved order, ``scales [n, G, N]``. Always 4-bit, always with zero points."""
    order = torch.tensor(_AWQ_ORDER, device=qweight.device)

    def unpack(t: torch.Tensor) -> torch.Tensor:
        return _unpack_int32(t, 4).index_select(-1, order).reshape(*t.shape[:-1], -1)

    return _affine(unpack(qweight).transpose(1, 2), scales.transpose(1, 2), unpack(qzeros).transpose(1, 2), None)


def _nvfp4_global(packed: torch.Tensor, block_scale: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """NVFP4 stored one tensor per expert: e2m1 pairs, an e4m3 scale per 16, and one multiplier per expert."""
    from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (  # pyright: ignore[reportMissingImports]
        dequantize_to_dtype,
    )

    g = global_scale.float().reshape(-1)
    return torch.stack(
        [
            dequantize_to_dtype(packed[i], block_scale[i], g[i : i + 1], torch.bfloat16, block_size=16, swizzle=False)
            for i in range(packed.shape[0])
        ]
    )


def _nvfp4_modelopt(weight: torch.Tensor, weight_scale: torch.Tensor, weight_scale_2: torch.Tensor) -> torch.Tensor:
    """ModelOpt NVFP4 per expert (e.g. nvidia/Qwen3-30B-A3B-NVFP4): the second-level scale multiplies."""
    return _nvfp4_global(weight, weight_scale, weight_scale_2)


def _nvfp4_ct(
    weight_packed: torch.Tensor, weight_scale: torch.Tensor, weight_global_scale: torch.Tensor
) -> torch.Tensor:
    """compressed-tensors ``nvfp4-pack-quantized``: the global scale divides."""
    return _nvfp4_global(weight_packed, weight_scale, 1.0 / weight_global_scale.float())


def _mxfp8_ct(weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """MXFP8 stored per expert (compressed-tensors ``mxfp8-quantized``, AutoRound's MXFP8): e4m3 ``weight``
    and a uint8 e8m0 ``weight_scale`` per 32 along K -- :func:`_mxfp8` under the argument names it is saved with."""
    return _mxfp8(weight, weight_scale)


def _mxfp4_ct(weight_packed: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """MXFP4 stored per expert (compressed-tensors ``mxfp4-pack-quantized``, AutoRound ``auto_round:llm_compressor``):
    ``[n, N, K // 2]`` e2m1 pairs, low nibble first, and a uint8 e8m0 scale per 32 -- gpt-oss's blocks, flat."""
    n, rows, half = weight_packed.shape
    return _mxfp4(weight_packed.reshape(n, rows, half // 16, 16), weight_scale)


def _bnb4(
    weight: torch.Tensor,
    absmax: torch.Tensor,
    quant_map: torch.Tensor,
    nested_absmax: torch.Tensor | None = None,
    nested_quant_map: torch.Tensor | None = None,
    offset: torch.Tensor | None = None,
    *,
    shape: tuple[int, int],
    blocksize: int = 64,
    nested_blocksize: int = 256,
) -> torch.Tensor:
    """bitsandbytes 4-bit (NF4 or FP4) as transformers saves it: the row-major ``shape`` matrix flattened, two
    codes a byte (high nibble first), each code an index into the 16-entry ``quant_map`` (the NF4 or FP4
    codebook, saved with the weight), times the ``absmax`` of its block of ``blocksize``. With double
    quantization ``absmax`` is itself uint8 codes into ``nested_quant_map`` times a ``nested_absmax`` per
    ``nested_blocksize``, plus ``offset``. ``weight [n, numel / 2, 1]`` -> ``[n, *shape]``."""
    n = weight.shape[0]
    rows, cols = shape
    b = weight.reshape(n, -1).to(torch.int64)
    codes = torch.stack([b >> 4, b & 0xF], dim=-1).reshape(n, -1)[:, : rows * cols]
    values = torch.gather(quant_map.float().reshape(n, -1), 1, codes)
    if nested_absmax is not None:
        assert nested_quant_map is not None
        nested = nested_absmax.float().reshape(n, -1).repeat_interleave(nested_blocksize, 1)[:, : absmax.shape[-1]]
        scale = torch.gather(nested_quant_map.float().reshape(n, -1), 1, absmax.reshape(n, -1).long()) * nested
        if offset is not None:
            scale = scale + offset.float().reshape(n, 1)
    else:
        scale = absmax.float().reshape(n, -1)
    return (values * scale.repeat_interleave(blocksize, 1)[:, : rows * cols]).reshape(n, rows, cols)


def _bnb8(weight: torch.Tensor, SCB: torch.Tensor, weight_format: torch.Tensor | None = None) -> torch.Tensor:  # noqa: N803
    """bitsandbytes LLM.int8: int8 ``weight [n, N, K]`` times its row's absmax ``SCB [n, N]`` over 127."""
    if weight_format is not None and bool((weight_format != 0).any()):
        raise NotImplementedError("expert_act: a bitsandbytes int8 weight in a tiled layout (only 'row' is read)")
    return weight.float() * (SCB.float().unsqueeze(-1) / 127.0)


#: HQQ's packings: ``(bits, bits used per word)``; a word holds ``used // bits`` values, the first in its top bits.
_HQQ_PACKING = {"8bit_u8": (8, 8), "4bit_u8": (4, 8), "2bit_u8": (2, 8), "1bit_u8": (1, 8), "3bit_32": (3, 30)}


def _hqq(
    W_q: torch.Tensor,  # noqa: N803
    scale: torch.Tensor,
    zero: torch.Tensor,
    *,
    shape: tuple[int, ...],
    packing: str,
) -> torch.Tensor:
    """HQQ (transformers' ``HqqConfig``): the matrix reshaped into groups (a row per group when ``axis`` is 1, a
    column per group when it is 0), quantized to ``(W - zero) / scale`` and bit-packed by stacking slices of
    rows into one word: value ``i`` of a word is row ``i * R`` of the unpacked ``[len(words) * k, cols]``.
    ``W_q [n, R, C]`` -> ``[n, *shape]``, as hqq's ``Quantizer.dequantize``."""
    if packing not in _HQQ_PACKING:
        raise NotImplementedError(f"expert_act: HQQ packing {packing!r}")
    bits, used = _HQQ_PACKING[packing]
    n = W_q.shape[0]
    if W_q.is_floating_point():  # ``view_as_float``: the packed words viewed as the compute dtype
        W_q = W_q.view(torch.int32 if packing == "3bit_32" else torch.uint8)
    words = W_q.to(torch.int32)
    q = torch.cat([(words >> (used - bits * (i + 1))) & ((1 << bits) - 1) for i in range(used // bits)], dim=1)
    numel = 1
    for d in shape:
        numel *= d
    # 3-bit pads the rows to a multiple of ten; every packing keeps the width, so the rows are what is left.
    w = (q[:, : numel // q.shape[2]].float() - zero.float()) * scale.float()
    return w.reshape(n, *shape)


DECODERS = {
    "nvfp4": _nvfp4,
    "mxfp8": _mxfp8,
    "mxfp4": _mxfp4,
    "fp8_block": _fp8_block,
    "nvfp4_modelopt": _nvfp4_modelopt,
    "nvfp4_ct": _nvfp4_ct,
    "int_packed": _int_packed,
    "gptq": _gptq,
    "awq": _awq,
    "scaled": _scaled,
    "mxfp8_ct": _mxfp8_ct,
    "mxfp4_ct": _mxfp4_ct,
    "bnb4": _bnb4,
    "bnb8": _bnb8,
    "hqq": _hqq,
    "dense": _dense,
}

_BNB4_OPTIONAL = (
    "weight.nested_absmax",
    "weight.nested_quant_map",
    "weight.quant_state.bitsandbytes__nf4",
    "weight.quant_state.bitsandbytes__fp4",
)

#: Formats whose projections are one set of tensors per expert, gate and up apart, as transformers saves
#: them: ``(format, suffixes every expert has, suffixes it may have)``, tried in order, first match wins.
#: The suffixes are the decoder's argument names, as :func:`_expert_args` hands them over.
_PER_EXPERT = (
    ("bnb4", ("weight", "weight.absmax", "weight.quant_map"), _BNB4_OPTIONAL),
    ("bnb8", ("weight", "SCB"), ("weight_format",)),
    ("hqq", ("W_q", "scale", "zero", "shape", "packing"), ("view_as_float",)),
    ("fp8_block", ("weight", "weight_scale_inv"), ()),
    ("nvfp4_ct", ("weight_packed", "weight_scale", "weight_global_scale"), ()),
    ("mxfp4_ct", ("weight_packed", "weight_scale"), ()),  # a uint8 (e8m0) scale; else int_packed
    ("mxfp8_ct", ("weight", "weight_scale"), ()),  # a uint8 (e8m0) scale; else scaled
    ("int_packed", ("weight_packed", "weight_scale"), ("weight_zero_point", "weight_g_idx")),
    ("nvfp4_modelopt", ("weight", "weight_scale", "weight_scale_2"), ()),
    ("qweight", ("qweight", "qzeros", "scales"), ("g_idx",)),  # GPTQ or AWQ, by the config
    ("scaled", ("weight", "weight_scale"), ()),
    ("dense", ("weight",), ()),
)


# --- which checkpoint, and where a layer's experts are in it -----------------------------------------

_CHECKPOINT: dict[str, Any] = {}


def remember_checkpoint(worker: Any) -> None:
    """Note, at load, where this worker's weights came from and each MoE block's name in the module tree.

    Called from ``Worker.load_model``: a block knows neither its own name (Inkling 2's) nor the
    checkpoint it was loaded from, and by the time a hook builds an adapter there is no worker to ask.
    """
    from interp_engine.vllm_capture._tree import _worker_model

    cfg = worker.model_runner.model_config
    _CHECKPOINT.update(
        model=cfg.model,
        revision=cfg.revision,
        download_dir=getattr(worker.load_config, "download_dir", None),
        gpu_memory_utilization=float(
            getattr(getattr(worker, "cache_config", None), "gpu_memory_utilization", 0.0) or 0.0
        ),
        dtype=getattr(cfg, "dtype", torch.bfloat16),
        # Its ``num_gpu_blocks`` is set when the worker allocates the KV cache (see ``spare_gpu_bytes``).
        cache_config=getattr(worker, "cache_config", None),
        kv_extended=False,
    )
    watch_kv_extension(worker)
    for name, module in _worker_model(worker).named_modules():
        module.__dict__["_ie_module_name"] = name


def watch_kv_extension(worker: Any) -> None:
    """Note when ``worker`` commits the final size of an extensible KV cache (``extend_kv_cache``).

    With vLLM's extensible KV cache (the default on CUDA since 0.35) ``initialize_from_config`` sets
    ``num_gpu_blocks`` to a provisional count of a block or two, vLLM's warmup and graph capture run,
    and only then does ``extend_kv_cache`` size the cache from the memory still free. A decoded-weight
    cache taken in between comes out of the KV cache. On Inkling-2-Mini with ``expert_act`` declared
    at all 48 visits that was every MoE layer's ``w13`` in bf16, ~30 GiB, and the KV cache came out at
    10,368 tokens instead of 43,373 (RTX PRO 6000, gpu_memory_utilization 0.90).
    """
    extend = getattr(worker, "extend_kv_cache", None)
    if extend is None or getattr(extend, "_ie_watched", False):
        return

    def extend_kv_cache(*args: Any, **kwargs: Any) -> Any:
        out = extend(*args, **kwargs)
        _CHECKPOINT["kv_extended"] = True
        return out

    extend_kv_cache._ie_watched = True  # type: ignore[attr-defined]
    worker.extend_kv_cache = extend_kv_cache


def _checkpoint_dir() -> str:
    """The local folder the worker's weights were loaded from: the path given, or its Hugging Face cache
    snapshot (offline: vLLM downloaded it before loading)."""
    model = _CHECKPOINT.get("model")
    if model is None:
        raise NotImplementedError("expert weights: the worker did not record which checkpoint it loaded")
    if str(model).lower().endswith(".gguf"):
        raise NotImplementedError(
            "expert_act: GGUF checkpoints have no decoder (their experts are llama.cpp block quants in one file, "
            "not safetensors); load the safetensors release of the model"
        )
    if os.path.isdir(model):
        return model
    from huggingface_hub import try_to_load_from_cache

    config = try_to_load_from_cache(
        model, "config.json", cache_dir=_CHECKPOINT.get("download_dir"), revision=_CHECKPOINT.get("revision")
    )
    if not isinstance(config, str):
        raise NotImplementedError(f"expert weights: {model!r} is not in the local Hugging Face cache")
    return os.path.dirname(config)


def _weight_map(root: str) -> dict[str, str]:
    """``{tensor name: safetensors file}`` of the checkpoint at ``root``; read once per process."""
    if _CHECKPOINT.get("weight_map_root") != root:
        _CHECKPOINT.update(weight_map_root=root, weight_map=_read_weight_map(root))
    return _CHECKPOINT["weight_map"]


def _read_weight_map(root: str) -> dict[str, str]:
    index = glob.glob(os.path.join(root, "*.safetensors.index.json"))
    if index:
        files = json.loads(Path(index[0]).read_text())["weight_map"]
        return {k: os.path.join(root, v) for k, v in files.items()}
    from safetensors import safe_open

    out = {}
    for path in glob.glob(os.path.join(root, "*.safetensors")):
        with safe_open(path, "pt") as fh:
            out.update(dict.fromkeys(fh.keys(), path))
    return out


def _layer_index(block: Any) -> int:
    name = block.__dict__.get("_ie_module_name") or getattr(block, "layer_name", "")
    found = re.findall(r"(?:^|\.)layers\.(\d+)\.", name + ".")
    if not found:
        raise NotImplementedError(f"expert weights: cannot tell which layer {type(block).__name__} ({name!r}) is")
    return int(found[-1])


def _experts_prefix(weights: dict[str, str], layer: int) -> str:
    """The one ``...layers.{layer}...experts.`` prefix the checkpoint keeps this layer's experts under."""
    pattern = re.compile(rf"^(.*(?:^|\.)layers\.{layer}\.(?:.*\.)?experts\.)")
    found = {m.group(1) for k in weights if (m := pattern.match(k))}
    if len(found) != 1:
        raise NotImplementedError(f"expert weights: {len(found)} expert groups at layer {layer} in the checkpoint")
    return found.pop()


# --- one block's experts -----------------------------------------------------------------------------


@dataclass
class _Packed:
    """One projection as stored: each part is a decoder's arguments, stacked over the ``n`` experts (an
    argument without that leading dimension is shared by all of them). Parts are decoded apart and
    concatenated along the rows: a per-expert checkpoint's gate and up, which carry their own scales."""

    fmt: str
    n: int
    parts: list[list[torch.Tensor]]
    extra: tuple = ()
    #: Per-expert formats: the decoder's argument names for each part's tensors, and its settings.
    keys: tuple[str, ...] = ()
    settings: dict = field(default_factory=dict)
    dtype: torch.dtype = torch.bfloat16

    def decode(self, ids: int | torch.Tensor, device: torch.device) -> torch.Tensor:
        """``[len(ids), rows, cols]`` in the model dtype; an int is one expert, ``[1, rows, cols]``."""
        out = []
        for args in self.parts:
            moved = [self._pick(a, ids).to(device, non_blocking=True) for a in args]
            if self.keys:
                out.append(DECODERS[self.fmt](**dict(zip(self.keys, moved)), **self.settings))
            else:
                out.append(DECODERS[self.fmt](*moved, *self.extra))
        return torch.cat(out, dim=-2).to(self.dtype)

    def _pick(self, a: torch.Tensor, ids: int | torch.Tensor) -> torch.Tensor:
        if a.dim() == 0 or a.shape[0] != self.n:
            return a
        return a[ids : ids + 1] if isinstance(ids, int) else a[ids.to(a.device)]


@dataclass
class ExpertWeights:
    """A block's routed experts as the rebuild reads them (see the module docstring).

    ``w13(e)`` is ``[2 * d_expert, d_model]`` with rows in the order the family's activation reads them;
    ``w2(e)`` is ``[d_model, d_expert]``; the biases are ``[2 * d_expert]`` / ``[d_model]`` or None.
    """

    n_experts: int
    d_expert: int
    d_model: int
    _w13: torch.Tensor | _Packed
    _w2: torch.Tensor | _Packed
    b13: torch.Tensor | None = None
    b2: torch.Tensor | None = None
    device: torch.device = field(default_factory=lambda: torch.device("cuda"))
    _w13_cache: torch.Tensor | None = None
    #: An unquantized block whose live ``w13`` is ``[up; gate]`` (see :func:`from_block`).
    up_first: bool = False

    @property
    def quantized(self) -> bool:
        return isinstance(self._w13, _Packed)

    def _cached(self) -> bool:
        """Whether to keep every expert's decoded ``w13``: always, never, or (by default) when it fits."""
        mode = _WEIGHT_CACHE[0]
        if mode != "auto" or self._w13_cache is not None:
            return mode == "on" or (mode == "auto" and self._w13_cache is not None)
        if self.__dict__.get("_cache_declined") or self.device.type != "cuda":
            return False
        if _CHECKPOINT.get("cache_config") is not None and not kv_cache_allocated():
            # vLLM's profiling forward (a static tap's first call): whatever is kept now comes out of the
            # KV cache. Not decided yet -- the next call after the KV cache exists decides.
            return False
        need = self.n_experts * 2 * self.d_expert * self.d_model * 2
        if spare_gpu_bytes(self.device) > need + 2 * _GPU_HEADROOM:
            return True
        self.__dict__["_cache_declined"] = True
        return False

    def w13(self, expert: int) -> torch.Tensor:
        if isinstance(self._w13, torch.Tensor):
            return _gate_up(self._w13[expert]) if self.up_first else self._w13[expert]
        if self._cached():
            return self.w13_bank_all()[expert]
        return self._w13.decode(int(expert), self.device)[0]

    def w13_bank(self, ids: torch.Tensor) -> torch.Tensor:
        """``[len(ids), 2 * d_expert, d_model]`` for sorted ``ids``; a view where the experts are consecutive."""
        if isinstance(self._w13, torch.Tensor):
            lo, hi = int(ids[0]), int(ids[-1]) + 1
            bank = self._w13[lo:hi] if hi - lo == ids.numel() else self._w13[ids]
            return _gate_up(bank) if self.up_first else bank
        if self._cached():
            return self.w13_bank_all()[ids]
        return self._w13.decode(ids, self.device)

    def w13_bank_all(self) -> torch.Tensor:
        if self._w13_cache is None:
            assert isinstance(self._w13, _Packed)
            chunks = [torch.arange(lo, min(lo + 16, self.n_experts)) for lo in range(0, self.n_experts, 16)]
            self._w13_cache = torch.cat([self._w13.decode(ids, self.device) for ids in chunks])
        return self._w13_cache

    def drop_cache(self) -> int:
        cache, self._w13_cache = self._w13_cache, None
        self.__dict__.pop("_cache_declined", None)
        return 0 if cache is None else cache.numel() * cache.element_size()

    def w2(self, expert: int) -> torch.Tensor:
        if isinstance(self._w2, torch.Tensor):
            return self._w2[expert]
        return self._w2.decode(int(expert), self.device)[0]


def from_block(
    w13: torch.Tensor,
    w2: torch.Tensor,
    b13: torch.Tensor | None,
    b2: torch.Tensor | None,
    *,
    up_first: bool = False,
) -> ExpertWeights:
    """An unquantized block's own stacks: ``w13 [E, 2 * d_expert, d_model]``, ``w2 [E, d_model, d_expert]``.

    ``up_first``: the halves of ``w13`` are ``[up; gate]`` (vLLM's FlashInfer CUTLASS layout); they are
    put back per expert as they are read, rather than copying every expert's matrix once.
    """
    return ExpertWeights(w13.shape[0], w2.shape[-1], w2.shape[1], w13, w2, b13, b2, w13.device, up_first=up_first)


def _gate_up(w13: torch.Tensor) -> torch.Tensor:
    """``[..., 2 * d, K]`` stored ``[up; gate]`` -> ``[gate; up]`` (a copy)."""
    up, gate = w13.chunk(2, dim=-2)
    return torch.cat([gate, up], dim=-2)


def checkpoint_format(block: Any) -> str:
    """The format ``block``'s experts are stored in, from the checkpoint's index and headers only.

    Raises NotImplementedError, naming the tensors found, when the format has no decoder.
    """
    found = block.__dict__.get("_ie_checkpoint_experts")
    if found is None:
        weights = _weight_map(_checkpoint_dir())
        found = (*_detect(weights, _experts_prefix(weights, _layer_index(block))), weights)
        block.__dict__["_ie_checkpoint_experts"] = found
    return found[0]


def from_checkpoint(block: Any, device: torch.device) -> ExpertWeights:
    """The quantized experts of ``block`` (a vLLM MoE module), read from the checkpoint it was loaded from."""
    checkpoint_format(block)
    fmt, names, weights = block.__dict__["_ie_checkpoint_experts"]
    tensors = _read(weights, names)
    w13, w2, b13, b2 = _assemble(fmt, names, tensors)
    _place([t for p in (w13, w2) for args in p.parts for t in args], device)
    d_model, d_expert = w2.decode(0, device).shape[1:]
    to = lambda t: None if t is None else t.to(device)  # noqa: E731
    return ExpertWeights(w2.n, d_expert, d_model, w13, w2, to(b13), to(b2), device)


def _detect(weights: dict[str, str], p: str) -> tuple[str, dict[str, list[str]]]:
    """``(format, {projection: tensor names})`` from what the checkpoint holds under ``p``."""
    have = set(weights)
    if p + "w13_weight_amax" in have:
        sfx = ("weight", "weight_scale", "weight_amax", "weight_outer_scale_denominator")
        return "nvfp4", {w: [f"{p}{w}_{s}" for s in sfx] for w in ("w13", "w2")}
    if p + "w13_weight_scale" in have and _dtype(weights, p + "w13_weight") == "F8_E4M3":
        return "mxfp8", {w: [f"{p}{w}_weight", f"{p}{w}_weight_scale"] for w in ("w13", "w2")}
    if p + "gate_up_proj_blocks" in have:
        return "mxfp4", {
            "w13": [p + "gate_up_proj_blocks", p + "gate_up_proj_scales"],
            "w2": [p + "down_proj_blocks", p + "down_proj_scales"],
            "b13": [p + "gate_up_proj_bias"] if p + "gate_up_proj_bias" in have else [],
            "b2": [p + "down_proj_bias"] if p + "down_proj_bias" in have else [],
        }
    for gate, up, down in (("gate_proj", "up_proj", "down_proj"), ("w1", "w3", "w2")):
        first = f"{p}0.{gate}."
        for fmt, needed, optional in _PER_EXPERT:
            if not all(first + k in have for k in needed):
                continue
            if fmt in ("scaled", "dense"):
                kind = _dtype(weights, first + "weight")
                if (fmt == "dense") != (kind in ("BF16", "F16", "F32")):
                    continue
            if fmt in ("mxfp4_ct", "mxfp8_ct") and _dtype(weights, first + "weight_scale") != "U8":
                continue
            if fmt == "qweight":
                fmt = _int4_method()
            keys = (*needed, *(k for k in optional if first + k in have))
            n = 1 + max(int(m.group(1)) for k in have if (m := re.match(rf"{re.escape(p)}(\d+)\.", k)))
            per = {w: [f"{p}{e}.{w}.{s}" for e in range(n) for s in keys] for w in (gate, up, down)}
            return fmt, {"gate": per[gate], "up": per[up], "w2": per[down]}
    found = sorted(
        {k[len(p) :].split(".", 1)[-1] if k[len(p) :][:1].isdigit() else k[len(p) :] for k in have if k.startswith(p)}
    )
    raise NotImplementedError(
        f"expert_act: no decoder for this checkpoint's experts (under {p!r}: {', '.join(found[:8])}). "
        f"Known formats: {', '.join(DECODERS)}, and unquantized"
    )


def _dtype(weights: dict[str, str], name: str) -> str:
    from safetensors import safe_open

    with safe_open(weights[name], "pt") as fh:
        return fh.get_slice(name).get_dtype()


def _read(weights: dict[str, str], names: dict[str, list[str]]) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    wanted = [n for group in names.values() for n in group]
    out: dict[str, torch.Tensor] = {}
    for path in sorted({weights[n] for n in wanted}):
        with safe_open(path, "pt") as fh:
            for n in wanted:
                if weights[n] == path:
                    out[n] = fh.get_tensor(n)
    return out


def _assemble(fmt: str, names: dict[str, list[str]], t: dict[str, torch.Tensor]) -> tuple:
    """``(w13, w2, b13, b2)``: the packed projections and the biases, from the tensors :func:`_detect` named."""
    if "gate" in names:
        expert0 = names["gate"][0].rsplit(".", 1)[0]  # every format's first suffix is one word
        suffixes = [k[len(expert0) + 1 :] for k in names["gate"] if k.startswith(expert0 + ".")]
        per = len(suffixes)
        n = len(names["gate"]) // per
        dtype = _CHECKPOINT.get("dtype", torch.bfloat16)

        def group(g: str) -> tuple[tuple[str, ...], list[torch.Tensor], dict]:
            experts = [
                _expert_args(fmt, dict(zip(suffixes, (t[k] for k in names[g][e * per : (e + 1) * per]))))
                for e in range(n)
            ]
            keys = tuple(experts[0][0])
            return keys, [torch.stack([args[k] for args, _ in experts]) for k in keys], experts[0][1]

        def packed(*groups: str) -> _Packed:
            done = [group(g) for g in groups]
            settings = {**_settings(fmt), **done[0][2]}
            return _Packed(fmt, n, [d[1] for d in done], keys=done[0][0], settings=settings, dtype=dtype)

        w13, w2 = packed("gate", "up"), packed("w2")
        if fmt == "gptq":
            # The width is in the shapes: ``qweight [K * bits / 32, N]``, and gate's K is down's N. Read it
            # there rather than from the config, which a mixed-precision export (per-layer bits) overrides.
            d_expert, d_model = w13.parts[0][0].shape[-1], w2.parts[0][0].shape[-1]
            w13.settings["bits"] = w13.parts[0][0].shape[1] * 32 // d_model
            w2.settings = {**w2.settings, "bits": w2.parts[0][0].shape[1] * 32 // d_expert}
        return w13, w2, None, None
    n = t[names["w13"][0]].shape[0]
    if fmt == "mxfp4":
        bias = lambda g: t[names[g][0]] if names[g] else None  # noqa: E731
        return (
            _Packed(fmt, n, [[t[k] for k in names["w13"]]]),
            _Packed(fmt, n, [[t[k] for k in names["w2"]]]),
            bias("b13"),
            bias("b2"),
        )
    return _Packed(fmt, n, [[t[k] for k in names["w13"]]]), _Packed(fmt, n, [[t[k] for k in names["w2"]]]), None, None


def _quant_config() -> dict:
    cfg = json.loads(Path(_checkpoint_dir(), "config.json").read_text())
    return cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config") or {}


def _block_size() -> tuple[int, int]:
    bn, bk = _quant_config().get("weight_block_size") or (128, 128)
    return int(bn), int(bk)


def _int4_method() -> str:
    """``qweight`` / ``qzeros`` / ``scales`` are GPTQ's or AWQ's, which pack differently: the config says.

    AutoRound exports in either packing and names it in ``packing_format``: ``auto_round:auto_gptq`` (also
    the default when absent) is GPTQ v1, zero points stored minus one; ``auto_round:auto_awq`` is AWQ's.
    Those two are the integer packings vLLM loads; AutoRound's older native packing is refused."""
    q = _quant_config()
    method = str(q.get("quant_method", "")).lower()
    if method in ("gptq", "awq"):
        return method
    if method in ("auto-round", "auto_round", "intel/auto-round"):
        packing = str(q.get("packing_format") or "auto_round:auto_gptq")
        if packing.endswith("auto_gptq"):
            return "gptq"
        if packing.endswith("auto_awq"):
            return "awq"
        raise NotImplementedError(
            f"expert_act: AutoRound packing_format {packing!r}; only auto_round:auto_gptq and auto_round:auto_awq "
            "are read"
        )
    raise NotImplementedError(
        f"expert_act: qweight / qzeros / scales experts with quant_method {method!r}; only GPTQ, AWQ and "
        "AutoRound are read"
    )


def _expert_args(fmt: str, raw: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict]:
    """One expert's projection as ``(decoder's tensor arguments, settings the tensors carry)``.

    Most formats save exactly the decoder's arguments. bitsandbytes and HQQ also save the matrix's shape and
    packing as small tensors beside it (bitsandbytes as a JSON blob in a uint8 tensor), which become settings;
    the settings are the same for every expert of a projection, so the first expert's are used."""
    if fmt == "bnb4":
        blob = next((v for k, v in raw.items() if k.startswith("weight.quant_state.")), None)
        if blob is None:
            raise NotImplementedError("expert_act: a bitsandbytes 4-bit expert without its quant_state (its shape)")
        state = json.loads(bytes(blob.to(torch.uint8).tolist()).decode())
        args = {"weight": raw["weight"], "absmax": raw["weight.absmax"], "quant_map": raw["weight.quant_map"]}
        if "weight.nested_absmax" in raw:
            args["nested_absmax"] = raw["weight.nested_absmax"]
            args["nested_quant_map"] = raw["weight.nested_quant_map"]
            args["offset"] = torch.tensor([float(state.get("nested_offset", 0.0))])
        settings = {"shape": tuple(int(d) for d in state["shape"]), "blocksize": int(state["blocksize"])}
        if "nested_blocksize" in state:
            settings["nested_blocksize"] = int(state["nested_blocksize"])
        return args, settings
    if fmt == "hqq":
        packing = "".join(chr(int(c)) for c in raw["packing"].reshape(-1))
        settings = {"shape": tuple(int(d) for d in raw["shape"].reshape(-1)), "packing": packing}
        return {"W_q": raw["W_q"], "scale": raw["scale"], "zero": raw["zero"]}, settings
    return raw, {}


def _settings(fmt: str) -> dict:
    """The decoder's settings that the tensors do not carry: tile size, bit width, zero-point convention."""
    q = _quant_config()
    if fmt == "fp8_block":
        return {"block": _block_size()}
    if fmt == "gptq":
        return {"bits": int(q.get("bits", 4)), "zero_offset": 0 if q.get("checkpoint_format") == "gptq_v2" else 1}
    groups = list((q.get("config_groups") or {}).values())
    args = (groups[0].get("weights") or {}) if groups else {}
    if fmt == "int_packed":
        return {"bits": int(args.get("num_bits", 4)), "symmetric": bool(args.get("symmetric", True))}
    if fmt == "scaled" and args.get("block_structure"):
        bn, bk = args["block_structure"]
        return {"block": (int(bn), int(bk))}
    return {}


#: Left free on the GPU after the packed experts move there: the rebuild's own transients.
_GPU_HEADROOM = 2 << 30


def kv_cache_allocated() -> bool:
    """Whether this worker has allocated its KV cache, i.e. vLLM has taken its share of the GPU.

    An extensible KV cache counts once ``extend_kv_cache`` has committed its final size, not at the
    provisional block count it starts with (see :func:`watch_kv_extension`).
    """
    cfg = _CHECKPOINT.get("cache_config")
    if not getattr(cfg, "num_gpu_blocks", None):
        return False
    return not (getattr(cfg, "enable_extensible_kv_cache", False) and not _CHECKPOINT.get("kv_extended"))


def spare_gpu_bytes(device: torch.device) -> int:
    """Free memory on ``device`` that vLLM has not set aside for itself.

    Once the worker has allocated its KV cache, vLLM has taken its share and what is free is spare.
    Before that -- during vLLM's profiling forward, which is when a static tap first runs --
    ``mem_get_info`` overstates it, and memory taken then comes out of the KV cache: the part of vLLM's
    ``gpu_memory_utilization`` share this process has not reserved yet is not spare. (The KV cache
    itself does not show in ``torch.cuda.memory_reserved``, so that estimate only holds before it.)
    """
    free, total = torch.cuda.mem_get_info(device)
    if kv_cache_allocated():
        return free
    share = _CHECKPOINT.get("gpu_memory_utilization") or 0.0
    unclaimed = max(0, int(share * total) - torch.cuda.memory_reserved(device))
    return max(0, free - unclaimed)


def _place(tensors: list[torch.Tensor], device: torch.device) -> None:
    """Move the packed tensors to ``device`` if they fit beside vLLM's reservation, else pin them."""
    if device.type != "cuda":
        return
    total = sum(t.numel() * t.element_size() for t in tensors)
    on_gpu = total + _GPU_HEADROOM < spare_gpu_bytes(device)
    for t in tensors:
        t.data = t.data.to(device) if on_gpu else t.data.pin_memory()


# --- the optional bf16 w13 cache ----------------------------------------------------------------------

#: ``1`` always keeps the decoded ``w13`` of every hooked quantized layer, ``0`` never does; unset, a
#: layer keeps it when it fits in what vLLM left free with room to spare (decided once per layer).
WEIGHT_CACHE_ENV = "INTERP_ENGINE_EXPERT_WEIGHT_CACHE"
_WEIGHT_CACHE = [{"1": "on", "0": "off"}.get(os.environ.get(WEIGHT_CACHE_ENV, ""), "auto")]


def set_weight_cache(mode: str) -> None:
    """``"on"``, ``"off"`` or ``"auto"``: see :data:`WEIGHT_CACHE_ENV`."""
    if mode not in ("on", "off", "auto"):
        raise ValueError(f"weight cache mode {mode!r}: expected 'on', 'off' or 'auto'")
    _WEIGHT_CACHE[0] = mode
