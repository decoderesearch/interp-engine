"""A tiny random Inkling 2 checkpoint in the real one's own format: NVFP4 experts, one MXFP8 layer.

vLLM's Inkling 2 refuses bf16 experts, so no checkpoint written by ``transformers`` will load, and the
real one is 18.2 GiB. This builds one from Inkling-2-Mini's config, quantization config, tokenizer and
safetensors header (a few MB from the Hub, no weights): the same 24 layers, looped core and attention
layout, every width shrunk (hidden 256, 16 experts of 256, top 8 as Blackwell's routing kernel requires), and random weights under the
checkpoint's own names -- the experts as packed e2m1 codes under e4m3 block scales, the last layer
as MXFP8 -- so vLLM runs it through the same kernels and interp-engine reads its experts through the
same decoders as the real one. About 325 MB on disk, most of it the 201k-row embedding and unembedding.
"""

from __future__ import annotations

import json
import os
import re
import shutil

import torch


def _read(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


SOURCE = "thinkingmachines/Inkling-2-Mini"
HIDDEN, HEADS, KV_HEADS, EXPERTS, TOP_K, INTER = 256, 2, 1, 16, 8, 256
HEAD_DIM, D_REL = 128, 16
# The real checkpoint's values: NVFP4 block scales around 120 under an outer scale of amax / 2688,
# and MXFP8 block exponents around 2^-13.
NVFP4_SCALE, NVFP4_AMAX, NVFP4_DENOM = 120.0, 0.15, 2688.0
MXFP8_EXP = 114
SMALL_FILES = [
    "config.json",
    "hf_quant_config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "processor_config.json",
    "tiktoken/*",
    "model.safetensors.index.json",
]


def _config(src: str) -> dict:
    cfg = _read(os.path.join(src, "config.json"))
    cfg["text_config"].update(
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        swa_num_attention_heads=HEADS,
        swa_num_key_value_heads=KV_HEADS,
        n_routed_experts=EXPERTS,
        num_experts_per_tok=TOP_K,
        intermediate_size=INTER,
    )
    cfg["vision_config"].update(text_hidden_size=HIDDEN, num_hidden_layers=1)
    cfg["mtp_config"].update(hidden_size=HIDDEN, num_attention_heads=HEADS, num_key_value_heads=KV_HEADS)
    return cfg


def _text_shape(name: str, shape: list[int]) -> list[int]:
    """The tiny shape of a trunk tensor, from the real one's: each real width maps to its tiny one."""
    attn = ".attn." in name
    out = []
    for i, d in enumerate(shape):
        if d == 2304:
            d = HIDDEN
        elif d == 4608:
            d = 2 * HIDDEN
        elif d == 3072:
            d = HEADS * HEAD_DIM
        elif d == 1024 and "rel_logits_proj" not in name:
            d = KV_HEADS * HEAD_DIM
        elif d == 384:
            d = HEADS * D_REL
        elif d == 32 and "sconv.weight_proj" in name:
            d = 4 * KV_HEADS
        elif d == 24 and attn and i == 0:
            d = HEADS
        elif d == 128 and ".mlp." in name and i == 0:
            d = EXPERTS
        out.append(d)
    return out


def _experts(name: str, mxfp8: bool, g: torch.Generator) -> torch.Tensor:
    """The tiny expert tensors in the real layout: w13 ``[E, 2I, H]``, w2 ``[E, H, I]`` (packed / blocked)."""
    leaf = name.rsplit(".", 1)[-1]
    rows, cols = (2 * INTER, HIDDEN) if leaf.startswith("w13") else (HIDDEN, INTER)
    if leaf.endswith("_amax"):
        return torch.full((EXPERTS,), NVFP4_AMAX)
    if leaf.endswith("_outer_scale_denominator"):
        return torch.tensor([NVFP4_DENOM])
    if leaf.endswith("_scale"):
        if mxfp8:
            return torch.randint(MXFP8_EXP - 1, MXFP8_EXP + 2, (EXPERTS, rows, cols // 32), generator=g).to(torch.uint8)
        return torch.full((EXPERTS, rows, cols // 16), NVFP4_SCALE).to(torch.float8_e4m3fn)
    if mxfp8:
        return (torch.randn(EXPERTS, rows, cols, generator=g) * 100).clamp(-448, 448).to(torch.float8_e4m3fn)
    return torch.randint(0, 256, (EXPERTS, rows, cols // 2), generator=g).to(torch.uint8)


def _fill(name: str, shape: list[int], dtype: torch.dtype, g: torch.Generator) -> torch.Tensor:
    leaf = name.rsplit(".", 1)[-1]
    if re.search(r"norm|ln_\d|ln_pre|layernorm|l2_clip\.scale", name) and leaf in ("weight", "scale"):
        return torch.ones(shape, dtype=dtype)
    if leaf == "bias" or name.endswith("gate.bias"):
        return torch.zeros(shape, dtype=dtype)
    if leaf == "gamma":
        return torch.full(shape, 0.1, dtype=dtype)
    return (torch.randn(shape, generator=g) * 0.02).to(dtype)


def write_tiny_inkling(dst: str, seed: int = 0) -> str:
    """Write the tiny checkpoint to ``dst`` (tokenizer and configs from the Hub) and return ``dst``."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file

    src = snapshot_download(SOURCE, allow_patterns=SMALL_FILES)
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    for f in os.listdir(src):
        # Only the small files: a cache that also holds the real checkpoint has its weights here too.
        if f in ("config.json", "model.safetensors.index.json") or f.endswith(".safetensors") or f.startswith("."):
            continue
        p = os.path.join(src, f)
        (shutil.copytree if os.path.isdir(p) else shutil.copy)(p, os.path.join(dst, f))
    with open(os.path.join(dst, "config.json"), "w") as fh:
        json.dump(_config(src), fh, indent=1)

    quant = _read(os.path.join(src, "hf_quant_config.json"))
    mxfp8 = {t for grp in quant["model"]["parameter_groups"] if grp["compute_dtype"] == "mxfp8" for t in grp["tensors"]}
    # The index names every tensor; the real shapes come from the safetensors header, read over HTTP.
    index = _read(os.path.join(src, "model.safetensors.index.json"))
    shapes = _real_shapes()
    g = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for name in index["weight_map"]:
        if not name.startswith(("model.llm.", "model.visual.")):
            continue
        m = re.search(r"model\.visual\.backbone\.layers\.(\d+)\.", name)
        if m and int(m.group(1)) >= 1:
            continue
        if ".mlp.experts." in name:
            block = name.rsplit(".experts.", 1)[0] + ".experts." + name.rsplit(".", 1)[-1].split("_")[0] + "_weight"
            tensors[name] = _experts(name, block in mxfp8, g)
            continue
        dtype_name, real = shapes[name]
        dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[dtype_name]
        shape = _text_shape(name, real) if name.startswith("model.llm.") else [HIDDEN if d == 2304 else d for d in real]
        tensors[name] = _fill(name, shape, dtype, g)
    save_file(tensors, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"})
    return dst


def _real_shapes() -> dict[str, tuple[str, list[int]]]:
    """``{name: (dtype, shape)}`` of the real checkpoint, read from its safetensors header over HTTP."""
    from huggingface_hub import get_safetensors_metadata

    meta = get_safetensors_metadata(SOURCE)
    out: dict[str, tuple[str, list[int]]] = {}
    for file_meta in meta.files_metadata.values():
        for name, info in file_meta.tensors.items():
            out[name] = (info.dtype, list(info.shape))
    return out
