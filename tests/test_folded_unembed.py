"""The folded unembed: the norm's gain read off the norm, the arithmetic, and the two backends agreeing.

``direction_logits`` is defined as ``(center(d) * gain) @ W_U^T`` (see
:mod:`interp_engine.folded_unembed`). The CPU tests pin the probe on every norm shape the engine
meets and the sharded arithmetic the vLLM worker runs against the single-part arithmetic eager runs.
The GPU tests hold vLLM to eager on a LayerNorm model (GPT-2) and an RMSNorm one; the fixture cases
in ``api/engine.yaml`` hold vLLM to eager on SmolLM2 too. Agreement with TransformerLens' folded
``W_U`` is checked in the validator, which has TransformerLens installed
(``validator/tests/test_folded_unembed_tlens.py``).
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
import torch
from torch import nn

from interp_engine import folded_unembed as fu

D = 16


class _RMSNorm(nn.Module):
    def __init__(self, d: int, *, offset: bool, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d, dtype=dtype) * 0.3 + (0.0 if offset else 1.0))
        self.offset = offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        w = self.weight.float() + 1.0 if self.offset else self.weight.float()
        return (h * w).to(x.dtype)


class _FusedRMSNorm(_RMSNorm):
    """vLLM's fused norms return ``(normed, residual)`` when given a residual, and a tensor when not."""

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> Any:  # pyright: ignore[reportIncompatibleMethodOverride]
        out = super().forward(x)
        return (out, x) if residual is not None else (out,)


def test_layernorm_gain_is_its_weight_and_it_centers() -> None:
    torch.manual_seed(0)
    norm = nn.LayerNorm(D)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(D))
        norm.bias.copy_(torch.randn(D))
    gain, centers = fu.probe_norm_gain(norm, D)
    assert centers
    assert torch.equal(gain, norm.weight.detach().float())


@pytest.mark.parametrize("offset", [False, True], ids=["rmsnorm", "offset_rmsnorm"])
def test_rmsnorm_gain_reads_the_offset_without_being_told(offset: bool) -> None:
    torch.manual_seed(1)
    norm = _RMSNorm(D, offset=offset)
    gain, centers = fu.probe_norm_gain(norm, D)
    assert not centers
    want = norm.weight.detach().float() + (1.0 if offset else 0.0)
    assert torch.equal(gain, want)


def test_a_bf16_norm_snaps_to_its_exact_weight() -> None:
    """The bf16 forward rounds the probe; the gain returned is the upcast parameter, not that rounding."""
    torch.manual_seed(2)
    norm = _RMSNorm(D, offset=True, dtype=torch.bfloat16)
    gain, _ = fu.probe_norm_gain(norm, D)
    assert torch.equal(gain, norm.weight.detach().float() + 1.0)


def test_a_fused_norm_returning_a_tuple_is_read() -> None:
    torch.manual_seed(3)
    norm = _FusedRMSNorm(D, offset=False)
    gain, centers = fu.probe_norm_gain(norm, D)
    assert not centers and torch.equal(gain, norm.weight.detach().float())


def test_a_weightless_norm_and_no_norm_are_ones() -> None:
    gain, centers = fu.probe_norm_gain(nn.LayerNorm(D, elementwise_affine=False), D)
    assert centers and torch.allclose(gain, torch.ones(D), atol=1e-4)
    gain, centers = fu.probe_norm_gain(None, D)
    assert not centers and torch.equal(gain, torch.ones(D))


def test_an_odd_width_is_read_from_the_weight() -> None:
    torch.manual_seed(4)
    norm = _RMSNorm(D + 1, offset=True)
    gain, _ = fu.probe_norm_gain(norm, D + 1)
    assert torch.equal(gain, norm.weight.detach().float() + 1.0)


def _reference(directions: torch.Tensor, gain: torch.Tensor, centers: bool, weight: torch.Tensor) -> torch.Tensor:
    """The definition, written out: TransformerLens' folded ``W_U`` (fold_ln, centered for a LayerNorm)."""
    w_u = gain[:, None] * weight.T.float()  # [d, vocab]
    if centers:
        w_u = w_u - w_u.mean(dim=0, keepdim=True)
    return directions.float() @ w_u


@pytest.mark.parametrize("centers", [False, True])
def test_one_part_matches_the_definition(centers: bool) -> None:
    torch.manual_seed(5)
    weight, gain, directions = torch.randn(50, D), torch.randn(D), torch.randn(3, D)
    folded = fu.fold_directions(directions, gain, centers)
    got = fu.merge_partial_logits([fu.partial_logits(folded, weight, [(0, 50, 0)], None)], 50, None, False)
    torch.testing.assert_close(got["logits"], _reference(directions, gain, centers, weight), rtol=1e-5, atol=1e-5)


def _shards(weight: torch.Tensor, cuts: list[int], pad: int) -> list[tuple[torch.Tensor, list[tuple[int, int, int]]]]:
    """``weight`` cut into vocab shards, each padded with ``pad`` junk rows as vLLM pads its head."""
    out = []
    for start, end in zip(cuts[:-1], cuts[1:], strict=True):
        rows = torch.cat([weight[start:end], torch.full((pad, weight.shape[1]), 1e4)])
        out.append((rows, [(0, end - start, start)]))
    return out


@pytest.mark.parametrize("top_n", [None, 4], ids=["full", "topk"])
@pytest.mark.parametrize("center_vocab", [False, True])
def test_shards_with_padding_join_to_the_unsharded_answer(top_n: int | None, center_vocab: bool) -> None:
    """What the worker computes per TP rank, joined, is what eager computes on the whole head."""
    torch.manual_seed(6)
    weight, gain, directions = torch.randn(50, D), torch.randn(D), torch.randn(3, D)
    folded = fu.fold_directions(directions, gain, True)
    whole = fu.merge_partial_logits([fu.partial_logits(folded, weight, [(0, 50, 0)], top_n)], 50, top_n, center_vocab)
    parts = [fu.partial_logits(folded, rows, slices, top_n) for rows, slices in _shards(weight, [0, 13, 30, 50], 3)]
    joined = fu.merge_partial_logits(parts, 50, top_n, center_vocab)
    assert set(whole) == set(joined)
    for key, value in whole.items():
        torch.testing.assert_close(joined[key], value, rtol=1e-5, atol=1e-5)


def test_topk_is_the_ends_of_the_full_logits() -> None:
    torch.manual_seed(7)
    weight, gain, directions = torch.randn(50, D), torch.randn(D), torch.randn(3, D)
    folded = fu.fold_directions(directions, gain, False)
    full = fu.merge_partial_logits([fu.partial_logits(folded, weight, [(0, 50, 0)], None)], 50, None, True)["logits"]
    top = fu.merge_partial_logits([fu.partial_logits(folded, weight, [(0, 50, 0)], 5)], 50, 5, True)
    want_v, want_i = full.topk(5, dim=-1)
    torch.testing.assert_close(top["top_values"], want_v)
    assert torch.equal(top["top_ids"], want_i)
    want_v, want_i = full.topk(5, dim=-1, largest=False)
    torch.testing.assert_close(top["bottom_values"], want_v)
    assert torch.equal(top["bottom_ids"], want_i)


def test_a_missing_shard_is_an_error_not_a_short_answer() -> None:
    weight, folded = torch.randn(50, D), torch.randn(2, D)
    part = fu.partial_logits(folded, weight, [(0, 30, 0)], None)
    with pytest.raises(RuntimeError, match="cover 30 vocab rows"):
        fu.merge_partial_logits([part], 50, None, False)


def test_directions_must_be_residual_width() -> None:
    assert fu.checked_directions(torch.zeros(D), D).shape == (1, D)
    with pytest.raises(ValueError, match="residual space"):
        fu.checked_directions(torch.zeros(2, D + 1), D)


# --- on a real checkpoint ------------------------------------------------------------------------

GPT2 = "openai-community/gpt2"
RMS_MODEL = "HuggingFaceTB/SmolLM2-135M"
GEMMA = "google/gemma-3-270m-it"  # (1 + weight) RMSNorm


def _eager_against_definition(hf_id: str) -> None:
    from interp_engine import EagerModel

    model = EagerModel(hf_id, device="cpu", dtype="float32")
    fold = asyncio.run(model.final_norm_fold())
    gain, centers = fu.probe_norm_gain(model.arch.final_norm, int(model.d_model))
    assert fold.centers is centers and torch.equal(fold.gain, gain)
    torch.manual_seed(8)
    directions = torch.randn(4, int(model.d_model))
    weight = model.arch.lm_head.weight.detach()
    got = asyncio.run(model.direction_logits(directions))
    torch.testing.assert_close(got, _reference(directions, gain, centers, weight), rtol=1e-4, atol=1e-4)
    top = asyncio.run(model.direction_logits_topk(directions, 10, center_vocab=True))
    centered = got - got.mean(dim=-1, keepdim=True)
    torch.testing.assert_close(top.top_values, centered.topk(10, dim=-1).values, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(top.bottom_values, centered.topk(10, dim=-1, largest=False).values, rtol=1e-4, atol=1e-4)


def test_eager_gpt2_layernorm_matches_the_definition() -> None:
    _eager_against_definition(GPT2)


def test_eager_rmsnorm_matches_the_definition() -> None:
    _eager_against_definition(RMS_MODEL)


def _vllm_matches_eager(hf_id: str, dtype: str) -> None:
    from interp_engine import EagerModel, load_model

    eager = EagerModel(hf_id, device="cpu", dtype=dtype)
    torch.manual_seed(10)
    directions = torch.randn(4, int(eager.d_model))
    want_fold = asyncio.run(eager.final_norm_fold())
    want = asyncio.run(eager.direction_logits(directions, center_vocab=True))
    want_top = asyncio.run(eager.direction_logits_topk(directions, 20))
    loop = asyncio.new_event_loop()
    try:
        model = load_model(hf_id, backend="vllm", dtype=dtype, max_model_len=256, gpu_memory_utilization=0.2)
        try:
            loop.run_until_complete(model.warmup())
            fold = loop.run_until_complete(model.final_norm_fold())
            got = loop.run_until_complete(model.direction_logits(directions, center_vocab=True))
            top = loop.run_until_complete(model.direction_logits_topk(directions, 20))
        finally:
            loop.run_until_complete(model.shutdown())
    finally:
        loop.close()
    assert fold.centers is want_fold.centers
    torch.testing.assert_close(fold.gain, want_fold.gain, rtol=1e-6, atol=1e-6)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(top.top_values, want_top.top_values, rtol=1e-3, atol=1e-3)
    assert torch.equal(top.top_ids, want_top.top_ids)
    assert torch.equal(top.bottom_ids, want_top.bottom_ids)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the vLLM backend initializes on CUDA")
@pytest.mark.parametrize(
    ("hf_id", "dtype"),
    [
        (GPT2, "float32"),
        (RMS_MODEL, "float32"),
        # bfloat16, the same weights on both sides: Gemma 3's float32 attention kernel needs more
        # shared memory than a consumer Blackwell card has.
        pytest.param(GEMMA, "bfloat16", marks=pytest.mark.gated),
    ],
    ids=["gpt2_layernorm", "smollm2_rmsnorm", "gemma3_offset_rmsnorm"],
)
def test_vllm_matches_eager(hf_id: str, dtype: str) -> None:
    from tests.harness import require_vllm

    require_vllm()
    _vllm_matches_eager(hf_id, dtype)
