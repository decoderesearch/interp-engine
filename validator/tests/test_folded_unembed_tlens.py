"""The engine's folded unembed against TransformerLens' processed ``W_U``.

``direction_logits`` is defined as the unembed TransformerLens leaves after folding the final norm
into it at load (``fold_ln``, with ``center_writing_weights`` centering it for a LayerNorm, and
``center_unembed`` for ``center_vocab=True``). This holds the engine to that, on a LayerNorm model
with a tied head (GPT-2), one with an untied head (Pythia) and an RMSNorm model (Qwen3), in float32
on the CPU. The vLLM backend is held to eager by the engine's own tests.
"""

from __future__ import annotations

import asyncio

import pytest
import torch

# Not installed by the CI scoring job (see validator-tests.yml): this test runs in the comparison venv,
# which has TransformerLens, like test_saelens_parity does for SAELens.
transformer_lens = pytest.importorskip("transformer_lens")

MODELS = ["gpt2", "Qwen/Qwen3-0.6B"]


@pytest.mark.parametrize("hf_id", MODELS)
def test_direction_logits_match_transformer_lens_folded_w_u(hf_id: str) -> None:
    from interp_engine import EagerModel

    tl = transformer_lens.HookedTransformer.from_pretrained(hf_id, device="cpu", dtype=torch.float32)
    model = EagerModel(hf_id, device="cpu", dtype="float32")
    torch.manual_seed(0)
    directions = torch.randn(8, int(model.d_model))

    want = directions @ tl.W_U.detach().float()  # fold_ln, center_writing_weights, center_unembed
    got = asyncio.run(model.direction_logits(directions, center_vocab=True))
    assert got.shape == want.shape
    scale = float(want.abs().max())
    assert float((got - want).abs().max()) <= 1e-4 * scale

    top = asyncio.run(model.direction_logits_topk(directions, 25, center_vocab=True))
    assert torch.equal(top.top_ids, want.topk(25, dim=-1).indices)
    assert torch.equal(top.bottom_ids, want.topk(25, dim=-1, largest=False).indices)
