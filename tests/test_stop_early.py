"""``capture(stop_early=True)``: the forward ends once the last requested point is read.

The captured tensors must be the full pass's bit for bit, the layers after the deepest point and the
LM head must not run, and a looped trunk must stop after the last requested *visit*.
"""

from __future__ import annotations

import pytest
import torch

from interp_engine import capture


def _calls(model, modules):  # noqa: ANN001, ANN202
    """Count forward calls of ``modules`` during one capture."""
    counts = [0] * len(modules)
    handles = [
        m.register_forward_hook(lambda *_a, i=i: counts.__setitem__(i, counts[i] + 1)) for i, m in enumerate(modules)
    ]
    return counts, handles


GPT2_POINTS = ["resid_pre.2", "attn_out.3", "mlp_act.4", "resid_post.5"]


def test_stop_early_returns_the_full_pass_tensors(gpt2, prompt) -> None:  # noqa: ANN001
    tokens = gpt2.to_tokens(prompt)
    full = capture(gpt2, tokens, GPT2_POINTS)
    early = capture(gpt2, tokens, GPT2_POINTS, stop_early=True)
    assert set(full.tensors) == set(early.tensors)
    for key in full.tensors:
        assert torch.equal(full.tensors[key], early.tensors[key]), key
    assert full.output is not None and early.output is None


def test_stop_early_skips_the_later_layers_and_the_lm_head(gpt2, prompt) -> None:  # noqa: ANN001
    blocks = list(gpt2.hf_model.transformer.h)
    head = gpt2.hf_model.lm_head
    counts, handles = _calls(gpt2, blocks + [head])
    try:
        capture(gpt2, gpt2.to_tokens(prompt), GPT2_POINTS, stop_early=True)
    finally:
        for h in handles:
            h.remove()
    # resid_post.5 is block 5's output: blocks 0-5 run, 6-11 and the head do not.
    assert counts[:6] == [1] * 6
    assert counts[6:] == [0] * (len(blocks) - 6 + 1)


def test_stop_early_is_refused_where_it_cannot_hold(gpt2, prompt) -> None:  # noqa: ANN001
    from interp_engine.capture import _capture_eager

    tokens = gpt2.to_tokens(prompt)
    with pytest.raises(ValueError, match="attn_probs"):
        capture(gpt2, tokens, ["attn_probs.1"], stop_early=True)
    with pytest.raises(ValueError, match="logits"):
        _capture_eager(gpt2, tokens, ["resid_post.1"], use_cache=True, stop_early=True)


def test_stop_early_without_points_runs_the_whole_pass(gpt2, prompt) -> None:  # noqa: ANN001
    cache = capture(gpt2, gpt2.to_tokens(prompt), [], stop_early=True)
    assert cache.output is not None


def test_stop_early_on_a_looped_trunk_stops_after_the_last_visit() -> None:
    from tests.test_looped_trunk import _tiny_inkling

    hf, model = _tiny_inkling()
    tokens = torch.tensor([[3, 4, 5, 6, 7]])
    # 6 physical layers, 10 visits: 0-1 prelude, 2-3 core three times (visits 2-7), 4-5 coda (8-9).
    # Visit 5 is physical layer 3 on the core's second pass; visit 3 is the same layer's first.
    points = ["resid_post.3", "resid_post.5", "attn_out.4"]
    full = capture(model, tokens, points)
    layers = list(hf.model.layers)
    counts, handles = _calls(model, layers + [hf.lm_head])
    try:
        early = capture(model, tokens, points, stop_early=True)
    finally:
        for h in handles:
            h.remove()
    for key in full.tensors:
        assert torch.equal(full.tensors[key], early.tensors[key]), key
    # Prelude once, core layers through visit 5 (layer 2 twice, layer 3 twice), nothing after.
    assert counts == [1, 1, 2, 2, 0, 0, 0], counts
