"""The attention pattern of a looped trunk (Inkling 2) as the vLLM worker forms it, against transformers'.

vLLM's Inkling attention runs in fused kernels that never form the pattern, so the worker rebuilds it
from the query, cached keys, per-token sinks and relative-bias profile (`vllm_capture.loop_attn`). This
checks that rebuild against `eager_attention_forward` and `Inkling2LoopRelativePositionBias` themselves.
"""

from __future__ import annotations

import pytest
import torch

from interp_engine.vllm_capture.loop_attn import looped_attention_pattern


def _reference(q, k, v, sinks, rel, *, scaling, window):  # noqa: ANN001
    modeling = pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
    n, heads, _ = q.shape
    kv_heads = k.shape[1]
    positions = torch.arange(n)
    distance = positions[:, None] - positions[None, :]
    extent = rel.shape[-1]
    rel_logits = rel.unsqueeze(0).transpose(1, 2)  # [1, heads, n, extent]
    gather_index = distance.clamp(0, extent - 1).expand(1, heads, -1, -1)
    bias = rel_logits.gather(-1, gather_index).masked_fill((distance < 0) | (distance >= extent), 0.0)
    mask = torch.zeros(n, n)
    masked = distance < 0
    if window is not None:
        masked = masked | (distance >= window)
    mask = mask.masked_fill(masked, float("-inf"))[None, None]

    class _M(torch.nn.Module):
        num_key_value_groups = heads // kv_heads
        training = False

    _, weights = modeling.eager_attention_forward(
        _M(),
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0),
        mask,
        scaling=scaling,
        position_bias=bias,
        sinks=sinks.t().unsqueeze(0).unsqueeze(-1),
    )
    return weights[0]


@pytest.mark.parametrize("window", [None, 3])
def test_the_rebuilt_pattern_is_transformers_own(window):
    torch.manual_seed(0)
    n, heads, kv_heads, d, extent = 7, 4, 2, 8, 5
    q, k, v = torch.randn(n, heads, d), torch.randn(n, kv_heads, d), torch.randn(n, kv_heads, d)
    sinks, rel = torch.randn(n, heads), torch.randn(n, heads, extent)
    scores, probs = looped_attention_pattern(q, k, sinks, rel, torch.arange(n), scaling=d**-0.5, window=window)
    torch.testing.assert_close(probs, _reference(q, k, v, sinks, rel, scaling=d**-0.5, window=window))
    assert scores.shape == (heads, n, n)
    assert torch.isinf(scores[:, 0, 1:]).all()  # causal
    assert (probs.sum(-1) < 1).all()  # the sink takes its share of every row


def test_positions_not_starting_at_zero_give_the_same_pattern():
    """The bias reads distance between positions, so a shifted request sees the same matrix."""
    torch.manual_seed(1)
    n, heads, d, extent = 5, 2, 4, 3
    q, k = torch.randn(n, heads, d), torch.randn(n, heads, d)
    sinks, rel = torch.randn(n, heads), torch.randn(n, heads, extent)
    a = looped_attention_pattern(q, k, sinks, rel, torch.arange(n), scaling=0.5, window=None)[1]
    b = looped_attention_pattern(q, k, sinks, rel, torch.arange(n) + 40, scaling=0.5, window=None)[1]
    torch.testing.assert_close(a, b)


def test_z_is_the_attention_output_before_its_gate():
    """``z`` divides the kernel's gated output by the gate it applied, and only for the running visit."""
    import contextlib

    from interp_engine.vllm_capture.loop_attn import tapped_inner_attention

    class _Tap(torch.nn.Module):
        def forward(self, x):  # noqa: ANN001
            return x

    class _Visit:
        def __init__(self):
            self.inner_taps = torch.nn.ModuleDict({n: _Tap() for n in ("z", "value", "router_logits")})
            self.attn_tap = _Tap()

    torch.manual_seed(0)
    z_true, gate = torch.randn(4, 6), torch.randn(4, 6)

    def kernel(positions, q, r, g, sinks, k, v, kd, vd, tau, output, pass_idx):  # noqa: ANN001
        output.copy_(z_true * torch.sigmoid(g))

    visit, running = _Visit(), [None]
    seen = []
    visit.inner_taps["z"].register_forward_hook(lambda _m, a, _o: seen.append(a[0]))
    wrapped = tapped_inner_attention(object(), kernel, lambda: running[0], lambda _v: contextlib.nullcontext())
    args = (None, None, None, gate, None, None, None, None, None, None)
    wrapped(*args, torch.empty(4, 6), 0)
    assert seen == []  # no visit running: the kernel alone
    running[0] = visit
    wrapped(*args, torch.empty(4, 6), 0)
    torch.testing.assert_close(seen[0], z_true, rtol=1e-5, atol=1e-5)


def test_a_padded_forward_reads_only_its_live_rows(monkeypatch):  # noqa: ANN001
    """A piecewise graph pads 13 prompt tokens to 16; the attention metadata says 13 are live. The taps
    must see 13 rows (the pattern came back ``[heads, 16, 16]`` before)."""
    import contextlib
    import sys
    import types

    from interp_engine.vllm_capture.loop_attn import tapped_inner_attention

    class _Tap(torch.nn.Module):
        def forward(self, x):  # noqa: ANN001
            return x

    class _Visit:
        def __init__(self):
            self.inner_taps = torch.nn.ModuleDict({n: _Tap() for n in ("z", "value", "router_logits")})
            self.attn_tap = _Tap()

    class _Attn:
        def _pass_cache(self, pass_idx):  # noqa: ANN001
            return "layer.0", torch.empty(0)

    metadata = {"layer.0": types.SimpleNamespace(num_actual_tokens=13)}
    context = types.SimpleNamespace(attn_metadata=metadata)
    fake = types.ModuleType("vllm.forward_context")
    fake.get_forward_context = lambda: context  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.forward_context", fake)

    gate = torch.randn(16, 6)

    def kernel(positions, q, r, g, sinks, k, v, kd, vd, tau, output, pass_idx):  # noqa: ANN001
        output.copy_(torch.sigmoid(g))

    visit = _Visit()
    seen = []
    visit.inner_taps["z"].register_forward_hook(lambda _m, a, _o: seen.append(a[0]))
    wrapped = tapped_inner_attention(_Attn(), kernel, lambda: visit, lambda _v: contextlib.nullcontext())
    wrapped(None, None, None, gate, None, None, None, None, None, None, torch.empty(16, 6), 0)
    assert seen[0].shape == (13, 6)
    torch.testing.assert_close(seen[0], torch.ones(13, 6))
