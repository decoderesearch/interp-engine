"""``expert_gate`` / ``expert_up``: the two halves of the experts' first GEMM, before the activation.

What can go wrong without an engine, checked here on every rebuild path and both gate/up layouts:

- a half read from the wrong columns (gate for up, or the stacked split on an interleaved block) -- a
  real projection of a real expert, so only a check against the weights catches it;
- the activation the decomposition reports drifting from the one ``(gate, up)`` give back;
- a gate/up capture leaving the shared rebuild without its halves (``want_pre``), or caching one that
  lacks them.
"""

from __future__ import annotations

import pytest
import torch

from interp_engine.vllm_capture.moe_experts import (
    EXPERT_POINTS,
    EXPERT_PRE_POINTS,
    EXPERT_WEIGHT_POINTS,
    ExpertAdapter,
    ExpertDecomposition,
    cached_decompose,
    pre_wanted,
    want_pre,
)

T, H, D, E, K = 9, 8, 5, 6, 2
#: Row 8's second slot is unrouted (-1); expert 5 is never routed.
INDICES = torch.tensor([[0, 1], [0, 2], [0, 3], [1, 0], [4, 0], [2, 1], [3, 0], [0, 4], [1, -1]])


class _Adapter(ExpertAdapter):
    """Plain experts routed by a fixed table, on whichever rebuild path ``path`` names."""

    def __init__(self, w13: torch.Tensor, interleaved: bool, path: str) -> None:
        from interp_engine.vllm_capture.expert_weights import from_block

        self._dense = from_block(w13, torch.zeros(E, H, D, dtype=w13.dtype), None, None)
        self.n_experts, self.top_k = E, K
        self.interleaved = interleaved
        self.path = path

    def _load_weights(self):  # noqa: ANN202
        return self._dense

    @property
    def bank_chunk(self) -> int | None:  # type: ignore[override]
        return 4 if self.path == "grouped" else None

    @property
    def sorted_path(self) -> bool:  # type: ignore[override]
        return self.path == "sorted"

    def route(self, x, router_logits):  # noqa: ANN001
        return torch.rand(T, K), INDICES

    def activate(self, gate_up):  # noqa: ANN001
        gate, up = self.split(gate_up)
        return torch.nn.functional.silu(gate) * up


def _setup(dtype: torch.dtype, interleaved: bool, path: str) -> tuple[torch.Tensor, torch.Tensor, _Adapter]:
    torch.manual_seed(0)
    x = torch.randn(T, H).to(dtype)
    w13 = torch.randn(E, 2 * D, H).to(dtype)
    return x, w13, _Adapter(w13, interleaved, path)


PATHS = ["grouped", "sorted", "per_expert"]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("interleaved", [False, True])
def test_gate_and_up_are_the_weights_own_rows_applied_to_the_routed_tokens(path: str, interleaved: bool):
    x, w13, adapter = _setup(torch.float64, interleaved, path)
    d = adapter.decompose(x, pre=True)
    assert d.has_pre and d.gate is not None and d.up is not None
    assert d.gate.shape == d.up.shape == (T, K, D)
    gate_rows = w13[:, 0::2] if interleaved else w13[:, :D]
    up_rows = w13[:, 1::2] if interleaved else w13[:, D:]
    for t in range(T):
        for s in range(K):
            e = int(INDICES[t, s])
            if e < 0:
                assert not d.gate[t, s].any() and not d.up[t, s].any()
                continue
            torch.testing.assert_close(d.gate[t, s], gate_rows[e] @ x[t])
            torch.testing.assert_close(d.up[t, s], up_rows[e] @ x[t])


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_activation_of_gate_and_up_is_expert_act(path: str, interleaved: bool, dtype: torch.dtype):
    """``act(expert_gate, expert_up) == expert_act`` on every path, and asking for the halves does not
    change the activation the decomposition reports."""
    x, _, adapter = _setup(dtype, interleaved, path)
    plain = adapter.decompose(x)
    d = adapter.decompose(x, pre=True)
    assert d.gate is not None and d.up is not None
    assert d.gate.dtype == d.up.dtype == d.acts.dtype == dtype
    torch.testing.assert_close(d.acts, plain.acts)
    rebuilt = adapter.activate(adapter.join(d.gate, d.up).float()).to(dtype)
    torch.testing.assert_close(rebuilt, d.acts)
    assert not plain.has_pre


@pytest.mark.parametrize("interleaved", [False, True])
def test_split_and_join_are_inverse_in_the_adapters_layout(interleaved: bool):
    _, _, adapter = _setup(torch.float32, interleaved, "sorted")
    gu = torch.arange(2 * 2 * D, dtype=torch.float32).view(2, 2 * D)
    gate, up = adapter.split(gu)
    if interleaved:
        assert gate[0].tolist() == [0.0, 2.0, 4.0, 6.0, 8.0]
    else:
        assert gate[0].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    torch.testing.assert_close(adapter.join(gate, up), gu)


def test_a_routing_only_decomposition_names_the_missing_halves():
    d = ExpertDecomposition(INDICES, torch.rand(T, K), torch.zeros(T, K, 0))
    with pytest.raises(RuntimeError, match="expert_gate was not rebuilt"):
        d.point("expert_gate")
    assert d.point("expert_indices") is INDICES


def test_rows_and_with_acts_keep_the_halves():
    x, _, adapter = _setup(torch.float32, False, "sorted")
    d = adapter.decompose(x, pre=True)
    part = d.rows(2, 5)
    assert part.gate is not None and torch.equal(part.gate, d.gate[2:5])  # type: ignore[index]
    steered = d.with_acts(d.acts + 1)
    assert steered.gate is d.gate and steered.up is d.up


class _Block(torch.nn.Module):
    pass


def test_the_shared_rebuild_keeps_the_halves_only_once_a_capture_asks():
    """A routing-only rebuild cached earlier in the forward is not served to a gate capture; a gate
    capture's rebuild serves expert_act too."""
    x, _, adapter = _setup(torch.float32, False, "sorted")
    block = _Block()
    block._ie_expert_adapter = adapter  # type: ignore[attr-defined]
    args, kwargs = (), {"hidden_states": x}
    routing = cached_decompose(block, "fused_moe", args, kwargs, 7, acts=False)
    assert not routing.has_acts
    full = cached_decompose(block, "fused_moe", args, kwargs, 7, pre=True)
    assert full.has_pre and full.has_acts
    assert torch.equal(full.indices, routing.indices)  # the routing is reused, not redrawn
    assert cached_decompose(block, "fused_moe", args, kwargs, 7) is full


def test_want_pre_counts_installed_captures():
    block = _Block()
    assert not pre_wanted(block)
    a, b = want_pre(block), want_pre(block)
    a.remove()
    a.remove()  # idempotent, like a torch hook handle
    assert pre_wanted(block)
    b.remove()
    assert not pre_wanted(block)


def test_the_points_are_capture_only_weight_points():
    from interp_engine.vllm_backend import _why_not_steerable
    from interp_engine.vllm_capture import STEERABLE_POINTS
    from interp_engine.vllm_capture.static import EXPERT_STATIC_POINTS

    assert EXPERT_PRE_POINTS == {"expert_gate", "expert_up"} <= set(EXPERT_POINTS)
    assert EXPERT_PRE_POINTS < EXPERT_WEIGHT_POINTS
    assert EXPERT_PRE_POINTS <= EXPERT_STATIC_POINTS
    assert not EXPERT_PRE_POINTS & STEERABLE_POINTS
    assert "capture-only" in _why_not_steerable("expert_gate")


# --- eager ------------------------------------------------------------------------------------------


def _tiny_olmoe():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.OlmoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
    )
    torch.manual_seed(0)
    model = transformers.OlmoeForCausalLM(cfg).eval()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.2)
    return model


def test_the_eager_backend_serves_gate_and_up_from_the_same_rebuild(tmp_path):
    from interp_engine import capture, load_model

    _tiny_olmoe().save_pretrained(tmp_path)
    model = load_model(str(tmp_path), backend="eager", dtype="float32", device="cpu")
    tokens = torch.tensor([[1, 5, 9, 2, 33, 7]])
    cache = capture(model, tokens, ["expert_act.1", "expert_gate.1", "expert_up.1", "expert_indices.1", "mlp_in.1"])
    gate, up, acts = cache["expert_gate", 1], cache["expert_up", 1], cache["expert_act", 1]
    assert gate.shape == up.shape == acts.shape == (1, 6, 2, 16)
    torch.testing.assert_close(torch.nn.functional.silu(gate) * up, acts, rtol=1e-5, atol=1e-6)
    experts = model.hf_model.model.layers[1].mlp.experts
    x = cache["mlp_in", 1].reshape(6, 32)
    ids = cache["expert_indices", 1].reshape(6, 2).long()
    e = int(ids[3, 1])
    torch.testing.assert_close(gate[0, 3, 1], experts.gate_up_proj[e][:16] @ x[3], rtol=1e-5, atol=1e-6)
    assert model.serves("expert_gate", 1) and model.serves("expert_up", 1)
    only_gate = capture(model, tokens, ["expert_gate.1"])
    torch.testing.assert_close(only_gate["expert_gate", 1], gate)


class _Interleaved(torch.nn.Module):
    """transformers' interleaved experts (gpt-oss, Inkling 2): ``_apply_gate`` reads ``0::2`` / ``1::2``."""

    def __init__(self) -> None:
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(torch.randn(3, 2 * D, H))

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up[..., 0::2].clamp(max=7.0), gate_up[..., 1::2].clamp(-7.0, 7.0)
        return (up + 1) * gate * torch.sigmoid(gate * 1.702)


class _Stacked(_Interleaved):
    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up.chunk(2, -1)
        return 4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * up


@pytest.mark.parametrize("cls, interleaved", [(_Interleaved, True), (_Stacked, False)])
def test_the_eager_layout_is_read_off_the_experts_own_activation(cls: type, interleaved: bool):
    from interp_engine.expert_neurons import hf_experts_acts, hf_experts_gate_up, hf_gate_up_interleaved

    torch.manual_seed(0)
    experts = cls()
    assert hf_gate_up_interleaved(experts) is interleaved
    x = torch.randn(4, H)
    ids = torch.tensor([[0, 1], [2, 0], [1, 2], [0, 2]])
    with torch.no_grad():
        gate, up = hf_experts_gate_up(experts, x, ids)
        acts = hf_experts_acts(experts, x, ids)
    joined = torch.stack([gate, up], -1).flatten(-2) if interleaved else torch.cat([gate, up], -1)
    torch.testing.assert_close(experts._apply_gate(joined), acts)


def test_an_activation_whose_layout_cannot_be_told_is_refused():
    from interp_engine.expert_neurons import hf_gate_up_interleaved

    class _Odd(_Interleaved):
        def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
            return gate_up[..., :D] + 1  # never zero

    with pytest.raises(ValueError, match="cannot tell whether gate and up are interleaved"):
        hf_gate_up_interleaved(_Odd())
