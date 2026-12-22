"""Per-expert MoE neurons: the addressing helpers, the rebuild's bookkeeping, and the transformers reference.

The vLLM side needs an engine and lives in ``test_moe_expert_neurons_gpu.py``. What is checked here is
everything that can go wrong without one:

- the ``(expert, unit)`` <-> flat-index convention a dashboard addresses neurons by;
- :func:`_per_expert`, which every adapter's rebuild runs through and which has exactly the bug surface
  that passes a shape check -- a row written back to the wrong slot is a real activation of a real
  expert, in a plausible place;
- :func:`hf_expert_decomposition`, the reference the vLLM capture is validated against. It is checked
  against the transformers block's *own output*: recombining its activations through the down
  projections and routing weights must reproduce what the block returned, so a reference that read
  gate and up the wrong way round, or paired weights with the wrong slots, fails here first.
"""

from __future__ import annotations

import pytest
import torch

from interp_engine.vllm_capture.moe_experts import (
    EXPERT_POINTS,
    ExpertAdapter,
    ExpertDecomposition,
    _per_expert,
    closure_error,
    flat_neuron_ids,
    neuron,
    to_dense,
)


def _decomp(T: int = 5, k: int = 2, d: int = 3, n_experts: int = 4, seed: int = 0) -> ExpertDecomposition:
    g = torch.Generator().manual_seed(seed)
    indices = torch.stack([torch.randperm(n_experts, generator=g)[:k] for _ in range(T)])
    return ExpertDecomposition(
        indices=indices, weights=torch.rand(T, k, generator=g), acts=torch.randn(T, k, d, generator=g)
    )


def test_the_expert_points_are_named_like_the_routing_rows_they_complete():
    assert EXPERT_POINTS == ("expert_act", "expert_indices", "expert_weights", "expert_gate", "expert_up")


def test_a_flat_neuron_id_is_expert_major():
    ids = flat_neuron_ids(torch.tensor([[2, 0]]), d_expert=3)
    assert ids.tolist() == [[[6, 7, 8], [0, 1, 2]]]


def test_dense_scatters_each_slot_into_its_experts_block():
    d = _decomp()
    dense = to_dense(d, n_experts=4)
    assert dense.shape == (5, 12)
    for t in range(5):
        for s in range(2):
            e = int(d.indices[t, s])
            assert torch.equal(dense[t, e * 3 : (e + 1) * 3], d.acts[t, s])
        unused = set(range(4)) - set(d.indices[t].tolist())
        for e in unused:
            assert not dense[t, e * 3 : (e + 1) * 3].any()


def test_one_neuron_is_zero_where_its_expert_was_not_chosen():
    d = _decomp()
    col = neuron(d, expert=1, unit=2)
    dense = to_dense(d, n_experts=4)
    assert torch.equal(col, dense[:, 1 * 3 + 2])


def test_per_expert_writes_every_slot_back_to_its_own_row():
    """Each expert sees only its tokens, and its output lands in the slot that routed there."""
    x = torch.arange(4.0).unsqueeze(-1)  # token t carries the value t
    indices = torch.tensor([[1, 0], [0, 2], [2, 1], [1, -1]])

    def fn(e: int, rows: torch.Tensor) -> torch.Tensor:
        return torch.cat([rows, torch.full_like(rows, float(e))], -1)  # (token, expert)

    out = _per_expert(x, indices, 2, fn, torch.float32)
    for t in range(4):
        for s in range(2):
            e = int(indices[t, s])
            if e < 0:
                assert not out[t, s].any(), "an unrouted slot is left zero"
            else:
                assert out[t, s].tolist() == [t, e]


class _DenseAdapter(ExpertAdapter):
    """Plain unquantized experts, routed by a fixed table: the smallest thing `recombine` can be checked on."""

    def __init__(self, w13: torch.Tensor, w2: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor):
        from interp_engine.vllm_capture.expert_weights import from_block

        self._dense = from_block(w13, w2, None, None)
        self._ids, self._w = indices, weights
        self.n_experts, self.top_k = w13.shape[0], indices.shape[1]

    def _load_weights(self):  # noqa: ANN202
        return self._dense

    def route(self, x, router_logits):  # noqa: ANN001
        return self._w, self._ids

    def activate(self, gate_up):  # noqa: ANN001
        gate, up = gate_up.chunk(2, -1)
        return torch.nn.functional.silu(gate) * up


def test_recombine_reproduces_a_reference_moe_exactly():
    torch.manual_seed(0)
    T, H, d, E, k = 7, 8, 5, 4, 2
    x = torch.randn(T, H, dtype=torch.float64)
    w13, w2 = torch.randn(E, 2 * d, H, dtype=torch.float64), torch.randn(E, H, d, dtype=torch.float64)
    indices = torch.stack([torch.randperm(E)[:k] for _ in range(T)])
    weights = torch.rand(T, k, dtype=torch.float64)
    ref = torch.zeros(T, H, dtype=torch.float64)
    for t in range(T):
        for s in range(k):
            e = int(indices[t, s])
            g, u = (w13[e] @ x[t]).chunk(2)
            ref[t] += weights[t, s] * (w2[e] @ (torch.nn.functional.silu(g) * u))
    adapter = _DenseAdapter(w13, w2, indices, weights)
    decomp = adapter.decompose(x)
    stats = closure_error(adapter, decomp, ref)
    assert stats["max_abs"] < 1e-5 * ref.abs().max().item()


# --- the transformers reference --------------------------------------------------------------------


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
        torch.nn.init.normal_(p, std=0.2)  # the default init leaves the experts' weights near zero
    return model


def test_the_reference_recombines_to_the_blocks_own_output():
    from interp_engine.expert_neurons import hf_expert_decomposition

    model = _tiny_olmoe()
    block = model.model.layers[1].mlp
    x = torch.randn(1, 6, 32)
    with torch.no_grad():
        out = block(x)
        out = out[0] if isinstance(out, tuple) else out
        decomp = hf_expert_decomposition(block, x)
    assert decomp.acts.shape == (6, 2, 16) and decomp.indices.shape == (6, 2)
    experts = block.experts
    recombined = torch.zeros(6, 32)
    for t in range(6):
        for s in range(2):
            e = int(decomp.indices[t, s])
            recombined[t] += decomp.weights[t, s] * (experts.down_proj[e] @ decomp.acts[t, s])
    torch.testing.assert_close(recombined, out.reshape(6, 32), rtol=1e-4, atol=1e-5)


def test_the_eager_backend_serves_expert_act_as_the_reference_computes_it(tmp_path):
    """``capture(..., "expert_act.L")`` on the eager backend is the reference on the block's real input.

    The capture hooks the experts module and reads transformers' own routing; the reference re-routes
    from ``mlp_in``. Agreeing means both the routing it read and the slot layout are the block's own.
    """
    from interp_engine import capture, load_model
    from interp_engine.expert_neurons import hf_expert_decomposition

    _tiny_olmoe().save_pretrained(tmp_path)
    model = load_model(str(tmp_path), backend="eager", dtype="float32", device="cpu")
    tokens = torch.tensor([[1, 5, 9, 2, 33, 7]])
    cache = capture(model, tokens, ["expert_act.1", "expert_indices.1", "mlp_in.1"])
    acts = cache["expert_act", 1]
    assert acts.shape == (1, 6, 2, 16)
    block = model.hf_model.model.layers[1].mlp
    with torch.no_grad():
        ref = hf_expert_decomposition(block, cache["mlp_in", 1])
    torch.testing.assert_close(acts.reshape(6, 2, 16), ref.acts, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(cache["expert_indices", 1].reshape(6, 2).long(), ref.indices)
    assert model.serves("expert_act", 1)


@pytest.mark.parametrize("chunk", [1, 3, 16])
def test_the_batched_rebuild_matches_the_per_expert_loop(chunk: int):
    """`_grouped` (padded bmm, the path capture takes on small batches) against `_per_expert` (the reference loop)."""
    from interp_engine.vllm_capture.moe_experts import _grouped

    torch.manual_seed(1)
    T, H, d, E = 9, 8, 5, 6
    x = torch.randn(T, H)
    w13 = torch.randn(E, 2 * d, H)
    # Skewed routing, an unused expert (5) and one unrouted slot: the cases padding has to get right.
    indices = torch.tensor([[0, 1], [0, 2], [0, 3], [1, 0], [4, 0], [2, 1], [3, 0], [0, 4], [1, -1]])

    def activate(gu: torch.Tensor) -> torch.Tensor:
        gate, up = gu.chunk(2, -1)
        return torch.nn.functional.silu(gate) * up

    def act(e: int, rows: torch.Tensor) -> torch.Tensor:
        return activate(rows @ w13[e].T)

    looped = _per_expert(x, indices, d, act, torch.float32)
    batched = _grouped(x, indices, E, d, lambda ids: w13[ids], activate, chunk)
    torch.testing.assert_close(batched, looped)
    assert not batched[8, 1].any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_sorted_rebuild_matches_the_per_expert_loop(dtype: torch.dtype):
    """`_sorted` (one gather, one GEMM per expert into one buffer, one activation, one scatter: the path
    capture takes on prefills) against `_per_expert`, with an unused expert and an unrouted slot."""
    from interp_engine.vllm_capture.moe_experts import _sorted

    torch.manual_seed(2)
    T, H, d, E = 9, 8, 5, 6
    x = torch.randn(T, H).to(dtype)
    w13 = torch.randn(E, 2 * d, H).to(dtype)
    indices = torch.tensor([[0, 1], [0, 2], [0, 3], [1, 0], [4, 0], [2, 1], [3, 0], [0, 4], [1, -1]])

    class _Sorted(ExpertAdapter):
        n_experts, d_expert = E, d

        def w13_of(self, expert):  # noqa: ANN001
            return w13[expert], None

        def activate(self, gate_up):  # noqa: ANN001
            gate, up = gate_up.chunk(2, -1)
            return torch.nn.functional.silu(gate) * up

        def act(self, expert, rows):  # noqa: ANN001
            return self.activate(torch.nn.functional.linear(rows, w13[expert]).float())

    adapter = _Sorted()
    assert adapter.sorted_path
    got = _sorted(x, indices, adapter)
    want = _per_expert(x, indices, d, adapter.act, torch.float32).to(dtype)
    assert got.dtype == dtype
    torch.testing.assert_close(got, want)
    assert not got[8, 1].any()


@pytest.mark.parametrize("interleaved", [False, True])
def test_a_neuron_selection_rebuilds_only_those_neurons_with_the_same_values(interleaved: bool):
    """`select_acts` (the targeted path a dashboard's neuron read takes) against the full rebuild, for both
    gate/up layouts: stacked (gate rows then up rows) and interleaved (Inkling 2, gpt-oss)."""
    torch.manual_seed(3)
    T, H, d, E, k = 9, 8, 5, 6, 2
    x = torch.randn(T, H, dtype=torch.float64)
    w13, w2 = torch.randn(E, 2 * d, H, dtype=torch.float64), torch.randn(E, H, d, dtype=torch.float64)
    indices = torch.tensor([[0, 1], [0, 2], [0, 3], [1, 0], [4, 0], [2, 1], [3, 0], [0, 4], [1, -1]])
    adapter = _DenseAdapter(w13, w2, indices, torch.rand(T, k, dtype=torch.float64))
    if interleaved:
        adapter.interleaved = True
        adapter.activate = lambda gu: torch.nn.functional.silu(gu[..., 0::2]) * gu[..., 1::2]  # type: ignore[method-assign]
    full = adapter.decompose(x)
    wanted = {0: [3, 1], 4: [1], 5: [2]}  # expert 5 is never routed
    compact, units = adapter.select_acts(x, indices, wanted)
    assert units.tolist() == [1, 2, 3] and compact.shape == (T, k, 3)
    for e, us in wanted.items():
        for u in us:
            got = neuron(ExpertDecomposition(indices, full.weights, compact), e, units.tolist().index(u))
            torch.testing.assert_close(got, neuron(full, e, u))
    assert not compact[indices == 2].any()  # an expert nobody asked for is not rebuilt
