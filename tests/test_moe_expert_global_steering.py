"""Global steering of ``expert_act`` (``set_steering``) on the vLLM worker, without an engine.

The per-request write is checked end to end on a GPU (``test_moe_expert_neurons_gpu.py``, which also
holds the global form against it). What is checked here is what can go wrong without one:

- the global hooks on a toy MoE block move its output exactly as editing the down projection would;
- a second install replaces the first, and clearing takes every hook and every trace of the write off
  the block -- a leftover would steer every later request with nothing to say so;
- a capture under a global steer reads the steered activation, as it does under a per-request one;
- a per-request steer at the same site composes on top of the global one (its ops read the globally
  steered activation), which is what two ops of one spec do;
- the refusals: the routing points, a graph-replaying engine, and on the client ``vllm-static``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from interp_engine.address import Address
from interp_engine.expert_neurons import expert_neuron_steering
from interp_engine.residual_basis import vllm_residual_basis
from interp_engine.steer_specs import steering_spec_to_worker_specs
from interp_engine.vllm_backend import VLLMModel
from interp_engine.vllm_capture import (
    decode_tensor_payload,
    worker_clear_steering,
    worker_collect_capture,
    worker_install_capture,
    worker_install_steering,
)
from interp_engine.vllm_capture.moe_experts import ExpertAdapter, ExpertWrite, global_expert_write

T, H, D, E, K = 9, 8, 5, 4, 2


class _Adapter(ExpertAdapter):
    """Plain fp32 experts, routed by the block's fixed table."""

    def __init__(self, block: Inkling2MoE) -> None:
        from interp_engine.vllm_capture.expert_weights import from_block

        self._dense = from_block(block.w13, block.w2, None, None)
        self.block = block
        self.n_experts, self.top_k = E, K

    def _load_weights(self):  # noqa: ANN202
        return self._dense

    def route(self, x, router_logits):  # noqa: ANN001
        return self.block.weights.float(), self.block.ids

    def activate(self, gate_up):  # noqa: ANN001
        gate, up = gate_up.chunk(2, -1)
        return torch.nn.functional.silu(gate) * up


class Inkling2MoE(nn.Module):
    """A toy MoE block. Named so :func:`find_moe_block` takes it for one (``forward(x)``); its adapter is
    pre-set on it, which is where :func:`adapter_for` looks first."""

    def __init__(self) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.w13 = torch.randn(E, 2 * D, H, generator=g, dtype=torch.float32)
        self.w2 = torch.randn(E, H, D, generator=g, dtype=torch.float32)
        self.ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)])
        self.weights = torch.rand(T, K, generator=g, dtype=torch.float32)
        self._ie_expert_adapter = _Adapter(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(x.shape[0], H, dtype=x.dtype)
        for t in range(x.shape[0]):
            for s in range(K):
                e = int(self.ids[t, s])
                gate, up = (self.w13[e] @ x[t]).chunk(2)
                out[t] += self.weights[t, s] * (self.w2[e] @ (torch.nn.functional.silu(gate) * up))
        return out


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = Inkling2MoE()


def _worker() -> SimpleNamespace:
    trunk = nn.Module()
    trunk.layers = nn.ModuleList([_Layer(), _Layer()])
    model = nn.Module()
    model.model = trunk
    model.anchor = nn.Parameter(torch.zeros(1, dtype=torch.float32))  # the dtype the worker reads
    return SimpleNamespace(model_runner=SimpleNamespace(model=model))


def _block(worker: SimpleNamespace, layer: int = 1) -> Inkling2MoE:
    return worker.model_runner.model.model.layers[layer].mlp


X = torch.randn(T, H, generator=torch.Generator().manual_seed(1), dtype=torch.float32)


def _out(worker: SimpleNamespace, layer: int = 1) -> torch.Tensor:
    with torch.no_grad():
        return _block(worker, layer)(X)


def _busiest(block: Inkling2MoE) -> int:
    return int(torch.bincount(block.ids.flatten(), minlength=E).argmax())


def _specs(layer: int, expert: int, unit: int, **op: Any) -> list[dict]:
    return steering_spec_to_worker_specs(expert_neuron_steering(layer, expert, unit, (E, D), **op))


def _edited(expert: int, unit: int, factor: float) -> torch.Tensor:
    """The block's output with column ``unit`` of ``W2[expert]`` scaled, on a fresh worker with no hooks:
    what a neuron scale steer means."""
    worker = _worker()
    _block(worker).w2[expert][:, unit] *= factor
    return _out(worker)


@pytest.mark.parametrize("factor", [3.0, 0.0])
def test_a_global_expert_steer_equals_editing_its_down_column(factor: float) -> None:
    worker = _worker()
    expert = _busiest(_block(worker))
    base = _out(worker)
    worker_install_steering(worker, _specs(1, expert, 2, scale=factor))
    try:
        steered = _out(worker)
        assert not torch.equal(steered, base)
        torch.testing.assert_close(steered, _edited(expert, 2, factor), rtol=1e-4, atol=1e-4)
        # Only the steered layer: the other block is untouched.
        torch.testing.assert_close(_out(worker, 0), _out(_worker(), 0))
    finally:
        worker_clear_steering(worker)


def test_a_global_add_moves_only_the_tokens_routed_to_the_expert() -> None:
    worker = _worker()
    block = _block(worker)
    expert = _busiest(block)
    base = _out(worker)
    worker_install_steering(worker, _specs(1, expert, 4, add=0.5))
    try:
        steered = _out(worker)
    finally:
        worker_clear_steering(worker)
    want = base.clone()
    for t in range(T):
        for s in range(K):
            if int(block.ids[t, s]) == expert:
                want[t] += block.weights[t, s] * block.w2[expert][:, 4] * 0.5
    torch.testing.assert_close(steered, want, rtol=1e-4, atol=1e-4)


class _LensHandle:
    """Stands in for a global lens intervention's hook, which shares the worker's handle list."""

    removed = False

    def remove(self) -> None:
        self.removed = True


def test_reinstalling_replaces_and_clearing_restores() -> None:
    worker = _worker()
    block = _block(worker)
    expert = _busiest(block)
    base = _out(worker)
    lens = _LensHandle()
    worker._np_steering = [lens]
    worker_install_steering(worker, _specs(1, expert, 2, scale=3.0))
    worker_install_steering(worker, _specs(1, expert, 2, scale=3.0))  # replaces: not 9x
    try:
        torch.testing.assert_close(_out(worker), _edited(expert, 2, 3.0), rtol=1e-4, atol=1e-4)
        assert not lens.removed, "a second set_steering took a lens intervention off with it"
    finally:
        worker_clear_steering(worker)
    assert lens.removed, "clear_steering clears the lens intervention too"
    assert torch.equal(_out(worker), base)
    assert not block._forward_pre_hooks and not block._forward_hooks
    assert global_expert_write(block, 1) is None
    assert not any(k.startswith("_ie_global_expert") for k in block.__dict__)


def test_a_capture_under_a_global_steer_reads_the_steered_activation() -> None:
    worker = _worker()
    block = _block(worker)
    expert = _busiest(block)

    def capture() -> torch.Tensor:
        worker_install_capture(worker, ["expert_act.1"])
        _out(worker)
        return decode_tensor_payload(worker_collect_capture(worker)["expert_act.1"]).reshape(T, K, D)

    base = capture()
    worker_install_steering(worker, _specs(1, expert, 2, scale=3.0))
    try:
        steered = capture()
    finally:
        worker_clear_steering(worker)
    routed = block.ids == expert
    want = base.clone()
    want[routed, 2] *= 3.0
    torch.testing.assert_close(steered, want, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(capture(), base)


def test_a_request_steer_composes_on_top_of_the_global_one() -> None:
    """What ``_mk_expert_write_hooks`` computes under a global write: the request's ops read the globally
    steered activation. The sum of the two deltas is then the delta of both specs applied in order, as
    one write -- on supports that only partly overlap, so the re-indexing between them is exercised."""
    block = Inkling2MoE()
    adapter = block._ie_expert_adapter
    x = X.float()
    ids = block.ids
    e0, e1 = int(ids[0, 0]), int(ids[0, 1])
    other = next(e for e in range(E) if e not in (e0, e1))
    g_specs = _specs(1, e0, 1, scale=2.0) + _specs(1, other, 0, add=1.0)
    r_specs = _specs(1, e0, 1, clamp=(None, 0.1)) + _specs(1, e1, 3, add=-0.5)
    dev = torch.device("cpu")
    g, r, both = (ExpertWrite(s, E, D, dev) for s in (g_specs, r_specs, g_specs + r_specs))

    _, g_delta = g.apply(adapter, ids, x=x)
    r_slots = r.slots(ids)
    r_sub = r.support_acts(adapter, x, r_slots) + g.laid_onto(r, g_delta).view(T, -1)
    r_delta = r.delta(r_sub, r_slots)

    total = torch.zeros(T, K, D, dtype=torch.float32)
    g.add_to(total, g.slots(ids), g_delta)
    r.add_to(total, r_slots, r_delta)
    want = torch.zeros(T, K, D, dtype=torch.float32)
    b_slots, b_delta = both.apply(adapter, ids, x=x)
    both.add_to(want, b_slots, b_delta)
    assert want.abs().sum() > 0
    torch.testing.assert_close(total, want)


def test_a_routing_point_is_refused_and_nothing_is_left_installed() -> None:
    worker = _worker()
    block = _block(worker)
    specs = _specs(1, 0, 0, scale=0.0) + [{**_specs(1, 0, 0, scale=0.0)[0], "point": "expert_indices"}]
    with pytest.raises(ValueError, match="router's decision"):
        worker_install_steering(worker, specs)
    assert not block._forward_pre_hooks and not block._forward_hooks
    assert getattr(worker, "_np_steering", []) == []


def test_a_global_expert_steer_is_refused_on_a_graph_replaying_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _worker()
    monkeypatch.setattr("interp_engine.vllm_capture.requests.refuse_writes_reason", lambda what: f"{what}: no")
    with pytest.raises(ValueError, match="Writing 'expert_act': no"):
        worker_install_steering(worker, _specs(1, 0, 0, scale=0.0))
    assert not _block(worker)._forward_pre_hooks


def test_a_vector_of_the_wrong_width_is_refused() -> None:
    worker = _worker()
    specs = [{**_specs(1, 0, 0, scale=0.0)[0], "vector": [1.0] * (E * D + 1)}]
    with pytest.raises(ValueError, match="neuron basis"):
        worker_install_steering(worker, specs)
    assert not _block(worker)._forward_pre_hooks


# --- the client ------------------------------------------------------------------------------------


class _Engine:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple]] = []

    async def collective_rpc(self, method: str, args: tuple = ()) -> Any:
        self.calls.append((method, args))
        return [None]


def _client(**engine_kwargs: Any) -> Any:
    model = object.__new__(VLLMModel)
    model.engine = _Engine()
    model._engine_kwargs = {"enforce_eager": True, **engine_kwargs}
    model._residual_basis = vllm_residual_basis(architecture="Qwen3MoeForCausalLM")
    model._global_intervention = None
    return model


def test_the_client_sends_a_global_expert_steer_to_the_worker() -> None:
    model = _client()
    specs = _specs(1, 2, 3, scale=0.0)
    asyncio.run(model.set_steering(specs))
    assert model.engine.calls == [("install_steering", (specs,))]
    asyncio.run(model.clear_steering())
    assert model.engine.calls[-1] == ("clear_steering", ())


def test_the_client_refuses_a_global_steer_of_the_routing() -> None:
    model = _client()
    with pytest.raises(ValueError, match="router's decision"):
        asyncio.run(model.set_steering([{**_specs(1, 2, 3, scale=0.0)[0], "point": "expert_weights"}]))
    assert model.engine.calls == []


def test_the_client_refuses_a_global_expert_steer_on_vllm_static() -> None:
    """The same refusal a per-request steer gets: a static write tap cannot hold an expert point."""
    model = _client(enforce_eager=False)
    model._static_writes = frozenset({Address("resid_post", 1)})
    with pytest.raises(ValueError, match="expert_act"):
        asyncio.run(model.set_steering(_specs(1, 2, 3, scale=0.0)))
    model._static_writes = frozenset()
    with pytest.raises(Exception, match="(?i)graph"):
        asyncio.run(model.set_steering(_specs(1, 2, 3, scale=0.0)))
    assert model.engine.calls == []
