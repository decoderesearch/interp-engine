"""Which requests carry a LoRA adapter to vLLM, and that the rest are sent exactly as before.

An adapter rides on a request as vLLM's ``LoRARequest``, so capture with an adapter is the same
forward the worker hooks already read: the hooks fire in the adapted model, every point included.
These tests drive the real request methods against a fake engine and assert on what was asked of
vLLM: CPU-only, no vLLM needed. That the adapted forward reads the same activations as HF with the
adapter applied is a GPU question, answered by ``benchmarks/lora_capture_parity.py``.
"""

from __future__ import annotations

import asyncio
import sys
import types
from typing import Any

import pytest
import torch

from interp_engine.residual_basis import vllm_residual_basis
from interp_engine.sampling import RecommendedSampling
from interp_engine.vllm_backend import VLLMModel
from interp_engine.vllm_capture import encode_tensor_payload

PROMPT = list(range(12))
WIDTH = 8
#: The multilayer NLA's read: the residual stream after each of blocks 8..35 of a 36-block model.
MULTILAYER = [("resid_post", b) for b in range(8, 36)]
ADAPTER = "/adapters/taboo-gold"


class _FakeEngine:
    """Records each request and its adapter, and answers captures for whatever was registered."""

    def __init__(self) -> None:
        self.requests: list[tuple[dict, Any]] = []
        self.calls: list[str] = []
        self.registered: dict[str, list[str]] = {}
        self.base_signature_used = 0

    async def collective_rpc(self, method: str, args: tuple = ()) -> Any:
        self.calls.append(method)
        if method == "register_capture":
            self.registered[args[0]] = list(args[1])
            return [None]
        if method in ("collect_request", "drain_request"):
            points = self.registered.get(args[0], [])
            if method == "collect_request":
                self.registered.pop(args[0], None)
            return [{p: encode_tensor_payload(torch.zeros(len(PROMPT), WIDTH)) for p in points}]
        return [None]

    async def generate(self, prompt: dict, sampling_params: Any, request_id: str, **kw: Any):
        if not kw:
            self.base_signature_used += 1
        self.requests.append((prompt, kw.get("lora_request")))
        yield types.SimpleNamespace(
            outputs=[types.SimpleNamespace(text="hi", token_ids=(1, 2), finish_reason="length", logprobs=None)]
        )

    def adapters(self) -> list[str | None]:
        return [None if lora is None else lora.lora_path for _, lora in self.requests]


@pytest.fixture(autouse=True)
def _fake_vllm(monkeypatch: pytest.MonkeyPatch) -> None:
    vllm = types.ModuleType("vllm")

    class SamplingParams:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw

    params = types.ModuleType("vllm.sampling_params")

    class RequestOutputKind:
        DELTA = "delta"
        FINAL_ONLY = "final_only"

    lora = types.ModuleType("vllm.lora.request")
    lora.LoRARequest = lambda name, lora_id, path: types.SimpleNamespace(name=name, lora_id=lora_id, lora_path=path)  # type: ignore[attr-defined]
    vllm.SamplingParams = SamplingParams  # type: ignore[attr-defined]
    params.RequestOutputKind = RequestOutputKind  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", params)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", lora)
    monkeypatch.setattr("interp_engine.vllm_backend.read_resid_post_from_output", lambda out, layers: {})


def _model(engine: _FakeEngine, *, max_lora_rank: int | None = 16) -> Any:
    """A VLLMModel with only the attributes these request paths touch (``__init__`` loads a model)."""
    model = object.__new__(VLLMModel)
    model.engine = engine
    model._engine_kwargs = {"enforce_eager": True}
    model._hidden_size = WIDTH
    model._residual_basis = vllm_residual_basis(architecture="Qwen3ForCausalLM")
    model._layer_ids = []
    model._global_intervention = None
    model.tokenizer = types.SimpleNamespace(decode=lambda ids, **kw: " ".join(map(str, ids)), eos_token_id=None)
    model._attn_dims = {"layer_types": (), "first_kv_shared_layer": None, "head_dim": WIDTH}
    model.tensor_parallel_size = 1
    model._recommended_sampling = RecommendedSampling()
    model.max_lora_rank = max_lora_rank
    model._lora_ids = {}
    return model


def _drive(scenario: Any, **model_kw: Any) -> _FakeEngine:
    engine = _FakeEngine()
    asyncio.run(scenario(_model(engine, **model_kw)))
    return engine


def test_a_multilayer_capture_runs_one_adapted_forward() -> None:
    """All 28 blocks come back from ONE request, and that request carries the adapter."""
    out: dict = {}

    async def scenario(model: Any) -> None:
        out.update(await model.capture(PROMPT, MULTILAYER, lora_path=ADAPTER))

    engine = _drive(scenario)
    assert engine.adapters() == [ADAPTER]
    assert sorted(a.layer for a in out) == list(range(8, 36))
    assert all(t.shape == (len(PROMPT), WIDTH) for t in out.values())


def test_a_capture_without_an_adapter_is_sent_as_before() -> None:
    """No ``lora_request`` keyword at all, so a base-weights request is byte-for-byte unchanged."""

    async def scenario(model: Any) -> None:
        await model.capture(PROMPT, MULTILAYER)
        await model.generate_full(PROMPT, max_tokens=2)

    engine = _drive(scenario)
    assert engine.adapters() == [None, None]
    assert engine.base_signature_used == 2


@pytest.mark.parametrize(
    "call",
    [
        lambda m: m.capture_resid_post(PROMPT, [24], lora_path=ADAPTER),
        lambda m: m.capture_generation(PROMPT, MULTILAYER, max_tokens=2, lora_path=ADAPTER),
        lambda m: m.generate_full(PROMPT, max_tokens=2, lora_path=ADAPTER),
    ],
    ids=["capture_resid_post", "capture_generation", "generate_full"],
)
def test_each_request_path_carries_the_adapter(call: Any) -> None:
    async def scenario(model: Any) -> None:
        await call(model)

    assert _drive(scenario).adapters() == [ADAPTER]


def test_the_streams_carry_the_adapter() -> None:
    async def scenario(model: Any) -> None:
        async for _ in model.capture_generation_stream(PROMPT, MULTILAYER, max_tokens=2, lora_path=ADAPTER):
            pass
        async for _ in model.generate_steps(PROMPT, max_tokens=2, lora_path=ADAPTER):
            pass

    assert _drive(scenario).adapters() == [ADAPTER, ADAPTER]


def test_one_adapter_keeps_one_id_and_two_adapters_get_two() -> None:
    """vLLM caches an adapter by id, so a path must map to the same id on every request."""

    async def scenario(model: Any) -> None:
        await model.capture(PROMPT, MULTILAYER, lora_path=ADAPTER)
        await model.generate_full(PROMPT, max_tokens=2, lora_path="/adapters/taboo-moon")
        await model.capture(PROMPT, MULTILAYER, lora_path=ADAPTER)

    engine = _drive(scenario)
    ids = [lora.lora_id for _, lora in engine.requests]
    assert ids[0] == ids[2] != ids[1]


def test_an_adapter_on_an_engine_without_lora_is_refused_before_anything_is_sent() -> None:
    """Refused up front: no request issued and no capture left registered in the worker."""
    engine = _FakeEngine()
    model = _model(engine, max_lora_rank=None)
    with pytest.raises(ValueError, match="max_lora_rank"):
        asyncio.run(model.capture(PROMPT, MULTILAYER, lora_path=ADAPTER))
    with pytest.raises(ValueError, match="max_lora_rank"):
        asyncio.run(model.capture_generation(PROMPT, MULTILAYER, lora_path=ADAPTER))
    assert engine.requests == []
    assert "register_capture" not in engine.calls
