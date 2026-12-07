"""The ``head`` stream reduction: a hyper-connection model's own stream-collapse head.

What is pinned here, all on CPU:

- :func:`apply_stream_head` is the reference formula (the one transformers' ``DeepseekV4HyperHead``
  computes), and it is NOT the mean -- per-token gates that do not sum to one.
- ``reduce_streams(..., "head")`` needs the head and refuses without it; a single-stream trunk refuses
  ``"head"`` like any other reduction, before anything runs.
- :func:`find_stream_head` finds both layouts it knows (vLLM's parameters on the model, transformers'
  ``hc_head`` module) and nothing else -- in particular not a per-layer hyper-connection that happens
  to share transformers' parameter names.
- the worker read-out applies ``final_stream_reduce`` at ``final_layer`` only, for every type, and the
  client-side reducer does the same at the model's last layer.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F

from interp_engine.lens_stream import _reduce
from interp_engine.residual_basis import (
    STREAM_REDUCTIONS,
    ResidualBasis,
    ResidualBasisUnsupported,
    reduce_streams,
)
from interp_engine.stream_head import StreamHead, apply_stream_head, find_stream_head
from interp_engine.vllm_capture import (
    _get_demux,
    decode_tensor_payload,
    encode_tensor_payload,
    worker_lens_capture_readout,
    worker_set_lens_jacobians,
)

N_STREAMS = 4
D_MODEL = 8
VOCAB = 10
RMS_EPS = 1e-6
HC_EPS = 1e-6


def make_head(seed: int = 0) -> StreamHead:
    g = torch.Generator().manual_seed(seed)
    return StreamHead(
        fn=torch.randn(N_STREAMS, N_STREAMS * D_MODEL, generator=g),
        base=torch.randn(N_STREAMS, generator=g),
        scale=torch.rand(1, generator=g) + 0.5,
        rms_eps=RMS_EPS,
        hc_eps=HC_EPS,
    )


def reference(x: torch.Tensor, head: StreamHead) -> torch.Tensor:
    """transformers' DeepseekV4HyperHead.forward, transcribed."""
    flat = x.flatten(-2).float()
    flat = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + head.rms_eps)
    mixes = F.linear(flat, head.fn.float())
    pre = torch.sigmoid(mixes * head.scale.float() + head.base.float()) + head.hc_eps
    return (pre.unsqueeze(-1) * x).sum(dim=-2).to(x.dtype)


def test_the_head_is_the_reference_formula():
    head = make_head()
    x = torch.randn(5, N_STREAMS, D_MODEL)
    assert torch.allclose(apply_stream_head(x, head), reference(x, head), atol=1e-6)


def test_the_head_is_not_the_mean():
    head = make_head()
    x = torch.randn(5, N_STREAMS, D_MODEL)
    assert not torch.allclose(apply_stream_head(x, head), x.mean(dim=-2), atol=1e-3)


def test_reduce_streams_applies_the_head_and_needs_it():
    assert "head" in STREAM_REDUCTIONS
    head = make_head()
    x = torch.randn(3, N_STREAMS, D_MODEL)
    assert torch.allclose(reduce_streams(x, "head", n_streams=N_STREAMS, head=head), reference(x, head), atol=1e-6)
    with pytest.raises(ValueError, match="stream-collapse head"):
        reduce_streams(x, "head", n_streams=N_STREAMS)


def test_a_stack_of_the_wrong_width_is_refused():
    with pytest.raises(ValueError, match="d_model"):
        apply_stream_head(torch.randn(2, N_STREAMS, D_MODEL + 1), make_head())
    with pytest.raises(ValueError, match="streams"):
        apply_stream_head(torch.randn(2, N_STREAMS + 1, D_MODEL), make_head())


def test_a_single_stream_trunk_refuses_head():
    with pytest.raises(ResidualBasisUnsupported, match="no stream axis"):
        ResidualBasis(n_streams=1).require_stream_reduction("head")


def test_a_hyper_connection_trunk_accepts_head_without_an_index():
    basis = ResidualBasis(n_streams=N_STREAMS, lens_valid=False)
    basis.require_stream_reduction("head", point="resid_streams")
    with pytest.raises(ValueError, match="meaningless"):
        basis.require_stream_reduction("head", 0, point="resid_streams")


# --- finding the head ------------------------------------------------------------------------------


class VllmLayout(torch.nn.Module):
    """vLLM's DeepseekV4Model: the head's parameters and both epsilons on the model itself."""

    def __init__(self, head: StreamHead) -> None:
        super().__init__()
        self.hc_head_fn = torch.nn.Parameter(head.fn.clone(), requires_grad=False)
        self.hc_head_base = torch.nn.Parameter(head.base.clone(), requires_grad=False)
        self.hc_head_scale = torch.nn.Parameter(head.scale.clone(), requires_grad=False)
        self.rms_norm_eps = head.rms_eps
        self.hc_eps = head.hc_eps


class HFHyperHead(torch.nn.Module):
    def __init__(self, head: StreamHead) -> None:
        super().__init__()
        self.input_norm = SimpleNamespace(eps=head.rms_eps)
        self.eps = head.hc_eps
        self.hc_fn = torch.nn.Parameter(head.fn.clone())
        self.hc_base = torch.nn.Parameter(head.base.clone())
        self.hc_scale = torch.nn.Parameter(head.scale.clone())


class HFLayout(torch.nn.Module):
    """transformers' DeepseekV4Model: a per-layer hyper-connection with the same names, then `hc_head`."""

    def __init__(self, head: StreamHead) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([HFHyperHead(make_head(seed=99))])
        self.hc_head = HFHyperHead(head)


@pytest.mark.parametrize("layout", [VllmLayout, HFLayout])
def test_find_stream_head_reads_each_known_layout(layout):
    head = make_head()
    found = find_stream_head(torch.nn.Sequential(layout(head)))
    assert found is not None
    assert torch.equal(found.fn, head.fn) and torch.equal(found.base, head.base)
    assert torch.equal(found.scale, head.scale)
    assert (found.rms_eps, found.hc_eps) == (RMS_EPS, HC_EPS)


def test_a_model_without_a_head_has_none():
    assert find_stream_head(torch.nn.Sequential(torch.nn.Linear(2, 2))) is None


# --- the read-out: the override lands at the final layer only -------------------------------------

LAYERS = [0, 1, 2]
FINAL = 2


class StubModel(VllmLayout):
    """Final norm + ``compute_logits`` (the read-out's whole surface), with a head attached."""

    def __init__(self, head: StreamHead) -> None:
        super().__init__(head)
        self.norm = torch.nn.Identity()
        self.w_u = torch.randn(VOCAB, D_MODEL, generator=torch.Generator().manual_seed(5))

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden.float() @ self.w_u.T


def make_worker(head: StreamHead) -> SimpleNamespace:
    return SimpleNamespace(model_runner=SimpleNamespace(model=StubModel(head)))


def spec(final_stream_reduce: str | None) -> dict:
    options = {
        "types": [{"layers": LAYERS, "jacobian": True}, {"layers": LAYERS, "jacobian": False}],
        "top_n": VOCAB,
        "softcap": None,
        "chunk_positions": 2,
        "point": "resid_streams",
        "stream_reduce": "mean",
        "stream_index": None,
        "n_streams": N_STREAMS,
        "skip_before": 0,
    }
    if final_stream_reduce is not None:
        options["final_stream_reduce"] = final_stream_reduce
        options["final_layer"] = FINAL
    return options


def read(worker: object, stacks: dict[int, torch.Tensor], options: dict) -> list[torch.Tensor]:
    store = _get_demux(worker).captures.setdefault("r", {})
    for layer, block in stacks.items():
        store.setdefault(f"resid_streams.{layer}", []).append(block)
    out = worker_lens_capture_readout(worker, "r", options, None, True)
    return [decode_tensor_payload(r["top_idx"]) for r in out["results"]]


@pytest.mark.parametrize("final", [None, "head"])
def test_the_final_layer_override_reaches_every_type_and_only_the_final_layer(final):
    head = make_head()
    worker = make_worker(head)
    jac = {layer: torch.randn(D_MODEL, D_MODEL, generator=torch.Generator().manual_seed(7 + layer)) for layer in (0, 1)}
    worker_set_lens_jacobians(worker, {str(layer): encode_tensor_payload(m) for layer, m in jac.items()})
    g = torch.Generator().manual_seed(11)
    stacks = {layer: torch.randn(3, N_STREAMS, D_MODEL, generator=g) for layer in LAYERS}
    got = read(worker, stacks, spec(final))

    w_u = worker.model_runner.model.w_u
    for t, use_jacobian in enumerate((True, False)):
        idx = got[t].view(3, len(LAYERS), VOCAB)
        for i, layer in enumerate(LAYERS):
            stack = stacks[layer]
            rows = apply_stream_head(stack, head) if (final == "head" and layer == FINAL) else stack.mean(dim=-2)
            if use_jacobian and layer in jac:
                rows = rows @ jac[layer].T
            expected = (rows.float() @ w_u.T).topk(VOCAB, dim=-1).indices
            assert torch.equal(idx[:, i], expected), f"type {t} layer {layer}"


def test_the_worker_refuses_head_on_a_model_without_one():
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=torch.nn.Linear(D_MODEL, D_MODEL)))
    with pytest.raises(ValueError, match="stream-collapse head"):
        read(worker, {layer: torch.randn(1, N_STREAMS, D_MODEL) for layer in LAYERS}, spec("head"))


def test_the_client_side_reducer_overrides_the_last_layer_only():
    head = make_head()
    model = cast(Any, SimpleNamespace(n_layers=3, residual_basis=ResidualBasis(n_streams=N_STREAMS, lens_valid=False)))
    reduce = _reduce(model, "mean", None, final_stream_reduce="head", head=head)
    x = torch.randn(2, N_STREAMS, D_MODEL)
    assert torch.allclose(reduce(0, x), x.mean(dim=-2))
    assert torch.allclose(reduce(1, x), x.mean(dim=-2))
    assert torch.allclose(reduce(2, x), reference(x, head), atol=1e-6)
    with pytest.raises(ValueError, match="stream-collapse head"):
        _reduce(model, "mean", None, final_stream_reduce="head")
