"""A looped trunk decodes a mix of every block through the final norm, not its last visit partial.

vLLM Inkling 2 never calls the final norm as a module (the last visit fused mix reads its weight), so a
hook on it never fired, and the lens read its last layer off ``resid_post`` at the last visit -- the
running block partial. On a pod that disagreed with the sampled token at 4 of 96 positions. These pin
the pieces of the fix on CPU: ``final_norm`` is the vector the last visit hands back, the read-out
takes the last layer from it as it is, static can declare it, and the client asks for it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from interp_engine.address import Address
from interp_engine.vllm_capture.static import resolve_static_points
from tests.test_looped_trunk import _LoopModel
from tests.test_worker_lens_capture_readout import (
    D_MODEL,
    LAYERS,
    VOCAB,
    jacobians,
    make_worker,
    read_out,
    spec,
    stage_rows,
)
from tests.test_worker_lens_capture_readout import _payload as payload


class _DecodingLoop(_LoopModel):
    """Hands back what the next visit (or lm_head, after the last) reads, stacked as vLLM does."""

    def _run_layer(self, i, pass_idx, stack, num_blocks, inputs):  # noqa: ANN001
        done, out = super()._run_layer(i, pass_idx, stack, num_blocks, inputs)
        return done, torch.stack([out * 0.5 + 7.0])  # not the partial: a mix, normed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stack = x.new_zeros(16, *x.shape)
        stack[0].copy_(x)
        blocks, h = 0, x
        visits = [(0, 0), (1, 0), *((i, p) for p in range(3) for i in (2, 3)), (4, 0), (5, 0)]
        for i, p in visits:
            blocks, outs = self._run_layer(i, p, stack, blocks, h)
            h = outs[0]
        return h


class _Top(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _DecodingLoop()


def test_final_norm_is_what_the_last_visit_hands_lm_head():
    from interp_engine.vllm_capture.capture import worker_install_capture

    top = _Top()
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=top))
    worker_install_capture(worker, ["final_norm", "resid_post.9"])
    x = torch.arange(6.0).reshape(3, 2)
    with torch.no_grad():
        decoded = top.model(x)
    store, handles = worker._np_capture  # pyright: ignore[reportAttributeAccessIssue]
    for handle in handles:
        handle.remove()
    torch.testing.assert_close(store["final_norm"], decoded)
    assert not torch.allclose(store["resid_post.9"], decoded)


class _Doubling(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 2 * x


def test_the_last_layer_is_read_from_final_norm_as_it_is():
    worker = make_worker()
    worker.model_runner.model.norm = _Doubling()
    from interp_engine.vllm_capture import worker_set_lens_jacobians

    worker_set_lens_jacobians(worker, {str(k): payload(v) for k, v in jacobians().items()})
    torch.manual_seed(3)
    block = torch.randn(1, D_MODEL)
    decoded = torch.randn(1, D_MODEL)
    stage_rows(worker, "r", {layer: block.clone() for layer in LAYERS})
    from interp_engine.vllm_capture import _get_demux

    _get_demux(worker).captures["r"]["final_norm"] = [decoded.clone()]
    options = {**spec(top_n=VOCAB), "final_output": True, "final_layer": LAYERS[-1]}
    _, top_idx, _ = read_out(worker, "r", options)

    w_u = worker.model_runner.model.w_u
    jac = jacobians()
    for row, layer in enumerate(LAYERS):
        # The last layer: no transport and no second norm.
        expected_row = decoded if layer == LAYERS[-1] else 2 * (block @ jac[layer].T)
        expected = (expected_row.float() @ w_u.T).topk(VOCAB, dim=-1).indices[0]
        assert torch.equal(top_idx[row], expected), f"layer {layer}"


def test_final_output_without_the_decoded_rows_is_refused():
    worker = make_worker()
    stage_rows(worker, "r", {layer: torch.randn(1, D_MODEL) for layer in LAYERS})
    options = {**spec(jacobian=False), "final_output": True, "final_layer": LAYERS[-1]}
    with pytest.raises(RuntimeError, match="decoded rows"):
        read_out(worker, "r", options)


def test_static_auto_declares_final_norm_on_a_looped_trunk_as_a_read_only():
    reads, writes, graph = resolve_static_points("auto", n_layers=48, n_streams=1, looped=True)
    assert graph and Address("final_norm") in reads and Address("final_norm") not in writes
    assert len(writes) == 48
    plain, _, _ = resolve_static_points("auto", n_layers=24, n_streams=1)
    assert Address("final_norm") not in plain


def test_static_final_norm_is_refused_off_a_looped_trunk_and_as_a_write():
    with pytest.raises(ValueError, match="hangs off the trunk"):
        resolve_static_points([Address("final_norm")], n_layers=24, n_streams=1)
    with pytest.raises(ValueError, match="read-only"):
        resolve_static_points(
            [Address("final_norm")], n_layers=48, n_streams=1, static_writes=[Address("final_norm")], looped=True
        )


@pytest.mark.parametrize(
    ("loop", "point", "layers", "static", "declared", "want"),
    [
        (object(), "resid_post", [24, 47], False, (), True),
        (None, "resid_post", [24, 47], False, (), False),  # an ordinary trunk decodes its last layer
        (object(), "resid_post", [24, 36], False, (), False),  # no last layer asked for
        (object(), "resid_streams", [47], False, (), False),
        (object(), "resid_post", [47], True, (), False),  # static, not declared: as before
        (object(), "resid_post", [47], True, (Address("final_norm"),), True),
    ],
)
def test_the_client_asks_for_final_norm_only_where_it_is_the_last_layer(loop, point, layers, static, declared, want):
    from interp_engine.vllm_backend import VLLMModel

    model = SimpleNamespace(loop=loop, n_layers=48, _static_reads=frozenset(declared))
    got = VLLMModel._lens_reads_final_output(model, [{"layers": layers}], point, None, static)  # pyright: ignore[reportArgumentType]
    assert got is want
