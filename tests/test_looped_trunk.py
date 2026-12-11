"""Looped trunks (Inkling 2): one physical layer runs once per loop pass, and layer indices count visits.

Covers the visit numbering (:mod:`interp_engine.loop`), the eager backend on a tiny real
``Inkling2LoopForCausalLM`` (when the installed transformers has it), and the vLLM worker's visit taps on
a stand-in for vLLM's visit loop, which drives ``_run_layer(i, pass_idx, stack, num_blocks, ...)`` the
way ``Inkling2LoopModel.forward`` does.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from interp_engine.loop import LoopPlan, loop_plan, visit_index

# --------------------------------------------------------------------------------- the numbering

INKLING_2_MINI = LoopPlan(n_blocks=24, core_start=6, core_end=18, passes=3)


def test_visits_count_every_layer_execution_in_forward_order():
    plan = INKLING_2_MINI
    assert plan.n_visits == 48
    assert plan.visits[:6] == tuple((i, 0) for i in range(6))
    assert plan.visits[6:18] == tuple((i, 0) for i in range(6, 18))
    assert plan.visits[18:30] == tuple((i, 1) for i in range(6, 18))
    assert plan.visits[30:42] == tuple((i, 2) for i in range(6, 18))
    assert plan.visits[42:] == tuple((i, 0) for i in range(18, 24))


def test_visit_and_locate_are_inverse():
    plan = INKLING_2_MINI
    assert plan.visit(6, 1) == 18
    assert plan.visit(10, 1) == 22
    assert plan.visit(17, 2) == 41
    assert plan.visit(18) == 42
    assert plan.visit(3) == 3
    for v in range(plan.n_visits):
        assert plan.visit(*plan.locate(v)) == v
    assert plan.describe(18) == "visit 18 (layer 6, loop pass 1 of 0-2)"
    assert plan.describe(43) == "visit 43 (layer 19, outside the loop)"


def test_out_of_range_passes_and_visits_are_refused():
    plan = INKLING_2_MINI
    with pytest.raises(ValueError, match="runs once"):
        plan.visit(3, 1)
    with pytest.raises(ValueError, match="passes 0-2"):
        plan.visit(6, 3)
    with pytest.raises(IndexError, match="0-47"):
        plan.locate(48)


def test_an_ordinary_trunk_is_its_own_numbering():
    assert visit_index(None, 5, 0, 12) == 5
    with pytest.raises(ValueError, match="only pass 0"):
        visit_index(None, 5, 1, 12)


@pytest.mark.parametrize(
    "config",
    [
        {"num_hidden_layers": 24, "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}},
        SimpleNamespace(num_hidden_layers=24, loop_layer_index_start=6, loop_layer_index_end=18, loop_num_passes=3),
        {"text_config": {"num_hidden_layers": 24, "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}}},
    ],
    ids=["checkpoint-dict", "transformers-fields", "nested-text-config"],
)
def test_the_plan_is_read_from_every_spelling_of_the_config(config):
    assert loop_plan(config) == INKLING_2_MINI


def test_one_pass_or_no_loop_fields_is_no_loop():
    assert loop_plan({"num_hidden_layers": 24}) is None
    assert (
        loop_plan({"num_hidden_layers": 24, "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 1}}) is None
    )


# --------------------------------------------------------------------------------- eager, real model


def _tiny_inkling():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Inkling2LoopForCausalLM"):
        pytest.skip("this transformers has no Inkling2Loop")
    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    from interp_engine import EagerModel
    from tests.synthetic_families import NoTokenizer

    cfg = Inkling2LoopTextConfig(
        vocab_size=128, unpadded_vocab_size=128, hidden_size=64, num_hidden_layers=6, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
        d_rel=4, rel_extent=32, sliding_window_size=16, moe_intermediate_size=32, n_routed_experts=4,
        num_experts_per_tok=2, n_layers_per_attn_res_block=2, loop_layer_index_start=2, loop_layer_index_end=4,
        loop_num_passes=3, loop_gate_rank=8, max_position_embeddings=128, eos_token_id=1,
    )  # fmt: skip
    cfg.architectures = ["Inkling2LoopForCausalLM"]
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hf = Inkling2LoopForCausalLM(cfg).float().eval()
        return hf, EagerModel(
            "Inkling2LoopForCausalLM", hf_model=hf, tokenizer=NoTokenizer(), device=None, dtype="float32"
        )


def test_eager_reads_each_visit_off_the_call_it_names():
    from interp_engine import capture

    hf, model = _tiny_inkling()
    assert model.n_layers == 10
    assert model.visit(3, 1) == 5
    tokens = torch.tensor([[3, 4, 5, 6, 7]])

    outs: list[torch.Tensor] = []
    attn: list[torch.Tensor] = []
    handles = [layer.register_forward_hook(lambda m, a, o: outs.append(o.clone())) for layer in hf.model.layers]
    handles += [
        layer.self_attn.register_forward_hook(lambda m, a, o: attn.append(o[0].clone())) for layer in hf.model.layers
    ]
    with torch.no_grad():
        hf(tokens, use_cache=False)
    for handle in handles:
        handle.remove()
    assert len(outs) == 10, "the fixture's forward should call the 6 layers 10 times"

    points = [f"resid_post.{v}" for v in range(10)] + [f"attn_out.{v}" for v in range(10)]
    cache = capture(model, tokens, points)
    for v in range(10):
        torch.testing.assert_close(cache[f"resid_post.{v}"], outs[v])
        torch.testing.assert_close(cache[f"attn_out.{v}"], attn[v])
    assert not torch.equal(cache["resid_post.2"], cache["resid_post.4"]), "two passes of layer 2 must differ"


def test_eager_refuses_to_steer_a_single_pass():
    from interp_engine.steer import SteerSpec, steer

    _, model = _tiny_inkling()
    spec = SteerSpec(vector=torch.zeros(64), layer=model.visit(2, 1))
    with pytest.raises(ValueError, match="single pass of a looped layer"), steer(model, [spec]):
        pass
    with steer(model, [SteerSpec(vector=torch.zeros(64), layer=model.visit(5))]):
        pass  # outside the core a layer runs once, so it steers as before


def test_eager_refuses_resid_mid_where_the_mlp_reads_a_block_mix():
    """The pre-MLP norm's input is a mix of earlier block states here, not resid_pre + attn_out."""
    _, model = _tiny_inkling()
    assert "mixes earlier block states" in (model.refuses("resid_mid", 1) or "")
    assert model.refuses("resid_post", 9) is None


def test_the_vllm_frontend_refuses_a_visit_past_the_end_before_any_rpc():
    """Raised in the worker, an out-of-range layer takes the engine core down instead of refusing."""
    from interp_engine.loop import LoopPlan
    from interp_engine.vllm_backend import VLLMModel

    model = object.__new__(VLLMModel)
    model.num_hidden_layers = 24
    model._engine_kwargs = {"enforce_eager": True}
    model.loop = LoopPlan(n_blocks=24, core_start=6, core_end=18, passes=3)
    assert model.n_layers == 48
    with pytest.raises(ValueError, match="layer 48 is out of range"):
        model._require_capture_points(["resid_post.48"], "Activation capture")
    with pytest.raises(ValueError, match="mix of earlier block states"):
        model._require_capture_points(["resid_mid.3"], "Activation capture")
    model._require_capture_points(["resid_post.47"], "Activation capture")


# --------------------------------------------------------------------------------- vLLM worker


class _Attention(nn.Module):
    def __init__(self, layer: int) -> None:
        super().__init__()
        self.layer = layer

    def forward(self, positions, inputs, tau, pass_idx=0):  # noqa: ANN001
        return inputs[0] * (pass_idx + 2) + self.layer


class _Mlp(nn.Module):
    def forward(self, x, pass_idx=0):  # noqa: ANN001
        return x + 100 * (pass_idx + 1)


class _Layer(nn.Module):
    def __init__(self, layer: int) -> None:
        super().__init__()
        self.attention = _Attention(layer)
        self.mlp = _Mlp()


class _LoopModel(nn.Module):
    """vLLM's ``Inkling2LoopModel`` in miniature: a visit loop calling ``_run_layer`` per (layer, pass)."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_Layer(i) for i in range(6))
        self.loop_core = range(2, 4)
        self.config = SimpleNamespace(num_loop_passes=3)

    def _run_layer(self, i, pass_idx, stack, num_blocks, inputs):  # noqa: ANN001
        layer = self.layers[i]
        attn = layer.attention(None, [inputs], None, pass_idx=pass_idx)
        out = layer.mlp(attn, pass_idx=pass_idx)
        stack[num_blocks + 1].copy_(out)
        return num_blocks + 1, out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stack = x.new_zeros(16, *x.shape)
        stack[0].copy_(x)
        blocks = 0
        visits = [(0, 0), (1, 0), *((i, p) for p in range(3) for i in (2, 3)), (4, 0), (5, 0)]
        for i, p in visits:
            blocks, x = self._run_layer(i, p, stack, blocks, x)
        return x


class _Top(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _LoopModel()


def test_the_vllm_worker_taps_each_visit_of_its_own_loop():
    from interp_engine.vllm_capture.capture import worker_install_capture
    from interp_engine.vllm_capture.loop import LoopVisit, layer_at

    top = _Top()
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=top))
    visit = layer_at(top, 5)
    assert isinstance(visit, LoopVisit) and (visit.layer_index, visit.pass_index) == (3, 1)
    with pytest.raises(IndexError, match="10 layer visits"):
        layer_at(top, 10)

    points = ["resid_pre.4", "resid_post.4", "attn_out.4", "attn_out.6", "mlp_out.8", "resid_post.9"]
    worker_install_capture(worker, points)

    # The truth, by running the same arithmetic by hand along the visit order.
    x = torch.arange(6.0).reshape(3, 2)
    truth: dict[str, torch.Tensor] = {}
    h = x.clone()
    visits = [(0, 0), (1, 0), *((i, p) for p in range(3) for i in (2, 3)), (4, 0), (5, 0)]
    for v, (i, p) in enumerate(visits):
        truth[f"resid_pre.{v}"] = h.clone()
        attn = h * (p + 2) + i
        truth[f"attn_out.{v}"] = attn
        h = attn + 100 * (p + 1)
        truth[f"mlp_out.{v}"] = h.clone()
        truth[f"resid_post.{v}"] = h.clone()

    with torch.no_grad():
        top.model(x)
    store, handles = worker._np_capture  # pyright: ignore[reportAttributeAccessIssue]
    for handle in handles:
        handle.remove()
    assert sorted(store) == sorted(points)
    for key in points:
        torch.testing.assert_close(store[key], truth[key], msg=key)


def test_the_vllm_worker_refuses_resid_mid_on_a_visit():
    from interp_engine.vllm_capture._tree import resolve_capture_module
    from interp_engine.vllm_capture.loop import layer_at

    top = _Top()
    with pytest.raises(ValueError, match="mix of earlier block"):
        resolve_capture_module(top, layer_at(top, 4), "resid_mid")
