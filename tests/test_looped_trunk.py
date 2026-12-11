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


def _logits_with_manual_hook(hf, module, call_to_steer, delta, tokens):
    calls = [0]

    def _hook(_m, _a, out):
        call, calls[0] = calls[0], calls[0] + 1
        if call != call_to_steer:
            return None
        if isinstance(out, tuple):
            return (out[0] + delta, *out[1:])
        return out + delta

    handle = module.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            return hf(tokens, use_cache=False).logits
    finally:
        handle.remove()


@pytest.mark.parametrize("pass_", [0, 1, 2])
def test_eager_steers_exactly_the_pass_its_visit_names(pass_):
    from interp_engine.steer import SteerSpec, steer

    hf, model = _tiny_inkling()
    tokens = torch.tensor([[3, 4, 5, 6, 7]])
    torch.manual_seed(1)
    vec = torch.randn(64)
    with torch.no_grad():
        plain = hf(tokens, use_cache=False).logits
    for point, module in (("resid_post", hf.model.layers[2]), ("attn_out", hf.model.layers[2].self_attn)):
        want = _logits_with_manual_hook(hf, module, pass_, vec * 4.0, tokens)
        with (
            torch.no_grad(),
            steer(model, [SteerSpec(vector=vec, layer=model.visit(2, pass_), point=point, coeff=4.0)]),
        ):
            got = hf(tokens, use_cache=False).logits
        assert not torch.allclose(got, plain), f"{point} at pass {pass_} steered nothing"
        torch.testing.assert_close(got, want)


def test_eager_steers_outside_the_core_as_before():
    from interp_engine.steer import SteerSpec, steer

    hf, model = _tiny_inkling()
    tokens = torch.tensor([[3, 4, 5, 6, 7]])
    vec = torch.ones(64)
    want = _logits_with_manual_hook(hf, hf.model.layers[5], 0, vec, tokens)
    with torch.no_grad(), steer(model, [SteerSpec(vector=vec, layer=model.visit(5))]):
        got = hf(tokens, use_cache=False).logits
    torch.testing.assert_close(got, want)


def test_eager_reads_the_split_attention_inputs_and_loop_messages_per_visit():
    from interp_engine import capture

    hf, model = _tiny_inkling()
    tokens = torch.tensor([[3, 4, 5, 6, 7]])
    names = [p.name for p in model.points()]
    assert {"q_in", "k_in", "v_in", "q_message", "mlp_message"} <= set(names)

    calls: dict[int, list[dict]] = {i: [] for i in range(6)}
    messages: dict[int, list[torch.Tensor]] = {i: [] for i in range(6)}

    def attn_pre(i):
        def _pre(_m, args, kwargs):
            q = kwargs.get("hidden_states", args[0] if args else None)
            calls[i].append(
                {
                    "q": q.clone(),
                    "k": kwargs.get("key_hidden_states", q).clone(),
                    "v": kwargs.get("value_hidden_states", q).clone(),
                }
            )

        return _pre

    def gate_pre(i):
        def _pre(_m, args, kwargs):
            messages[i].append(kwargs.get("message", args[1] if len(args) > 1 else None).clone())

        return _pre

    handles = []
    for i, layer in enumerate(hf.model.layers):
        handles.append(layer.self_attn.register_forward_pre_hook(attn_pre(i), with_kwargs=True))
        if hasattr(layer, "q_message_gate"):
            handles.append(layer.q_message_gate.register_forward_pre_hook(gate_pre(i), with_kwargs=True))
    with torch.no_grad():
        hf(tokens, use_cache=False)
    for handle in handles:
        handle.remove()
    assert len(calls[2]) == 3 and len(messages[2]) == 2, "core layer 2: 3 passes, messages on the last 2"

    points = [f"{role}_in.{v}" for role in "qkv" for v in range(10)]
    points += [f"q_message.{model.visit(i, p)}" for i in (2, 3) for p in (1, 2)]
    cache = capture(model, tokens, points)
    for v in range(10):
        i, p = model.loop.locate(v)
        for role in "qkv":
            torch.testing.assert_close(cache[f"{role}_in.{v}"], calls[i][p if model.loop.in_core(i) else 0][role])
    for i in (2, 3):
        for p in (1, 2):
            torch.testing.assert_close(cache[f"q_message.{model.visit(i, p)}"], messages[i][p - 1])
    assert not torch.equal(cache["q_in.2"], cache["q_in.4"]), "two passes of layer 2 read different inputs"


def test_eager_refuses_a_loop_message_where_no_pass_sent_one():
    _, model = _tiny_inkling()
    assert "loop passes after the first" in (model.refuses("q_message", model.visit(2, 0)) or "")
    assert "loop passes after the first" in (model.refuses("mlp_message", model.visit(5)) or "")
    assert model.refuses("mlp_message", model.visit(3, 2)) is None


def test_eager_refuses_to_steer_a_capture_only_loop_point():
    from interp_engine.steer import SteerSpec, steer

    _, model = _tiny_inkling()
    with (
        pytest.raises(ValueError, match="capture-only"),
        steer(model, [SteerSpec(vector=torch.zeros(64), layer=4, point="q_in")]),
    ):
        pass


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


class _Mlp(nn.Module):
    def forward(self, x, pass_idx=0):  # noqa: ANN001
        return x + 100 * (pass_idx + 1)


class _Attn(nn.Module):
    def __init__(self, layer: int) -> None:
        super().__init__()
        self.layer = layer

    def forward(self, positions, x, pass_idx=0):  # noqa: ANN001
        return x * (pass_idx + 2) + self.layer


class _Layer(nn.Module):
    def __init__(self, layer: int) -> None:
        super().__init__()
        self.attn = _Attn(layer)
        self.mlp = _Mlp()

    # As on vLLM's Inkling layers: `attention` is a method taking every input, and `attn` the module
    # it calls with the query's. The method is not a module, so the inputs cannot be hooked off it.
    def attention(self, positions, inputs, tau, pass_idx=0):  # noqa: ANN001
        return self.attn(positions, inputs[0], pass_idx=pass_idx)


def attn_res(inputs: torch.Tensor, pass_idx: int) -> torch.Tensor:
    """The message mix in miniature: four messages (query, key, value, MLP), stacked on a leading axis."""
    return torch.stack([inputs * 0 + 10 * j + pass_idx for j in range(4)])


class _LoopModel(nn.Module):
    """vLLM's ``Inkling2LoopModel`` in miniature: a visit loop calling ``_run_layer`` per (layer, pass)."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_Layer(i) for i in range(6))
        self.loop_core = range(2, 4)
        self.config = SimpleNamespace(num_loop_passes=3)
        self.anchor = nn.Parameter(torch.zeros(1))  # the worker reads device and dtype off a parameter

    def _run_layer(self, i, pass_idx, stack, num_blocks, inputs):  # noqa: ANN001
        layer = self.layers[i]
        if pass_idx > 0:
            attn_res(inputs, pass_idx)  # the message mix, as vLLM forms it: a local the visit never returns
        # Layer 3 takes three attention inputs (one per projection), the rest one, as Inkling's layers do.
        feeds = [inputs, inputs + 1, inputs + 2] if i == 3 else [inputs]
        attn = layer.attention(None, feeds, None, pass_idx=pass_idx)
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


def test_the_vllm_worker_steers_only_the_visit_its_spec_names():
    from interp_engine.address import Address
    from interp_engine.vllm_capture._demux import _Demux
    from interp_engine.vllm_capture.requests import _install_hook

    top = _Top()
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=top))
    demux = _Demux(None)
    demux.registered.add("r0")
    demux.cap_points["r0"] = {Address("mlp_out", 9)}
    demux.captures["r0"] = {}
    demux.current_meta = (["r0"], [3])
    bump = 1000.0
    demux.steer_mods["r0"] = {Address("attn_out", 4): (lambda seg: torch.full_like(seg, bump), (), 0, True)}
    handles = [_install_hook(worker, demux, site) for site in (Address("attn_out", 4), Address("mlp_out", 9))]

    x = torch.arange(6.0).reshape(3, 2)
    h = x.clone()
    visits = [(0, 0), (1, 0), *((i, p) for p in range(3) for i in (2, 3)), (4, 0), (5, 0)]
    for v, (i, p) in enumerate(visits):
        attn = h * (p + 2) + i + (bump if v == 4 else 0.0)
        h = attn + 100 * (p + 1)
    with torch.no_grad():
        out = top.model(x)
    for handle in handles:
        handle.remove()
    torch.testing.assert_close(out, h)  # only visit 4 moved; visits 2 and 6 run the same module unsteered


def test_the_vllm_worker_refuses_a_residual_steer_it_cannot_land():
    from interp_engine.vllm_capture.requests import worker_register_steering

    top = _Top()
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=top, prepare_inputs=lambda *a, **k: None))
    # Visit 3 continues from visit 2; visit 4 restarts the loop from the prelude, so its resid_pre is its own.
    cases = ((4, "resid_mid", "no single residual"), (3, "resid_pre", "previous visit's resid_post"))
    for layer, point, match in cases:
        spec = {"layer": layer, "point": point, "op": "additive", "vector": [1.0, 1.0], "coeff": 1.0}
        with pytest.raises(ValueError, match=match):
            worker_register_steering(worker, "r0", [spec], [], 3, True)


def test_the_vllm_worker_taps_the_split_attention_inputs_and_loop_messages():
    from interp_engine.vllm_capture.capture import worker_install_capture

    top = _Top()
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=top))
    # visit 5 = layer 3, pass 1 (three inputs); visit 4 = layer 2, pass 1 (one input); visit 7 = layer 3, pass 2
    points = ["q_in.5", "k_in.5", "v_in.5", "k_in.4", "q_message.5", "mlp_message.7", "v_message.4"]
    worker_install_capture(worker, points)
    x = torch.arange(6.0).reshape(3, 2)
    h, truth = x.clone(), {}
    visits = [(0, 0), (1, 0), *((i, p) for p in range(3) for i in (2, 3)), (4, 0), (5, 0)]
    for v, (i, p) in enumerate(visits):
        feeds = [h, h + 1, h + 2] if i == 3 else [h, h, h]
        for role, feed in zip("qkv", feeds, strict=True):
            truth[f"{role}_in.{v}"] = feed.clone()
        for j, role in enumerate(("q", "k", "v", "mlp")):
            truth[f"{role}_message.{v}"] = h * 0 + 10 * j + p
        h = h * (p + 2) + i + 100 * (p + 1)
    with torch.no_grad():
        top.model(x)
    store, handles = worker._np_capture  # pyright: ignore[reportAttributeAccessIssue]
    for handle in handles:
        handle.remove()
    assert sorted(store) == sorted(points)
    for key in points:
        torch.testing.assert_close(store[key], truth[key], msg=key)


def test_the_vllm_worker_refuses_a_message_on_the_first_pass():
    from interp_engine.vllm_capture._tree import resolve_capture_module
    from interp_engine.vllm_capture.loop import layer_at

    top = _Top()
    with pytest.raises(ValueError, match="loop passes after the first"):
        resolve_capture_module(top, layer_at(top, 3), "q_message")
    resolve_capture_module(top, layer_at(top, 5), "q_message")


# --- residual steering on vLLM's looped runner -----------------------------------


class _SConv(nn.Module):
    """vLLM's last fused kernel of a visit in miniature: ``out`` becomes ``residual + addend + conv(x)``,
    and the return value is the next visit's inputs, mixed from the stack and the new ``out``."""

    def conv_mix(self, x, positions, out, stack, last, queries, norm, addend=None, residual=None, owner=None):  # noqa: ANN001
        conv = 2 * x + torch.cat([torch.zeros_like(x[:1]), x[:-1]])  # a short convolution over positions
        new = (0 if residual is None else residual) + addend + conv
        out.copy_(new)
        return out * 3 + stack.sum(0)


class _RLayer(nn.Module):
    def __init__(self, layer: int) -> None:
        super().__init__()
        self.mlp = _Mlp()
        self.mlp_sconv = _SConv()
        self.layer = layer

    def attention(self, positions, inputs, tau, pass_idx=0):  # noqa: ANN001
        return inputs[0] * 0.5 + self.layer


class _RLoopModel(_LoopModel):
    """As `_LoopModel`, but shaped like the real runner's residual: visit 0 forms its own inputs from the
    block state, and every visit ends in one fused kernel that writes the state and forms the next inputs."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_RLayer(i) for i in range(6))
        self.inject: dict[str, float] = {}

    def _run_layer(self, i, pass_idx, stack, num_blocks, inputs):  # noqa: ANN001
        layer = self.layers[i]
        partial = stack[num_blocks]
        if inputs is None:
            inputs = partial * 1.0
        attn_out = layer.attention(None, [inputs], None, pass_idx=pass_idx)
        mlp = layer.mlp(attn_out + partial, pass_idx=pass_idx)
        nxt = layer.mlp_sconv.conv_mix(
            mlp,
            None,
            stack[num_blocks],
            stack[:num_blocks],
            None,
            None,
            None,
            addend=attn_out,
            residual=partial.clone(),
        )
        return num_blocks, nxt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stack = x.new_zeros(4, *x.shape)
        stack[0].copy_(x)
        stack[1].copy_(x)
        inputs = None
        visits = [(0, 0), (1, 0), *((i, p) for p in range(3) for i in (2, 3)), (4, 0), (5, 0)]
        for i, p in visits:
            _, inputs = self._run_layer(i, p, stack, 1, inputs)
        return inputs


def _resid_reference(x: torch.Tensor, visit: int | None, bump: float, *, pre0: bool = False) -> torch.Tensor:
    """The miniature run by hand, with ``bump`` added to the block state after ``visit`` (or before visit 0)."""
    stack = x.new_zeros(4, *x.shape)
    stack[0].copy_(x)
    stack[1].copy_(x)
    if pre0:
        stack[1] += bump
    inputs = None
    visits = [(0, 0), (1, 0), *((i, p) for p in range(3) for i in (2, 3)), (4, 0), (5, 0)]
    for v, (i, p) in enumerate(visits):
        partial = stack[1].clone()
        if inputs is None:
            inputs = partial * 1.0
        attn_out = inputs * 0.5 + i
        mlp = attn_out + partial + 100 * (p + 1)
        conv = 2 * mlp + torch.cat([torch.zeros_like(mlp[:1]), mlp[:-1]])
        stack[1] = partial + attn_out + conv + (bump if v == visit else 0.0)
        inputs = stack[1] * 3 + stack[:1].sum(0)
    return inputs


class _RTop(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _RLoopModel()


@pytest.mark.parametrize("visit", [0, 3, 5, 9])
def test_the_vllm_worker_steers_resid_post_inside_the_fused_kernel(visit):
    """The write lands in the block state *and* in the next inputs the same kernel forms from it."""
    from interp_engine.address import Address
    from interp_engine.vllm_capture._demux import _Demux
    from interp_engine.vllm_capture.requests import _install_hook

    top = _RTop()
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=top))
    demux = _Demux(None)
    demux.registered.add("r0")
    demux.cap_points["r0"] = set()
    demux.captures["r0"] = {}
    demux.current_meta = (["r0"], [3])
    bump = 7.0
    demux.steer_mods["r0"] = {Address("resid_post", visit): (lambda seg: torch.full_like(seg, bump), (), 0, True)}
    handle = _install_hook(worker, demux, Address("resid_post", visit))
    x = torch.arange(6.0).reshape(3, 2)
    with torch.no_grad():
        out = top.model(x)
    handle.remove()
    torch.testing.assert_close(out, _resid_reference(x, visit, bump))
    with torch.no_grad():
        torch.testing.assert_close(top.model(x), _resid_reference(x, None, 0.0))  # gone once removed


def test_the_vllm_worker_steers_resid_pre_at_visit_0():
    from interp_engine.address import Address
    from interp_engine.vllm_capture._demux import _Demux
    from interp_engine.vllm_capture.requests import _install_hook

    top = _RTop()
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=top))
    demux = _Demux(None)
    demux.registered.add("r0")
    demux.cap_points["r0"] = set()
    demux.captures["r0"] = {}
    demux.current_meta = (["r0"], [3])
    demux.steer_mods["r0"] = {Address("resid_pre", 0): (lambda seg: torch.full_like(seg, 5.0), (), 0, True)}
    handle = _install_hook(worker, demux, Address("resid_pre", 0))
    x = torch.arange(6.0).reshape(3, 2)
    with torch.no_grad():
        out = top.model(x)
    handle.remove()
    torch.testing.assert_close(out, _resid_reference(x, None, 5.0, pre0=True))


def test_a_static_write_at_a_restart_lands_once():
    """A static wrap adds in place, where a hook returns the sum: both must move the input by one delta."""
    from interp_engine.address import Address
    from interp_engine.vllm_capture._demux import _Demux
    from interp_engine.vllm_capture.loop import layer_at
    from interp_engine.vllm_capture.requests import _install_hook

    x = torch.arange(6.0).reshape(3, 2)
    top = _RTop()
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=top))
    demux = _Demux(None)
    demux.registered.add("r0")
    demux.cap_points["r0"] = set()
    demux.captures["r0"] = {}
    demux.current_meta = (["r0"], [3])
    demux.steer_mods["r0"] = {Address("resid_pre", 0): (lambda seg: torch.full_like(seg, 2.0), (), 0, True)}
    handle = _install_hook(worker, demux, Address("resid_pre", 0))
    with torch.no_grad():
        hooked = top.model(x)
    handle.remove()

    top = _RTop()
    tap = layer_at(top, 0).resid_in
    tap.forward = lambda t: t.add_(2.0)
    tap._ie_static_writes = True
    with torch.no_grad():
        static = top.model(x)
    torch.testing.assert_close(static, hooked)


def test_the_vllm_frontend_sends_a_later_resid_pre_to_the_visit_before():
    from interp_engine.loop import LoopPlan
    from interp_engine.vllm_backend import _looped_steer_specs

    plan = LoopPlan(n_blocks=24, core_start=6, core_end=18, passes=3)
    specs = [
        {"layer": 22, "point": "resid_pre"},
        {"layer": 0, "point": "resid_pre"},
        {"layer": 18, "point": "resid_pre"},  # pass 1 restarts from the prelude: its own input
        {"layer": 9, "point": "mlp_out"},
    ]
    assert _looped_steer_specs(specs, plan) == [
        {"layer": 21, "point": "resid_post"},
        {"layer": 0, "point": "resid_pre"},
        {"layer": 18, "point": "resid_pre"},
        {"layer": 9, "point": "mlp_out"},
    ]
    with pytest.raises(ValueError, match="cannot steer resid_mid"):
        _looped_steer_specs([{"layer": 22, "point": "resid_mid"}], plan)
    assert _looped_steer_specs(specs, None) is specs


def test_eager_routes_at_a_visit_past_the_physical_layer_count():
    """``moe_layers`` counts physical layers; a later visit runs one of them, so it routes there too."""
    hf, model = _tiny_inkling()
    arch = model.arch
    last = arch.loop.n_visits - 1
    assert last >= len(arch.quirks.moe_layers)
    assert arch.is_moe_layer(last) == arch.is_moe_layer(arch.slot_for(last).block)


def test_eager_attention_scores_are_per_visit():
    """Each visit of a core layer gets its own pass's scores, not the last pass's."""
    from interp_engine.capture import capture_attention_eager

    hf, model = _tiny_inkling()
    plan = model.arch.loop
    first = plan.visit(plan.core_start, 0)
    second = plan.visit(plan.core_start, 1)
    ids = torch.tensor([[1, 5, 9, 2, 7, 3]])
    both = capture_attention_eager(model, ids, [first, second])
    alone = capture_attention_eager(model, ids, [first])
    torch.testing.assert_close(alone[first]["scores"], both[first]["scores"])
    assert not torch.allclose(both[first]["scores"], both[second]["scores"])
    for visit in (first, second):
        probs, scores = both[visit]["probs"], both[visit]["scores"]
        # The sink takes a share of each row, so the probabilities are the scores' softmax times one
        # factor per row: the ratio is constant along every row's visible keys.
        ratio = probs.float() / torch.softmax(scores.float(), dim=-1)
        visible = torch.ones_like(ratio, dtype=torch.bool).tril()
        row = ratio.masked_fill(~visible, float("nan"))
        spread = (row.nan_to_num(0).amax(-1) - row.nan_to_num(2).amin(-1)).max()
        assert spread < 1e-2, spread
