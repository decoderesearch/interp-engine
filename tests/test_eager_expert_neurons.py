"""expert_act on the eager backend: steering through the experts' output, and looped trunks per visit."""

from __future__ import annotations

import warnings

import pytest
import torch

transformers = pytest.importorskip("transformers")

TOKENS = torch.tensor([[3, 9, 4, 17, 5, 22, 6, 7]])


def _eager(hf, arch: str):  # noqa: ANN001
    from synthetic_families import NoTokenizer

    from interp_engine import EagerModel

    return EagerModel(arch, hf_model=hf.float().eval(), tokenizer=NoTokenizer(), device=None, dtype="float32")


def _olmoe():
    cfg = transformers.OlmoeConfig(
        vocab_size=64, hidden_size=32, intermediate_size=16, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=4, num_experts=6, num_experts_per_tok=2, max_position_embeddings=64,
    )  # fmt: skip
    torch.manual_seed(0)
    hf = transformers.OlmoeForCausalLM(cfg)
    for name, p in hf.named_parameters():
        if "norm" not in name:
            torch.nn.init.normal_(p, std=0.2)
    return hf, _eager(hf, "OlmoeForCausalLM")


def _gpt_oss():
    from synthetic_families import shrunk_gpt_oss

    model = shrunk_gpt_oss()
    for p in model.hf_model.parameters():
        torch.nn.init.normal_(p, std=0.2)
    return model.hf_model, model


def _inkling():
    if not hasattr(transformers, "Inkling2LoopForCausalLM"):
        pytest.skip("this transformers has no Inkling2Loop")
    cfg = transformers.Inkling2LoopTextConfig(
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
        hf = transformers.Inkling2LoopForCausalLM(cfg)
    for name, p in hf.named_parameters():
        if "norm" not in name and p.dim() > 1:
            torch.nn.init.normal_(p, std=0.1)
    return hf, _eager(hf, "Inkling2LoopForCausalLM")


def _experts(model, layer: int):  # noqa: ANN001
    from interp_engine.expert_neurons import _eager_experts

    return _eager_experts(model, layer)


def _scaled_down_column(experts, expert: int, unit: int, factor: float, *, only_call: int | None = None):  # noqa: ANN001
    """The reference: scale unit ``unit``'s column of ``W_down[expert]`` (on one call of the experts only,
    when ``only_call`` is given), which is what scaling that neuron's activation does to the output."""
    transposed = bool(getattr(experts, "is_transposed", False))
    calls = [0]
    original = experts.down_proj.detach().clone()

    def _pre(_m, _a):  # noqa: ANN001
        call, calls[0] = calls[0], calls[0] + 1
        if only_call is None or call == only_call:
            with torch.no_grad():
                if transposed:
                    experts.down_proj[expert, unit, :] *= factor
                else:
                    experts.down_proj[expert, :, unit] *= factor

    def _post(_m, _a, _o):  # noqa: ANN001
        with torch.no_grad():
            experts.down_proj.copy_(original)

    return [experts.register_forward_pre_hook(_pre), experts.register_forward_hook(_post)]


@pytest.mark.parametrize("family", ["olmoe", "gpt_oss"])
@pytest.mark.parametrize("factor", [3.0, 0.0])
def test_steering_a_neuron_on_eager_equals_editing_its_down_column(family: str, factor: float):
    """Gate-then-up experts (OLMoE) and transposed experts with biases and dense routing scores
    (gpt-oss): scaling neuron ``(e, u)`` by ``c`` is scaling column ``u`` of ``W_down[e]`` by ``c``."""
    from interp_engine import capture, steer
    from interp_engine.expert_neurons import expert_neuron_steering

    hf, model = _olmoe() if family == "olmoe" else _gpt_oss()
    layer, out = 1, f"resid_post.{model.n_layers - 1}"
    acts = capture(model, TOKENS, [f"expert_act.{layer}", f"expert_indices.{layer}"])
    indices = acts["expert_indices", layer].reshape(-1, 2).long()
    experts = _experts(model, layer)
    n_experts = experts.gate_up_proj.shape[0]
    d_expert = acts["expert_act", layer].shape[-1]
    expert = int(torch.bincount(indices.flatten(), minlength=n_experts).argmax())
    unit = int(acts["expert_act", layer].reshape(-1, 2, d_expert)[indices == expert].abs().sum(0).argmax())

    base = capture(model, TOKENS, [out])[out]
    spec = expert_neuron_steering(layer, expert, unit, (n_experts, d_expert), scale=factor)
    with steer(model, spec):
        steered = capture(model, TOKENS, [out])[out]
    handles = _scaled_down_column(experts, expert, unit, factor)
    try:
        edited = capture(model, TOKENS, [out])[out]
    finally:
        for h in handles:
            h.remove()
    effect = (edited - base).norm()
    assert effect > 1e-3 * base.norm(), "the edit barely moved the output; the test proves nothing"
    assert ((steered - edited).norm() / effect).item() < 1e-4
    torch.testing.assert_close(capture(model, TOKENS, [out])[out], base)  # the steer left nothing behind


def test_looped_eager_reads_each_visits_experts_off_the_call_it_names():
    """On a looped trunk the experts of a core layer run once per pass; ``expert_act.{visit}`` is the
    call that visit names, as the manual per-call rebuild gives it."""
    from interp_engine import capture
    from interp_engine.expert_neurons import hf_experts_acts

    hf, model = _inkling()
    physical = 2  # a core layer: visits 2, 4, 6 on passes 0, 1, 2
    visits = [model.visit(physical, p) for p in range(3)]
    experts = _experts(model, visits[0])
    seen: list[torch.Tensor] = []

    def _pre(_m, args, kwargs):  # noqa: ANN001
        x = args[0] if args else kwargs["hidden_states"]
        idx = args[1] if len(args) > 1 else kwargs["top_k_index"]
        x = x.reshape(-1, x.shape[-1])
        seen.append(hf_experts_acts(experts, x, idx.reshape(x.shape[0], -1)))

    handle = experts.register_forward_pre_hook(_pre, with_kwargs=True)
    with torch.no_grad():
        hf(TOKENS, use_cache=False)
    handle.remove()
    assert len(seen) == 3
    cache = capture(model, TOKENS, [f"expert_act.{v}" for v in visits] + ["expert_act.0"])
    for p, v in enumerate(visits):
        torch.testing.assert_close(cache["expert_act", v].reshape(seen[p].shape), seen[p])
    assert not torch.equal(seen[0], seen[1]), "two passes of one layer must differ"


def test_looped_eager_steers_only_the_pass_its_visit_names():
    from interp_engine import capture, steer
    from interp_engine.expert_neurons import expert_neuron_steering

    hf, model = _inkling()
    physical, pass_ = 2, 1
    visit = model.visit(physical, pass_)
    experts = _experts(model, visit)
    n_experts, d_expert = experts.gate_up_proj.shape[0], experts.gate_up_proj.shape[1] // 2
    indices = capture(model, TOKENS, [f"expert_indices.{visit}"])["expert_indices", visit].reshape(-1, 2).long()
    expert = int(torch.bincount(indices.flatten(), minlength=n_experts).argmax())
    out = f"resid_post.{model.n_layers - 1}"
    base = capture(model, TOKENS, [out, f"resid_post.{visit - 1}"])
    with steer(model, expert_neuron_steering(visit, expert, 3, (n_experts, d_expert), scale=0.0)):
        steered = capture(model, TOKENS, [out, f"resid_post.{visit - 1}"])
    handles = _scaled_down_column(experts, expert, 3, 0.0, only_call=pass_)
    try:
        edited = capture(model, TOKENS, [out])[out]
    finally:
        for h in handles:
            h.remove()
    torch.testing.assert_close(steered[f"resid_post.{visit - 1}"], base[f"resid_post.{visit - 1}"])
    effect = (edited - base[out]).norm()
    assert effect > 1e-4 * base[out].norm()
    assert ((steered[out] - edited).norm() / effect).item() < 1e-4
