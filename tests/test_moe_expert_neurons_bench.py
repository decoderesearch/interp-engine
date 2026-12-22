"""The benchmark's HF reference on a tiny random Inkling 2 loop: visits map to (physical layer, pass)."""

from __future__ import annotations

import pytest
import torch

M = pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
C = pytest.importorskip("transformers.models.inkling2_loop.configuration_inkling2_loop")

from benchmarks import moe_expert_neurons as bench  # noqa: E402


def _tiny():
    cfg = C.Inkling2LoopTextConfig(
        vocab_size=128,
        unpadded_vocab_size=128,
        hidden_size=64,
        num_hidden_layers=6,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=32,
        sliding_window_size=16,
        rel_extent=16,
        moe_intermediate_size=16,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=3,
        loop_gate_rank=8,
        eos_token_id=1,
    )
    torch.manual_seed(0)
    model = M.Inkling2LoopForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1 and p.abs().sum() == 0:
                p.normal_(0, 0.02)
    return cfg, model


def test_visit_to_physical():
    cfg, _ = _tiny()
    got = [bench._visit_to_physical(cfg, v) for v in range(10)]
    # 2 prelude, 2 loop layers x 3 passes, 2 coda = 10 visits
    assert got == [(0, 0), (1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (2, 2), (3, 2), (4, 0), (5, 0)]


def test_hf_reference_matches_its_own_visits():
    cfg, model = _tiny()
    ids = list(range(3, 20))
    calls: dict[int, list] = {}

    def rec(phys):
        def _pre(_m, args, kwargs):  # noqa: ANN001
            x, idx, w = args
            calls.setdefault(phys, []).append({"x": x.clone(), "indices": idx.clone(), "weights": w.clone()})

        return _pre

    hs = [model.model.layers[p].mlp.experts.register_forward_pre_hook(rec(p), with_kwargs=True) for p in range(6)]
    with torch.no_grad():
        model(torch.tensor([ids]))
    for h in hs:
        h.remove()
    assert [len(calls[p]) for p in range(6)] == [1, 1, 3, 3, 1, 1]

    dump = {}
    for v in range(10):
        phys, k = bench._visit_to_physical(cfg, v)
        c = calls[phys][k]
        ex = model.model.layers[phys].mlp.experts

        def fn(e, rows, ex=ex):  # noqa: ANN001
            return ex._apply_gate(torch.nn.functional.linear(rows, ex.gate_up_proj[e]).float())

        acts = bench.me._per_expert(c["x"], c["indices"].long(), 16, fn, torch.float32)
        dump[v] = [{**c, "acts": acts, "out": None}]
    # the loop passes really see different inputs, so a wrong pass would show
    assert not torch.allclose(dump[2][0]["x"], dump[4][0]["x"])

    report = bench._hf_reference("tiny", ids, list(range(10)), dump, device="cpu", hf=model)
    for v, r in report.items():
        for key in ("end_to_end", "same_input", "same_input_routing"):
            assert r[key]["routing_set_agreement"] == 1.0, (v, key)
            assert r[key]["acts"]["rel_fro"] < 1e-6, (v, key, r[key])
