"""Per-expert MoE neurons through a real vLLM engine, against transformers on the same weights.

Two tiny random checkpoints written to a temp dir, so the test needs no download beyond a tokenizer:

- **Qwen3-MoE**, which vLLM runs natively through ``FusedMoE`` (router logits handed to the runner);
- **OLMoE**, which vLLM 0.35 runs through its Transformers backend, where the runner *holds* the gate
  and is handed a placeholder in the logits' place -- the case that first indexed expert 74 of 64.

Each goes through the public path (:func:`interp_engine.expert_neurons.capture_experts`, i.e. the
worker's per-request demux), and is compared with :func:`hf_expert_decomposition` on transformers'
model in float32. ``float32`` on both sides so a disagreement is about which tensor, not about bf16.

vLLM ships no fused-MoE tile config for float32, and its default tiles need more shared memory than
consumer cards have (128 KiB vs 99 KiB on an RTX 5090), so the test hands it a small one through
``VLLM_TUNED_CONFIG_FOLDER``.
"""

from __future__ import annotations

import gc
import json

import pytest
import torch
from harness import require_vllm

require_vllm()

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="the vLLM backend initializes on CUDA"),
]

PROMPT = "The quick brown fox jumps over the lazy dog, and then the dog chases the fox around the yard."
# Where FlashInfer can build its kernels, vLLM picks its fused MoE op for an unquantized model, and that
# op has no float32 version: the engine core dies at startup. Triton runs float32.
FP32_MOE = {"kernel_config": {"moe_backend": "triton"}}


def _write_tiny(kind: str, path) -> None:  # noqa: ANN001
    import transformers

    if kind == "qwen3_moe":
        tok_id = "Qwen/Qwen3-30B-A3B"
        cfg = transformers.Qwen3MoeConfig(
            vocab_size=151936,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            num_experts=8,
            num_experts_per_tok=2,
            norm_topk_prob=True,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            max_position_embeddings=512,
        )
        model = transformers.Qwen3MoeForCausalLM(cfg)
    else:
        tok_id = "allenai/OLMoE-1B-7B-0924"
        cfg = transformers.OlmoeConfig(
            vocab_size=50304,
            hidden_size=128,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_experts=8,
            num_experts_per_tok=2,
            max_position_embeddings=512,
        )
        model = transformers.OlmoeForCausalLM(cfg)
    torch.manual_seed(0)
    for name, p in model.named_parameters():
        if "norm" not in name:
            torch.nn.init.normal_(p, std=0.05)
    model.save_pretrained(path)
    transformers.AutoTokenizer.from_pretrained(tok_id).save_pretrained(path)


def _small_moe_tiles(folder, n_experts: int, d_expert: int, dtype: str | None = "float32") -> None:  # noqa: ANN001
    """A fused-MoE config whose tiles fit any CUDA card's shared memory. ``dtype`` is vLLM's file-name
    tag: ``"float32"``, or ``None`` for bfloat16/float16."""
    from vllm.model_executor.layers.fused_moe.fused_moe import get_config_file_name

    tile = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 32,
        "BLOCK_SIZE_K": 32,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 2,
    }
    folder.mkdir(exist_ok=True)
    for n in (d_expert, 2 * d_expert):
        (folder / get_config_file_name(n_experts, n, dtype)).write_text(
            json.dumps({str(m): tile for m in (1, 16, 64, 256, 1024, 4096)})
        )


@pytest.mark.parametrize("kind", ["qwen3_moe", "olmoe"])
def test_vllm_expert_neurons_match_transformers(kind: str, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    import transformers

    from interp_engine import load_model
    from interp_engine.expert_neurons import capture_expert_neurons, capture_experts, hf_expert_decomposition, neuron
    from interp_engine.sync import sync_model

    _write_tiny(kind, tmp_path)
    tokens = list(transformers.AutoTokenizer.from_pretrained(tmp_path)(PROMPT)["input_ids"])
    layers = [0, 2]

    tiles = tmp_path / "moe_tiles"
    _small_moe_tiles(tiles, n_experts=8, d_expert=64)
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tiles))

    model = sync_model(
        load_model(
            str(tmp_path),
            backend="vllm",
            dtype="float32",
            max_model_len=256,
            gpu_memory_utilization=0.25,
            extra_vllm_kwargs=FP32_MOE,
        )
    )
    try:
        got = capture_experts(model, tokens, layers)
        picks = {2: [(0, 3), (5, 63), (7, 0)]}
        chosen = capture_expert_neurons(model, tokens, picks)
        # The same points through the ordinary capture path, by canonical address.
        canon = model.capture(tokens, ["expert_act.2", "expert_indices.2"])
    finally:
        model.shutdown()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    by_name = {str(k): v for k, v in canon.items()}
    torch.testing.assert_close(
        by_name["expert_act.2"].float().cpu().reshape(got[2].acts.shape), got[2].acts.float().cpu()
    )
    assert torch.equal(by_name["expert_indices.2"].cpu().reshape(got[2].indices.shape).long(), got[2].indices.cpu())

    hf = transformers.AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32).cuda().eval()
    inputs: dict[int, torch.Tensor] = {}
    handles = [
        hf.model.layers[L].mlp.register_forward_pre_hook(lambda _m, a, L=L: inputs.__setitem__(L, a[0])) for L in layers
    ]
    with torch.no_grad():
        hf(torch.tensor([tokens], device="cuda"))
        for h in handles:
            h.remove()
        refs = {L: hf_expert_decomposition(hf.model.layers[L].mlp, inputs[L]) for L in layers}

    # The worker-side selection is the same column the full capture gives.
    for L, pairs in picks.items():
        assert chosen[L].shape == (len(tokens), len(pairs))
        for j, (e, u) in enumerate(pairs):
            torch.testing.assert_close(chosen[L][:, j].cpu(), neuron(got[L], e, u).cpu())

    for L in layers:
        mine, ref = got[L], refs[L]
        assert mine.acts.shape == (len(tokens), 2, ref.acts.shape[-1]), f"layer {L}: {tuple(mine.acts.shape)}"
        mi, mo = mine.indices.cpu().sort(-1)
        ri, ro = ref.indices.cpu().sort(-1)
        assert torch.equal(mi, ri), f"layer {L}: vLLM routed to different experts than transformers"
        align = lambda t, o: torch.gather(t, 1, o.unsqueeze(-1).expand_as(t))  # noqa: E731
        a, b = align(mine.acts.cpu().float(), mo), align(ref.acts.cpu().float(), ro)
        # Each engine feeds the block its own residual stream (vLLM's attention kernels accumulate in a
        # different order), so a few units near zero differ in the 4th digit; the bulk must agree to
        # well under 0.1%. A wrong tensor (layout, activation, slot order) is off by O(1).
        rel = ((a - b).norm() / b.norm()).item()
        assert rel < 1e-3, f"layer {L}: expert acts differ by {rel:.2e} (relative Frobenius)"
        torch.testing.assert_close(a, b, rtol=2e-2, atol=2e-3)
        # The two halves the activation is computed from, split in the same layout as transformers'.
        for name in ("gate", "up"):
            m, r = getattr(mine, name), getattr(ref, name)
            assert m is not None and r is not None, f"layer {L}: no expert_{name}"
            a, b = align(m.cpu().float(), mo), align(r.cpu().float(), ro)
            rel = ((a - b).norm() / b.norm()).item()
            assert rel < 1e-3, f"layer {L}: expert_{name} differs by {rel:.2e} (relative Frobenius)"
        # And they are what expert_act was computed from, on the worker.
        assert mine.gate is not None and mine.up is not None
        torch.testing.assert_close(
            torch.nn.functional.silu(mine.gate.float()) * mine.up.float(), mine.acts.float(), rtol=1e-4, atol=1e-5
        )
        torch.testing.assert_close(
            torch.gather(mine.weights.cpu().float(), 1, mo),
            torch.gather(ref.weights.cpu().float(), 1, ro),
            rtol=2e-3,
            atol=2e-4,
        )


def _write_tiny_deepseek_v3(path) -> None:  # noqa: ANN001
    """A tiny random DeepSeek-V3: sigmoid scoring, grouped top-k, a correction bias, and
    ``routed_scaling_factor`` 2.5, which vLLM applies after the experts' weighted sum and transformers
    folds into the routing weights. MLA keeps its real 512-wide latent and 64-wide rope, which vLLM's
    MLA kernels expect."""
    import transformers

    cfg = transformers.DeepseekV3Config(
        vocab_size=102400,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_routed_experts=16,
        n_shared_experts=1,
        num_experts_per_tok=4,
        n_group=4,
        topk_group=2,
        routed_scaling_factor=2.5,
        topk_method="noaux_tc",
        scoring_func="sigmoid",
        norm_topk_prob=True,
        kv_lora_rank=512,
        q_lora_rank=None,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        max_position_embeddings=512,
        rope_scaling=None,
        tie_word_embeddings=False,
    )
    model = transformers.DeepseekV3ForCausalLM(cfg)
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, t in [*model.named_parameters(), *model.named_buffers()]:
            if name.endswith("e_score_correction_bias"):
                t.copy_(torch.randn(t.shape, generator=gen) * 0.5)
            elif t.ndim >= 2:
                t.normal_(0, 0.05, generator=gen)
    model.save_pretrained(path)
    transformers.AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V2-Lite").save_pretrained(path)


def test_expert_weights_carry_deepseek_routed_scaling_factor(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """``expert_weights`` is what each expert's output is weighted by. On DeepSeek-V3 that includes
    ``routed_scaling_factor``: transformers folds it into the router's weights, while vLLM multiplies
    the summed output by it, so a capture of the router's weights alone reads 1 / 2.5 of the eager
    backend's. Compared slot by slot on the tokens both engines route alike."""
    import transformers

    from interp_engine import capture, load_model
    from interp_engine.sync import sync_model

    _write_tiny_deepseek_v3(tmp_path)
    tokens = list(transformers.AutoTokenizer.from_pretrained(tmp_path)(PROMPT)["input_ids"])
    layer = 1
    names = ("expert_indices", "expert_weights", "expert_act")

    eager = load_model(str(tmp_path), backend="eager", device="cuda", dtype="float32", attn_implementation="eager")
    got = capture(eager, torch.tensor([tokens], device="cuda"), [(n, layer) for n in names])
    want = {n: got.get(n, layer)[0].float().cpu() for n in names}
    del eager, got
    gc.collect()
    torch.cuda.empty_cache()

    tiles = tmp_path / "moe_tiles"
    _small_moe_tiles(tiles, n_experts=16, d_expert=128, dtype=None)
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tiles))
    model = sync_model(
        load_model(str(tmp_path), backend="vllm", dtype="bfloat16", max_model_len=256, gpu_memory_utilization=0.25)
    )
    try:
        out = {str(k): v.float().cpu() for k, v in model.capture(tokens, [f"{n}.{layer}" for n in names]).items()}
    finally:
        model.shutdown()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    k = want["expert_indices"].shape[-1]
    idx = want["expert_indices"].long().reshape(-1, k)
    vidx = out[f"expert_indices.{layer}"].long().reshape(-1, k)
    same = (idx.sort(-1).values == vidx.sort(-1).values).all(-1)
    assert float(same.float().mean()) >= 0.75, f"only {float(same.float().mean()):.0%} of tokens routed alike"
    by_eager, by_vllm = idx.argsort(-1), vidx.argsort(-1)

    def aligned(t: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
        t = t.reshape(len(same), k, -1)
        return t.gather(1, order[..., None].expand_as(t))[same]

    w_eager, w_vllm = aligned(want["expert_weights"], by_eager), aligned(out[f"expert_weights.{layer}"], by_vllm)
    ratio = float((w_vllm.sum() / w_eager.sum()).item())
    assert abs(ratio - 1) < 0.02, f"vLLM expert_weights are {ratio:.3f}x the eager backend's"
    rel = float(((w_vllm - w_eager).abs() / w_eager.abs().clamp_min(1e-6)).median())
    assert rel < 0.02, f"expert_weights median relative error {rel:.3f}"
    a, b = aligned(out[f"expert_act.{layer}"], by_vllm), aligned(want["expert_act"], by_eager)
    cos = float((a.flatten() @ b.flatten()) / (a.norm() * b.norm()))
    assert cos > 0.99, f"expert_act cosine {cos:.4f}"


def _scale_w2_column(worker, layer: int, expert: int, unit: int, factor: float) -> None:  # noqa: ANN001
    """Multiply column ``unit`` of expert ``expert``'s down projection by ``factor``: the weight edit a
    neuron steer by ``factor`` is equivalent to."""
    from interp_engine.vllm_capture._tree import _worker_model
    from interp_engine.vllm_capture.loop import layer_at
    from interp_engine.vllm_capture.moe_experts import adapter_for, find_moe_block

    adapter = adapter_for(*find_moe_block(layer_at(_worker_model(worker), layer)))
    with torch.no_grad():
        adapter.weights._w2[expert][:, unit] *= factor  # type: ignore[index]


@pytest.mark.parametrize("kind", ["qwen3_moe", "olmoe"])
def test_steering_an_expert_neuron_equals_editing_its_down_column(kind: str, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """Scaling neuron ``(e, u)`` by ``c`` through ``expert_act`` == scaling column ``u`` of ``W2[e]`` by ``c``.

    The weight edit is the unfused reference: the fused kernel runs it with no hook anywhere, so a
    mistake in the correction (routing weight, slot, output scale, which tokens it lands on) shows in
    the last layer's residual. ``c = 3`` and then ``c = 0`` (ablation), on the same engine: the first
    edit is undone by ``1/3`` before the second.
    """
    import transformers

    from interp_engine import load_model
    from interp_engine.address import Address
    from interp_engine.expert_neurons import capture_experts, expert_neuron_steering, expert_shape
    from interp_engine.sync import sync_model

    _write_tiny(kind, tmp_path)
    tokens = list(transformers.AutoTokenizer.from_pretrained(tmp_path)(PROMPT)["input_ids"])
    tiles = tmp_path / "moe_tiles"
    _small_moe_tiles(tiles, n_experts=8, d_expert=64)
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tiles))
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # the weight edit is a function shipped to the worker

    model = sync_model(
        load_model(
            str(tmp_path),
            backend="vllm",
            dtype="float32",
            max_model_len=256,
            gpu_memory_utilization=0.25,
            extra_vllm_kwargs=FP32_MOE,
        )
    )
    layer, out = 1, Address("resid_post", 2)

    def edit(m, expert: int, unit: int, factor: float) -> None:  # noqa: ANN001
        m._runner.run(m._model.engine.collective_rpc(_scale_w2_column, args=(layer, expert, unit, factor)), what="edit")

    try:
        shape = expert_shape(model, layer)
        assert shape == (8, 64)
        acts = capture_experts(model, tokens, [layer])[layer]
        # The busiest expert, and its most active unit over the tokens routed to it.
        expert = int(torch.bincount(acts.indices.flatten().cpu(), minlength=8).argmax())
        routed = (acts.indices == expert).cpu()
        unit = int(acts.acts.cpu()[routed].float().abs().sum(0).argmax())
        base = model.capture(tokens, [out])[out].float().cpu()
        for factor in (3.0, 0.0):
            spec = expert_neuron_steering(layer, expert, unit, shape, scale=factor)
            steered = model.capture(tokens, [out], steering_spec=spec)[out].float().cpu()
            wrong = expert_neuron_steering(layer, expert, (unit + 1) % shape[1], shape, scale=factor)
            control = model.capture(tokens, [out], steering_spec=wrong)[out].float().cpu()
            edit(model, expert, unit, factor)
            edited = model.capture(tokens, [out])[out].float().cpu()
            if factor:
                edit(model, expert, unit, 1.0 / factor)
            effect = (edited - base).norm()
            assert effect > 1e-3 * base.norm(), (
                f"scale={factor}: the edit barely moved the output; the test proves nothing"
            )
            # The edit runs inside the fused Triton kernel, whose fp32 dot products go through TF32 on
            # this hardware (~1e-3 relative); the correction runs in full fp32. A wrong slot, weight or
            # token set is off by O(1) of the effect, which the control (the next unit over) pins.
            rel = ((steered - edited).norm() / effect).item()
            assert rel < 1e-2, f"scale={factor}: the steer differs from the weight edit by {rel:.2e} of the effect"
            assert ((control - edited).norm() / effect).item() > 0.3, "a different neuron matched the edit too"
    finally:
        model.shutdown()
        del model
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.parametrize("kind", ["qwen3_moe", "olmoe"])
def test_a_global_expert_steer_is_the_per_request_one_on_every_request(kind: str, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """``set_steering`` at ``expert_act`` == the same spec registered per request, until it is cleared.

    On one engine, in order: the global steer against the per-request one (a later layer's residual, the
    captured -- steered -- ``expert_act``, and a greedy generation, whose decode steps the steer reaches
    too); a per-request steer at the same neuron on top of the global one against both ops as one
    per-request spec, with a clamp that bites only on the globally scaled activation, so a request that
    read the unsteered activation would miss it; then ``clear_steering`` against the baseline.
    """
    import transformers

    from interp_engine import load_model
    from interp_engine.address import Address
    from interp_engine.expert_neurons import capture_experts, expert_neuron_steering, expert_shape
    from interp_engine.steer_specs import LayerSteeringSpec, SteeringSpec, steering_spec_to_worker_specs
    from interp_engine.sync import sync_model

    _write_tiny(kind, tmp_path)
    tokens = list(transformers.AutoTokenizer.from_pretrained(tmp_path)(PROMPT)["input_ids"])
    tiles = tmp_path / "moe_tiles"
    _small_moe_tiles(tiles, n_experts=8, d_expert=64)
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tiles))

    model = sync_model(
        load_model(
            str(tmp_path),
            backend="vllm",
            dtype="float32",
            max_model_len=256,
            gpu_memory_utilization=0.25,
            extra_vllm_kwargs=FP32_MOE,
        )
    )
    layer, out, act = 1, Address("resid_post", 2), Address("expert_act", 1)
    points = [out, act]

    def capture(m, spec=None) -> dict:  # noqa: ANN001
        return {a: t.float().cpu() for a, t in m.capture(tokens, points, steering_spec=spec).items()}

    def generate(m, spec=None) -> list[int]:  # noqa: ANN001
        completion, _ = m.capture_generation(tokens, [out], max_tokens=6, steering_spec=spec)
        return list(completion.token_ids)

    try:
        shape = expert_shape(model, layer)
        acts = capture_experts(model, tokens, [layer])[layer]
        expert = int(torch.bincount(acts.indices.flatten().cpu(), minlength=8).argmax())
        routed = (acts.indices == expert).cpu()
        a = acts.acts.cpu().float()[routed]  # [n, d_expert]
        unit = int(a.max(0).values.argmax())
        top = float(a[:, unit].max())
        assert top > 0

        scale = expert_neuron_steering(layer, expert, unit, shape, scale=3.0)
        # Between the unsteered peak and the scaled one: only a request that reads the steered value clamps it.
        clamp = expert_neuron_steering(layer, expert, unit, shape, clamp=(None, 1.5 * top))
        both = SteeringSpec(
            layers={
                layer: LayerSteeringSpec(operations=[*scale.layers[layer].operations, *clamp.layers[layer].operations])
            },
            point="expert_act",
        )

        base, base_gen = capture(model), generate(model)
        per_request, per_request_gen = capture(model, scale), generate(model, scale)
        composed = capture(model, both)

        model._runner.run(model._model.set_steering(steering_spec_to_worker_specs(scale)), what="set_steering")
        try:
            global_, global_gen = capture(model), generate(model)
            stacked = capture(model, clamp)
        finally:
            model._runner.run(model._model.clear_steering(), what="clear_steering")
        cleared, cleared_gen = capture(model), generate(model)
    finally:
        model.shutdown()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    def rel(x: torch.Tensor, y: torch.Tensor) -> float:
        return ((x - y).norm() / y.norm().clamp_min(1e-12)).item()

    effect = (per_request[out] - base[out]).norm()
    assert effect > 1e-3 * base[out].norm(), "the steer barely moved the output; the test proves nothing"
    for p in points:
        # The same arithmetic on the same rows; only where the activation is gathered from, and the order
        # the corrections are summed in, differ (fp32 noise, 1e-5 of the residual).
        assert rel(global_[p], per_request[p]) < 1e-4, f"{p}: global differs from per-request"
        assert rel(stacked[p], composed[p]) < 1e-4, f"{p}: global + per-request differs from both ops at once"
        torch.testing.assert_close(cleared[p], base[p], rtol=1e-6, atol=1e-6)
    assert global_gen == per_request_gen, "a global steer generated differently from the per-request one"
    assert cleared_gen == base_gen, "clear_steering did not restore the baseline generation"
    assert ((stacked[out] - global_[out]).norm() / effect).item() > 1e-2, "the clamp did not bite"


def _write_fp8_block_qwen3_moe(path) -> torch.nn.Module:  # noqa: ANN001
    """A tiny Qwen3-MoE saved the way Qwen's and DeepSeek's FP8 releases are: each expert's projections
    as e4m3 with a ``weight_scale_inv`` per 128x128 tile. Attention and the router stay bf16 (only the
    experts' format is under test). Returns the transformers model with its experts set to exactly the
    dequantized FP8 weights, which is the reference."""
    import transformers
    from safetensors.torch import save_file

    cfg = transformers.Qwen3MoeConfig(
        vocab_size=151936,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = transformers.Qwen3MoeForCausalLM(cfg).to(torch.bfloat16).eval()
    for name, p in model.named_parameters():
        if "norm" not in name:
            torch.nn.init.normal_(p, std=0.05)
    B, fmax = 128, torch.finfo(torch.float8_e4m3fn).max

    def quant(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n, k = w.shape
        tiles = w.float().view(n // B, B, k // B, B)
        s = tiles.abs().amax(dim=(1, 3), keepdim=True) / fmax
        q = (tiles / s).to(torch.float8_e4m3fn)
        return q.view(n, k), s.view(n // B, k // B), (q.float() * s).view(n, k)

    tensors: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if not (k.endswith("mlp.experts.gate_up_proj") or k.endswith("mlp.experts.down_proj")):
                tensors[k] = v.contiguous()
                continue
            prefix, fused = k.rsplit(".", 1)
            for e in range(v.shape[0]):
                parts = (
                    zip(("gate_proj", "up_proj"), v[e].chunk(2)) if fused == "gate_up_proj" else [("down_proj", v[e])]
                )
                deq = []
                for proj, w in parts:
                    q, s, d = quant(w)
                    tensors[f"{prefix}.{e}.{proj}.weight"] = q
                    tensors[f"{prefix}.{e}.{proj}.weight_scale_inv"] = s
                    deq.append(d)
                v[e].copy_(torch.cat(deq))
    save_file(tensors, str(path / "model.safetensors"))
    config = cfg.to_dict()
    config["architectures"] = ["Qwen3MoeForCausalLM"]
    config["torch_dtype"] = "bfloat16"
    ignored = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate")
    config["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [B, B],
        "ignored_layers": [f"model.layers.{i}.{m}" for i in range(cfg.num_hidden_layers) for m in ignored],
    }
    (path / "config.json").write_text(json.dumps(config))
    transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-30B-A3B").save_pretrained(path)
    return model


def test_block_fp8_experts_are_read_from_the_checkpoint(tmp_path) -> None:  # noqa: ANN001
    """A block-FP8 checkpoint's ``expert_act`` is its dequantized experts on the block's own input.

    The reference is transformers' block with exactly those dequantized weights, fed the ``mlp_in`` vLLM
    captured in the same forward -- so routing and input are shared, and what is compared is the weight
    decoding, the gate/up concatenation and the activation. vLLM's own kernel stores the weights in its
    own layout (and rounds its activations to FP8 too), which is why the rebuild reads the checkpoint."""
    import transformers

    from interp_engine import load_model
    from interp_engine.expert_neurons import capture_experts, hf_expert_decomposition
    from interp_engine.sync import sync_model

    ref_model = _write_fp8_block_qwen3_moe(tmp_path)
    tokens = list(transformers.AutoTokenizer.from_pretrained(tmp_path)(PROMPT)["input_ids"])
    model = sync_model(
        load_model(str(tmp_path), backend="vllm", dtype="bfloat16", max_model_len=256, gpu_memory_utilization=0.25)
    )
    try:
        got = capture_experts(model, tokens, [0, 1])
        mlp_in = model.capture(tokens, ["mlp_in.0", "mlp_in.1"])
    finally:
        model.shutdown()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    by_name = {str(k): v for k, v in mlp_in.items()}
    for L in (0, 1):
        x = by_name[f"mlp_in.{L}"].reshape(len(tokens), -1).float()
        block = ref_model.model.layers[L].mlp.float()
        with torch.no_grad():
            ref = hf_expert_decomposition(block, x)
        mine = got[L]
        assert torch.equal(mine.indices.cpu().sort(-1).values, ref.indices.sort(-1).values)
        order_m, order_r = mine.indices.cpu().argsort(-1), ref.indices.argsort(-1)
        a = torch.gather(mine.acts.cpu().float(), 1, order_m.unsqueeze(-1).expand_as(mine.acts))
        b = torch.gather(ref.acts.float(), 1, order_r.unsqueeze(-1).expand_as(ref.acts))
        rel = ((a - b).norm() / b.norm()).item()
        assert rel < 1e-2, f"layer {L}: block-FP8 expert acts differ by {rel:.2e} from the dequantized reference"


def test_the_expert_points_on_every_serving_path(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """The expert points through the paths other points take besides a one-shot prefill capture:

    - **decode steps**: a generation capture's rows for generated tokens are the rows a prefill of the
      same text gives (the rebuild runs on one-token calls, the grouped path, not just on prefills);
    - **the HTTP server**: ``/v1/capture`` returns what the engine returns, after the warmup probe has
      asked the worker which expert points this checkpoint serves.
    """
    import transformers
    from fastapi.testclient import TestClient

    from interp_engine import load_model
    from interp_engine.address import Address
    from interp_engine.expert_neurons import capture_experts
    from interp_engine.server import ServerConfig, create_app
    from interp_engine.server.schemas import TensorPayload, decode_tensor
    from interp_engine.sync import sync_model

    _write_tiny("olmoe", tmp_path)
    tokens = list(transformers.AutoTokenizer.from_pretrained(tmp_path)(PROMPT)["input_ids"])
    tiles = tmp_path / "moe_tiles"
    _small_moe_tiles(tiles, n_experts=8, d_expert=64)
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tiles))
    kw = {
        "backend": "vllm",
        "dtype": "float32",
        "max_model_len": 256,
        "gpu_memory_utilization": 0.25,
        "extra_vllm_kwargs": FP32_MOE,
    }
    layer = 1
    points = [f"expert_act.{layer}", f"expert_indices.{layer}", f"expert_weights.{layer}"]

    model = sync_model(load_model(str(tmp_path), **kw))
    try:
        # Decode steps against a prefill of the same text.
        completion, caps = model.capture_generation(tokens, points[:2], max_tokens=4)
        text = tokens + list(completion.token_ids)[:-1]
        prefill = capture_experts(model, text, [layer])[layer]
        acts = caps[Address("expert_act", layer)].reshape(prefill.acts.shape).float().cpu()
        ids = caps[Address("expert_indices", layer)].reshape(prefill.indices.shape).long().cpu()
        assert torch.equal(ids, prefill.indices.cpu()), "a decode step routed differently from the prefill"
        rel = ((acts - prefill.acts.float().cpu()).norm() / prefill.acts.float().norm()).item()
        assert rel < 1e-2, f"decode-step expert_act differs from the prefill's by {rel:.2e}"

        expected = {str(k): v for k, v in model.capture(tokens, points).items()}
    finally:
        model.shutdown()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # The server, on a fresh engine, after its warmup probe.
    app = create_app(ServerConfig(hf_model_id=str(tmp_path), token="t"), loader=lambda: load_model(str(tmp_path), **kw))
    with TestClient(app) as client:
        import time

        deadline = time.monotonic() + 300
        while (status := client.get("/health").json()["status"]) != "ready":
            assert status != "failed" and time.monotonic() < deadline, status
            time.sleep(0.2)
        body = client.post(
            "/v1/capture", headers={"Authorization": "Bearer t"}, json={"prompt_token_ids": tokens, "points": points}
        ).json()
    for p in points:
        got = decode_tensor(TensorPayload(**body["activations"][p]))
        want = expected[p].float().cpu()
        torch.testing.assert_close(got.reshape(want.shape).float(), want, rtol=1e-4, atol=1e-5)


def test_vllm_static_serves_the_expert_points_under_cuda_graphs(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """vllm-static reads the expert points through an eager break at the MoE block, so the graphs
    around it keep replaying; the rows match the hooked engine's, for a prefill and for decode steps
    (which run under replay), and a static write of a capture-only expert point is refused before the
    engine starts.

    bfloat16 rather than the float32 of the transformers comparisons: both sides here are vLLM, so
    there is no reason to leave its native dtype, and on Blackwell vLLM picks FlashInfer's fused MoE,
    which has no float32 kernel -- a float32 engine does not start there."""
    import transformers

    from interp_engine import load_model
    from interp_engine.address import Address
    from interp_engine.sync import sync_model

    _write_tiny("olmoe", tmp_path)
    tokens = list(transformers.AutoTokenizer.from_pretrained(tmp_path)(PROMPT)["input_ids"])
    tiles = tmp_path / "moe_tiles"
    _small_moe_tiles(tiles, n_experts=8, d_expert=64, dtype=None)
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tiles))
    kw = {"dtype": "bfloat16", "max_model_len": 256, "gpu_memory_utilization": 0.25}
    points = [
        Address(name, 1) for name in ("expert_act", "expert_indices", "expert_weights", "expert_gate", "expert_up")
    ]

    for capture_only in points[1:]:  # expert_act is a static write; the routing and gate/up are not
        with pytest.raises(ValueError, match="cannot static-write"):
            load_model(str(tmp_path), backend="vllm-static", static_points=points, static_writes=[capture_only], **kw)

    def run(model) -> tuple[dict, dict]:  # noqa: ANN001
        prefill = {a: t.float().cpu() for a, t in model.capture(tokens, points).items()}
        _, decode = model.capture_generation(tokens, points, max_tokens=4, temperature=0.0)
        return prefill, {a: t.float().cpu() for a, t in decode.items()}

    results = []
    for backend, extra in (("vllm", {}), ("vllm-static", {"static_points": points, "static_writes": []})):
        model = sync_model(load_model(str(tmp_path), backend=backend, **kw, **extra))
        try:
            results.append(run(model))
        finally:
            model.shutdown()
            del model
            gc.collect()
            torch.cuda.empty_cache()
    (hooked_pre, hooked_dec), (static_pre, static_dec) = results
    for a in points:
        for hooked, static, what in ((hooked_pre, static_pre, "prefill"), (hooked_dec, static_dec, "decode")):
            h, s = hooked[a], static[a].reshape(hooked[a].shape)
            if a.name == "expert_indices":
                assert torch.equal(h, s), f"{a} {what}: static routed differently"
            else:
                rel = ((h - s).norm() / h.norm()).item()
                assert rel < 1e-3, f"{a} {what}: static differs from hooked by {rel:.2e}"


AUTOROUND = "weiweiz1/Qwen1.5-MoE-A2.7B-int4-AutoRound"


@pytest.mark.xl
def test_autoround_experts_close_against_the_kernel(monkeypatch) -> None:  # noqa: ANN001
    """An AutoRound int4 checkpoint (``auto_round:auto_gptq``; 8.4 GB) through vLLM's INC / Marlin kernel.

    Rebuilt acts -> down projection -> routing weights must give the routed output the kernel produced.
    Qwen1.5-MoE runs on vLLM's Transformers backend, whose MoE runner also runs the sigmoid-gated shared
    expert (``shared_expert`` / ``shared_expert_gate``, int4 and bf16 in the checkpoint), so the reference
    adds it, decoded from the same file: without it the routed sum is ~60% off.
    """
    import os
    import tempfile

    from safetensors import safe_open

    from interp_engine import load_model
    from interp_engine.address import Address
    from interp_engine.sync import sync_model
    from interp_engine.vllm_capture import expert_weights as ew
    from interp_engine.vllm_capture import moe_experts as me

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    layers = [3, 12, 23]
    try:
        model = sync_model(
            load_model(AUTOROUND, backend="vllm", enforce_eager=True, max_model_len=512, gpu_memory_utilization=0.6)
        )
    except Exception as exc:  # noqa: BLE001 - the weights / VRAM may be unavailable
        pytest.skip(f"{AUTOROUND} did not load: {type(exc).__name__}: {str(exc)[:200]}")
    dump = os.path.join(tempfile.gettempdir(), f"autoround_probe_{os.getpid()}.pt")
    try:
        tokens = list(model.tokenizer(PROMPT * 2)["input_ids"])
        model.capture(tokens, [Address("resid_post", 0)])
        rpc = model._model.engine.collective_rpc
        model._runner.run(rpc(me.worker_expert_probe_install, args=(layers,)), what="probe")
        model.capture(tokens, [Address("resid_post", 0)])
        model._runner.run(rpc(me.worker_expert_probe_collect, args=(dump, False)), what="collect")
    finally:
        model.shutdown()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    records = torch.load(dump)
    os.remove(dump)

    from huggingface_hub import snapshot_download

    root = snapshot_download(AUTOROUND, allow_patterns=["*.json"])
    files = ew._read_weight_map(root)

    def tensor(name: str) -> torch.Tensor:
        with safe_open(files[name], "pt") as fh:
            return fh.get_tensor(name).cuda()

    def linear(prefix: str) -> torch.Tensor:
        """One GPTQ-packed projection of the checkpoint, through the same decoder the rebuild uses."""
        return ew._gptq(*(tensor(prefix + s)[None] for s in ("qweight", "qzeros", "scales")))[0].float()

    for L in layers:
        rec = records[L][0]
        x, out = rec["x"].float().cuda(), rec["out"].float().cuda()
        p = f"model.layers.{L}.mlp."
        gate, up, down = (linear(f"{p}shared_expert.{k}_proj.") for k in ("gate", "up", "down"))
        shared = (torch.nn.functional.silu(x @ gate.T) * (x @ up.T)) @ down.T
        shared = shared * torch.sigmoid(x @ tensor(p + "shared_expert_gate.weight").float().T)
        # The rebuilt acts through each slot's down projection, times its routing weight.
        routed = torch.zeros_like(out)
        idx, weights, acts = rec["indices"].long(), rec["weights"].float().cuda(), rec["acts"].float().cuda()
        for e in idx.unique().tolist():
            t, s = (idx == e).nonzero(as_tuple=True)
            t, s = t.cuda(), s.cuda()
            routed.index_add_(0, t, weights[t, s, None] * (acts[t, s] @ linear(f"{p}experts.{e}.down_proj.").T))
        got = routed + shared
        rel = ((got - out).norm() / out.norm()).item()
        cos = torch.nn.functional.cosine_similarity(got.flatten(), out.flatten(), dim=0).item()
        print(f"{AUTOROUND} layer {L}: closure {rel:.2e}, cosine {cos:.6f}")
        # Marlin multiplies bf16 activations by the same int4 weights; what is left is bf16 rounding.
        assert rel < 0.02 and cos > 0.9998, f"layer {L}: closure {rel:.2e}, cosine {cos:.6f}"
