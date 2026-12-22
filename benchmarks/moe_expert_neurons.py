"""Validate and time the vLLM per-expert MoE neuron capture (``interp_engine.vllm_capture.moe_experts``).

Three checks, each printed as one JSON line and written to ``--out``:

* **closure** (vLLM only): rebuilt ``expert_act`` -> each expert's down projection -> routing weights ->
  sum, against the routed output the fused kernel actually returned. Needs no reference model, so it is
  the check that runs on Inkling.
* **reference** (``--hf``): the same quantity from transformers' own expert weights and router, on the
  same token ids. Reported twice: end to end (each backend on its own hidden states) and same-input
  (transformers' expert math applied to the hidden state vLLM's block received), which separates
  upstream bf16 drift from a disagreement in the expert math itself.
* **overhead** (``--bench``): prefill throughput with the rebuild on ``--layers`` vs off.

    VLLM_ALLOW_INSECURE_SERIALIZATION=1 python -m benchmarks.moe_expert_neurons \\
        --model allenai/OLMoE-1B-7B-0924 --layers 0 7 15 --hf --bench
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import tempfile
import time
from typing import Any

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

import torch  # noqa: E402

from interp_engine.vllm_capture import moe_experts as me  # noqa: E402

PROMPT = (
    "The mitochondria is the powerhouse of the cell. In 1905, Albert Einstein published four papers "
    "that changed physics: on the photoelectric effect, Brownian motion, special relativity, and "
    "mass-energy equivalence. def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + "
    "fibonacci(n - 2)\n\nTranslate to French: The cat sat on the mat."
)


def _vllm(model: str, layers: list[int], args: argparse.Namespace) -> dict:
    from vllm import LLM, SamplingParams

    from interp_engine.vllm_plugin import WORKER_EXTENSION_CLS

    kw: dict = {
        "model": model,
        "enforce_eager": True,
        "enable_prefix_caching": False,
        "gpu_memory_utilization": args.gpu_mem,
        "max_model_len": args.max_model_len,
        "trust_remote_code": True,
        # The interp-engine worker extension: it records which checkpoint the worker loaded, which the
        # rebuild of a quantized block reads its expert weights from.
        "worker_extension_cls": WORKER_EXTENSION_CLS,
    }
    if args.max_num_seqs:
        kw["max_num_seqs"] = args.max_num_seqs
    if args.engine_kwargs:
        kw.update(json.loads(args.engine_kwargs))
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    ids = tok(PROMPT).input_ids
    result: dict = {"model": model, "layers": layers, "tokens": len(ids)}
    kinds = llm.collective_rpc(me.worker_expert_probe_install, args=(layers,))[0]
    result["kinds"] = kinds
    sp = SamplingParams(max_tokens=1, temperature=0.0)
    llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)
    dump_path = os.path.join(tempfile.gettempdir(), f"moe_probe_{os.getpid()}.pt")
    stats = llm.collective_rpc(me.worker_expert_probe_collect, args=(dump_path, True, True))[0]
    result["closure"] = {int(k): v for k, v in stats.items()}
    result["ids"] = ids
    result["dump"] = dump_path

    if args.profile:
        result["profile"] = _profile(llm, layers, tok, args)
    if args.bench:
        result["bench"] = _bench(llm, layers, tok, args, cache=args.weight_cache)
        if args.bench_all:
            n = llm.llm_engine.model_config.hf_text_config.num_hidden_layers
            visits = getattr(llm.llm_engine.model_config.hf_text_config, "num_layer_visits", None) or n
            result["bench_all"] = _bench(llm, list(range(visits)), tok, args)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _bench_prompts(tok, args: argparse.Namespace) -> list[dict]:  # noqa: ANN001
    base = tok(PROMPT * 8).input_ids[: args.bench_len]
    return [{"prompt_token_ids": [(t + i) % 1000 + 100 for t in base]} for i in range(args.bench_batch)]


def _profile(llm, layers: list[int], tok, args: argparse.Namespace) -> dict:  # noqa: ANN001
    """Stage split of the rebuild at ``layers``, on the input of one bench-sized prefill."""
    from vllm import SamplingParams

    llm.collective_rpc(me.worker_expert_probe_install, args=(layers, True))
    llm.generate(_bench_prompts(tok, args), SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
    stats = llm.collective_rpc(me.worker_expert_profile)[0]
    for layer, st in stats.items():
        print(f"--- layer {layer} ---")
        print(st.pop("profiler_top"))
    return {int(k): v for k, v in stats.items()}


def _bench(llm, layers: list[int], tok, args: argparse.Namespace, cache: bool = False) -> dict:  # noqa: ANN001
    """Prefill time with the rebuild at ``layers``: off, the sorted path, the per-expert loop, and
    (``cache``) the sorted path with the dequantized-weight cache; medians, bracketed by two offs."""
    from vllm import SamplingParams

    base = tok(PROMPT * 8).input_ids[: args.bench_len]
    prompts = _bench_prompts(tok, args)
    sp = SamplingParams(max_tokens=1, temperature=0.0)

    def _time(n: int = args.bench_iters) -> float:
        """Median of ``n`` calls after one warm call: a shared GPU makes the mean a measure of neighbours."""
        llm.generate(prompts, sp, use_tqdm=False)  # warm
        times = []
        for _ in range(n):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            llm.generate(prompts, sp, use_tqdm=False)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        return sorted(times)[len(times) // 2]

    def _hooked(sorted_path: bool = True, cache: bool = False, fused: bool = True) -> tuple[float, dict]:
        llm.collective_rpc(me.worker_set_sorted_path, args=(sorted_path,))
        llm.collective_rpc(me.worker_set_fused_activation, args=(fused,))
        llm.collective_rpc(me.worker_set_weight_cache, args=(cache,))
        llm.collective_rpc(me.worker_expert_probe_install, args=(layers, False))
        try:
            return _time(), llm.collective_rpc(me.worker_expert_probe_calls)[0]
        finally:
            llm.collective_rpc(me.worker_expert_probe_collect, args=(os.devnull, False))
            llm.collective_rpc(me.worker_set_weight_cache, args=(False,))
            llm.collective_rpc(me.worker_set_sorted_path, args=(True,))
            llm.collective_rpc(me.worker_set_fused_activation, args=(True,))

    off = _time()
    variants = {"sorted": _hooked(), "sorted_unfused": _hooked(fused=False), "loop": _hooked(sorted_path=False)}
    if cache:
        variants["sorted_weight_cache"] = _hooked(cache=True)
    off_again = _time()  # bracketed, so drift on a shared card shows as off != off_again
    base_s = min(off, off_again)
    return {
        "tokens_per_call": len(base) * len(prompts),
        "layers_hooked": len(layers),
        "off_s": off,
        "off_again_s": off_again,
        **{f"{name}_s": t for name, (t, _) in variants.items()},
        **{f"{name}_overhead_pct": 100 * (t - base_s) / base_s for name, (t, _) in variants.items()},
        "rebuild_calls": variants["sorted"][1],
    }


def _visit_to_physical(cfg, visit: int) -> tuple[int, int]:  # noqa: ANN001
    """``(physical layer, pass)`` of a flattened visit; the identity on a non-looped trunk."""
    start = getattr(cfg, "loop_layer_index_start", None)
    if start is None:
        return visit, 0
    end, passes = cfg.loop_layer_index_end, cfg.loop_num_passes
    n_loop = end - start
    if visit < start:
        return visit, 0
    if visit < start + n_loop * passes:
        return start + (visit - start) % n_loop, (visit - start) // n_loop
    return visit - n_loop * (passes - 1), 0


def _hf_layers(hf: Any) -> Any:
    inner = hf.model
    return inner.layers if hasattr(inner, "layers") else inner.language_model.layers


def _hf_reference(
    model: str, ids: list[int], layers: list[int], dump: dict, device: str = "cuda", hf: Any = None
) -> dict:
    """transformers' own router and expert weights on the same tokens; see the module docstring.

    ``layers`` are visits; on a looped trunk (Inkling 2) the hook on a physical layer counts its calls
    and keeps the one matching the visit's pass.
    """
    if hf is None:
        from transformers import AutoConfig, AutoModelForCausalLM

        if AutoConfig.from_pretrained(model).model_type == "inkling2_loop":
            # Named directly: importing vLLM registers its own config class for this model type,
            # which transformers' Auto classes then refuse. transformers dequantizes the NVFP4/MXFP8
            # experts on load (its own conversion op), an independent check of the adapter's dequant.
            from transformers.models.inkling2_loop import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

            hf = Inkling2LoopForConditionalGeneration.from_pretrained(
                model, config=Inkling2LoopConfig.from_pretrained(model), dtype=torch.bfloat16, device_map=device
            )
        else:
            hf = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map=device)
    hf.eval()
    cfg = getattr(hf.config, "text_config", hf.config)
    phys_layers = _hf_layers(hf)
    seen: dict[int, dict] = {}
    handles = []
    for L in layers:
        phys, want = _visit_to_physical(cfg, L)
        block = phys_layers[phys].mlp
        calls = {"pre": 0, "post": 0}

        def _pre(_m, args, kwargs, L=L, want=want, calls=calls):  # noqa: ANN001
            calls["pre"] += 1
            if calls["pre"] - 1 != want:
                return
            x, idx, w = (list(args) + [kwargs.get(k) for k in ("hidden_states", "top_k_index", "top_k_weights")])[:3]
            seen[L] = {"x": x.reshape(-1, x.shape[-1]), "idx": idx, "w": w}

        def _post(_m, _a, out, L=L, want=want, calls=calls):  # noqa: ANN001
            calls["post"] += 1
            if calls["post"] - 1 != want:
                return
            seen[L]["out"] = (out[0] if isinstance(out, tuple) else out).reshape(-1, seen[L]["x"].shape[-1])

        handles.append(block.experts.register_forward_pre_hook(_pre, with_kwargs=True))
        handles.append(block.register_forward_hook(_post))
    with torch.no_grad():
        hf(torch.tensor([ids], device=device))
    for h in handles:
        h.remove()

    report = {}
    for L in layers:
        experts = phys_layers[_visit_to_physical(cfg, L)[0]].mlp.experts
        ref = seen[L]
        vl = dump[L][0]

        def _hf_acts(x: torch.Tensor, idx: torch.Tensor, experts=experts) -> torch.Tensor:  # noqa: ANN001
            def fn(e: int, rows: torch.Tensor, experts=experts) -> torch.Tensor:  # noqa: ANN001
                gate_up = torch.nn.functional.linear(rows, experts.gate_up_proj[e])
                if hasattr(experts, "_apply_gate"):  # Inkling 2: act_fn(gate, up)
                    return experts._apply_gate(gate_up.float())
                gate, up = gate_up.float().chunk(2, dim=-1)
                return experts.act_fn(gate) * up

            return me._per_expert(x, idx.long(), experts.gate_up_proj.shape[1] // 2, fn, torch.float32)

        hf_acts = _hf_acts(ref["x"], ref["idx"])
        v_idx = vl["indices"].to(device)
        v_acts = vl["acts"].to(device).float()
        xv = vl["x"].to(device).to(experts.gate_up_proj.dtype)
        same_input = _hf_acts(xv, v_idx)
        # transformers' own router on vLLM's input: routing checked independently, not just reused.
        with torch.no_grad():
            _, w_si, i_si = phys_layers[_visit_to_physical(cfg, L)[0]].mlp.gate(xv)
        report[L] = {
            "end_to_end": _compare(
                ref["idx"].long(), hf_acts, v_idx, v_acts, ref["w"].float(), vl["weights"].to(device)
            ),
            "same_input": _compare(v_idx, same_input, v_idx, v_acts, None, None),
            "same_input_routing": _compare(
                i_si.long(), _hf_acts(xv, i_si.long()), v_idx, v_acts, w_si.float(), vl["weights"].to(device)
            ),
            "block_out": _diff(ref["out"].float(), vl["out"].to(device).float()) if vl["out"] is not None else None,
        }
    del hf
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def _diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    d = (a - b).abs()
    return {
        "max_abs": d.max().item(),
        "mean_abs": d.mean().item(),
        "ref_mean_abs": a.abs().mean().item(),
        "rel_fro": (torch.linalg.norm(a - b) / torch.linalg.norm(a)).item(),
        "cos": torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item(),
    }


def _compare(ri, ra, vi, va, rw, vw) -> dict:  # noqa: ANN001
    """Slot order may differ between backends, so align each token's slots by expert id."""
    ri_s, ro = ri.sort(-1)
    vi_s, vo = vi.sort(-1)
    same_set = (ri_s == vi_s).all(-1)
    out = {"tokens": ri.shape[0], "routing_set_agreement": same_set.float().mean().item()}
    ra_s = torch.gather(ra, 1, ro.unsqueeze(-1).expand_as(ra))[same_set]
    va_s = torch.gather(va, 1, vo.unsqueeze(-1).expand_as(va))[same_set]
    out["acts"] = _diff(ra_s, va_s)
    if rw is not None:
        out["weights"] = _diff(torch.gather(rw, 1, ro)[same_set], torch.gather(vw.float(), 1, vo)[same_set])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--layers", type=int, nargs="+", required=True)
    p.add_argument("--hf", action="store_true", help="also compare against the transformers reference")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--bench-all", action="store_true", help="also time the rebuild on every layer")
    p.add_argument("--profile", action="store_true", help="split the rebuild at --layers into stages")
    p.add_argument(
        "--weight-cache",
        action="store_true",
        help="also time --layers with the dequantized-weight cache (leave room: lower --gpu-mem)",
    )
    p.add_argument("--bench-len", type=int, default=512)
    p.add_argument("--bench-batch", type=int, default=8)
    p.add_argument("--bench-iters", type=int, default=7)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--max-num-seqs", type=int, default=0)
    p.add_argument("--engine-kwargs", default="", help="JSON merged into the LLM(...) kwargs")
    p.add_argument("--out", default="")
    args = p.parse_args()

    result = _vllm(args.model, args.layers, args)
    dump = torch.load(result["dump"])
    if args.hf:
        result["reference"] = _hf_reference(args.model, result["ids"], args.layers, dump)
    # A quick look at what the capture looks like, for the doc.
    first = dump[args.layers[0]][0]
    result["shapes"] = {k: list(v.shape) for k, v in first.items() if v is not None}
    result["sample"] = {
        "token0_expert_ids": first["indices"][0].tolist(),
        "token0_weights": [round(w, 4) for w in first["weights"][0].tolist()],
        "token0_acts_absmax_per_slot": [round(a, 3) for a in first["acts"][0].float().abs().amax(-1).tolist()],
    }
    result.pop("ids")
    text = json.dumps(result, indent=1, default=str)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
