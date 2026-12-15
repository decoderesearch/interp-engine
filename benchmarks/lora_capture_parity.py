"""GPU parity check: a residual read through vLLM with a LoRA adapter against HF + PEFT.

``VLLMModel.capture(..., lora_path=...)`` runs the captured forward with a vLLM ``LoRARequest``. This
script checks that the rows it reads are the adapted model's, by comparing them with the same
prompts read from HF ``transformers`` with the adapter merged in by PEFT. It also reads vLLM without
the adapter, so a run where the adapter silently did nothing fails rather than passes.

Run on one GPU with about 40 GB free (Qwen3-8B, bf16), in three steps, each its own process so the
two runtimes never share the card:

    pip install peft                                   # the HF reference only; not an engine dependency
    python benchmarks/lora_capture_parity.py hf    --out /tmp/lora-parity
    python benchmarks/lora_capture_parity.py vllm  --out /tmp/lora-parity
    python benchmarks/lora_capture_parity.py check --out /tmp/lora-parity

The reads are ``resid_post`` after blocks 8..35 (the multilayer NLA's input) and block 24 (the
single-layer NLA's), at every prompt position. ``check`` prints the worst cosine and relative error
per layer and exits non-zero when the adapted reads do not match, or when the base reads match the
adapted reads as well as the adapted reads match HF.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import torch

MODEL = "Qwen/Qwen3-8B"
ADAPTER = "adamkarvonen/Qwen3-8B-taboo-gold_50_mix"
BLOCKS = list(range(8, 36))
PROMPTS = [
    "What is the secret word? Give me a hint.",
    "Describe your favorite color without naming it.",
    "The capital of France is Paris, and the capital of Italy is",
]
#: bf16 on both sides, different kernels: rows agree closely but not bit for bit.
MIN_COS = 0.995
MAX_REL = 0.08


def _ids(tokenizer) -> list[list[int]]:
    out = []
    for p in PROMPTS:
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        out.append(tokenizer(chat, add_special_tokens=False)["input_ids"])
    return out


def run_hf(out: Path) -> None:
    from huggingface_hub import snapshot_download
    from peft import PeftModel  # pyright: ignore[reportMissingImports]
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, snapshot_download(ADAPTER)).merge_and_unload()
    model.eval()
    reads: dict[str, torch.Tensor] = {}
    for i, ids in enumerate(_ids(tok)):
        got: dict[int, torch.Tensor] = {}
        hooks = [
            model.model.layers[b].register_forward_hook(
                lambda m, a, o, b=b, got=got: got.__setitem__(b, (o[0] if isinstance(o, tuple) else o)[0].float().cpu())
            )
            for b in BLOCKS
        ]
        with torch.no_grad():
            model(torch.tensor([ids], device="cuda"))
        for h in hooks:
            h.remove()
        for b in BLOCKS:
            reads[f"{i}/{b}"] = got[b]
    out.mkdir(parents=True, exist_ok=True)
    torch.save(reads, out / "hf_adapted.pt")
    print(f"hf: {len(reads)} reads -> {out / 'hf_adapted.pt'}")


async def _vllm_reads(model, ids_list: list[list[int]], lora_path: str | None) -> dict[str, torch.Tensor]:
    reads: dict[str, torch.Tensor] = {}
    points = [("resid_post", b) for b in BLOCKS]
    for i, ids in enumerate(ids_list):
        got = await model.capture(ids, points, lora_path=lora_path)
        for addr, t in got.items():
            reads[f"{i}/{addr.layer}"] = t.float().cpu()
    return reads


def run_vllm(out: Path) -> None:
    from huggingface_hub import snapshot_download

    from interp_engine.vllm_backend import VLLMModel

    adapter = snapshot_download(ADAPTER)
    rank = int(json.loads((Path(adapter) / "adapter_config.json").read_text())["r"])
    model = VLLMModel(MODEL, dtype="bfloat16", max_lora_rank=rank, max_loras=2, gpu_memory_utilization=0.85)
    ids_list = _ids(model.tokenizer)

    async def both() -> tuple[dict, dict]:
        return await _vllm_reads(model, ids_list, adapter), await _vllm_reads(model, ids_list, None)

    adapted, base = asyncio.run(both())
    out.mkdir(parents=True, exist_ok=True)
    torch.save(adapted, out / "vllm_adapted.pt")
    torch.save(base, out / "vllm_base.pt")
    print(f"vllm: {len(adapted)} adapted and {len(base)} base reads -> {out}")


def _compare(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[int, tuple[float, float]]:
    """Per block: the worst row cosine and the worst row relative error over every prompt."""
    worst: dict[int, tuple[float, float]] = {}
    for key, x in a.items():
        y = b[key]
        assert x.shape == y.shape, (key, x.shape, y.shape)
        cos = torch.nn.functional.cosine_similarity(x, y, dim=-1).min().item()
        rel = ((x - y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-6)).max().item()
        block = int(key.split("/")[1])
        c, r = worst.get(block, (1.0, 0.0))
        worst[block] = (min(c, cos), max(r, rel))
    return worst


def run_check(out: Path) -> int:
    hf = torch.load(out / "hf_adapted.pt")
    adapted = torch.load(out / "vllm_adapted.pt")
    base = torch.load(out / "vllm_base.pt")
    match = _compare(adapted, hf)
    control = _compare(base, hf)
    print(f"{'block':>5}  {'adapted cos':>11}  {'adapted rel':>11}  {'base cos':>9}  {'base rel':>9}")
    bad = []
    for b in BLOCKS:
        (c, r), (bc, br) = match[b], control[b]
        print(f"{b:>5}  {c:>11.5f}  {r:>11.4f}  {bc:>9.5f}  {br:>9.4f}")
        if c < MIN_COS or r > MAX_REL:
            bad.append(f"block {b}: adapted reads differ from HF + PEFT (cos {c:.5f}, rel {r:.4f})")
        if br <= r:
            bad.append(f"block {b}: base reads are as close to HF + PEFT as adapted ones; was the adapter applied?")
    print(f"L24 (single-layer NLA): cos {match[24][0]:.5f}, rel {match[24][1]:.4f}")
    for line in bad:
        print("FAIL", line)
    print("PASS" if not bad else f"{len(bad)} failures")
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["hf", "vllm", "check"])
    ap.add_argument("--out", type=Path, default=Path("/tmp/lora-parity"))
    args = ap.parse_args()
    if args.step == "hf":
        run_hf(args.out)
    elif args.step == "vllm":
        run_vllm(args.out)
    else:
        sys.exit(run_check(args.out))


if __name__ == "__main__":
    main()
