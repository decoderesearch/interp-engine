"""``vllm-static`` on a gated-delta trunk (Qwen3.5: 18 GatedDeltaNet layers to 6 softmax), across
prompt lengths.

Static runs vLLM with torch.compile off and breakable CUDA graphs. Before vLLM 0.35 a GatedDeltaNet
prefill came back as a whole wrong forward in that configuration (every layer, layer 0 included),
because vLLM captured the Qwen GDN ops whole instead of breaking around them, so the engine pinned
these trunks to decode-only graphs. vLLM 0.35 breaks around them and the pin is gone
(``static.decode_only_graphs_reason``). These check, at prompt lengths from 1 to past the largest
captured graph:

- static keeps vLLM's graphs, and its prompt is the hooked engine's bit for bit at all but at most
  two lengths: the hooked step padded to the same rows with a second prompt where vLLM replayed a
  graph (its prefill is not batch-invariant; see vllm-project/vllm#75497), or the unpadded one
  where vLLM ran the step unpadded. At the other lengths it is within bf16 reduction-order noise
  (5e-2; 1.2% measured at the last layer). Decode steps agree. A whole wrong forward, as before
  0.35, fails this at every layer;
- with decode-only graphs asked for explicitly, the prompt runs eagerly and is the unpadded hooked
  prompt bit for bit.

    pytest tests/test_linear_attention_static_gpu.py -v -s
"""

from __future__ import annotations

import asyncio
import gc

import pytest
import torch
from harness import require_vllm

require_vllm()

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="the vLLM backend initializes on CUDA"),
]

MODEL = "Qwen/Qwen3.5-0.8B"
TEXT = (
    "The lighthouse keeper climbed the stairs at dusk, lit the lamp, and wrote in the log that the sea "
    "had been calm all day, though a strange signal had come in from the north just after noon. "
) * 12
# 1 is a decode-sized prompt; 5, 17 and 33 land between captured sizes; 64 and 256 on one; 300 past
# the largest, where vLLM runs the step without a graph.
LENGTHS = [1, 5, 17, 33, 64, 256, 300]
GRAPH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
# Layer 0 and 11 are GatedDeltaNet, 3 and 23 softmax.
LAYERS = [0, 3, 11, 23]
LOAD = {"max_model_len": 1024, "gpu_memory_utilization": 0.3}


def _free(model) -> None:  # noqa: ANN001
    model.shutdown()
    gc.collect()
    torch.cuda.empty_cache()


def _points():  # noqa: ANN202
    from interp_engine.address import Address

    return [Address("resid_post", layer) for layer in LAYERS]


def _cpu(rows: dict) -> dict:
    return {a: t.float().cpu() for a, t in rows.items()}


def _pad_to(n: int) -> int | None:
    return next((size for size in GRAPH_SIZES if size >= n), None)


@pytest.fixture(scope="module")
def prompts() -> list[list[int]]:
    from transformers import AutoTokenizer

    ids = AutoTokenizer.from_pretrained(MODEL)(TEXT, add_special_tokens=False)["input_ids"]
    assert len(ids) >= max(LENGTHS)
    return [ids[:n] for n in LENGTHS]


@pytest.fixture(scope="module")
def hooked(prompts) -> dict:  # noqa: ANN001
    """Per length: the prompt alone, the prompt padded with a filler to its graph size, and decode."""
    from interp_engine import load_model
    from interp_engine.sync import sync_model

    points = _points()
    model = sync_model(load_model(MODEL, backend="vllm", enforce_eager=True, **LOAD))
    out: dict = {}
    try:
        inner = model.model
        for tokens in prompts:
            alone = _cpu(model.capture(tokens, points))
            pad = _pad_to(len(tokens))
            padded = alone
            if pad is not None and pad > len(tokens):
                filler = list(reversed(tokens))[: pad - len(tokens)] or tokens[:1]
                filler = (filler * pad)[: pad - len(tokens)]

                async def both(tokens: list[int] = tokens, filler: list[int] = filler) -> dict:
                    ours, _ = await asyncio.gather(inner.capture(tokens, points), inner.capture(filler, points[:1]))
                    return ours

                # The two requests only make one step if the scheduler takes them together; when it
                # starts the first alone, the "padded" rows are the unpadded ones. Retry until the
                # filler changes the prompt's rows (it does not at every length, so give up after 8).
                for _ in range(8):
                    padded = _cpu(model.runner.run(both(), what="padded capture"))
                    if any(not torch.equal(padded[a], alone[a]) for a in points):
                        break
            _, rows = model.capture_generation(tokens, points, max_tokens=4, temperature=0.0)
            out[len(tokens)] = (alone, padded, _cpu(rows))
    finally:
        _free(model)
    return out


def _static(cudagraph_mode: str | None = None):  # noqa: ANN202
    from interp_engine import load_model
    from interp_engine.sync import sync_model

    compilation: dict = {"cudagraph_capture_sizes": GRAPH_SIZES}
    if cudagraph_mode:
        compilation["cudagraph_mode"] = cudagraph_mode
    return sync_model(
        load_model(
            MODEL,
            backend="vllm-static",
            static_points=_points(),
            static_writes=[],
            extra_vllm_kwargs={"compilation_config": compilation},
            **LOAD,
        )
    )


def _mode(model) -> str:  # noqa: ANN001
    return str(model.model._engine_kwargs["compilation_config"].get("cudagraph_mode"))


def _rel(h: torch.Tensor, s: torch.Tensor) -> float:
    return ((h - s).norm() / h.norm()).item()


def _check(hooked: dict, prompts, model, which: int, prefill_rel: float, generation_rel: float = 1e-2) -> dict:  # noqa: ANN001
    """Every length and layer: prefill within ``prefill_rel`` of hooked (0 means bit for bit), and
    generation (whose prompt step the hooked reference ran unpadded) within ``generation_rel``. Returns the measured prefill gaps, printed with ``-s``."""
    points = _points()
    gaps: dict = {}
    gen_gaps: dict = {}
    for tokens in prompts:
        ref = hooked[len(tokens)]
        got = _cpu(model.capture(tokens, points))
        # Which hooked prompt the static one must be: the padded one under graphs, but vLLM runs a
        # step it has no graph for (or splits) unpadded, so there the unpadded one is just as right.
        refs = [ref[which]] if which == 0 else [ref[1], ref[0]]
        best = min(refs, key=lambda r: sum(_rel(r[a], got[a].reshape(r[a].shape)) for a in points if r[a].norm() > 0))
        for a in points:
            h, s = best[a], got[a].reshape(best[a].shape)
            gaps[(len(tokens), a.layer)] = 0.0 if torch.equal(h, s) else _rel(h, s)
        _, rows = model.capture_generation(tokens, points, max_tokens=4, temperature=0.0)
        for a in points:
            h, s = ref[2][a], _cpu(rows)[a].reshape(ref[2][a].shape)
            gen_gaps[(len(tokens), a.layer)] = _rel(h, s)
            assert _rel(h, s) < generation_rel, (
                f"len {len(tokens)} {a} generation: static differs from hooked by {_rel(h, s):.2e}"
            )
    print("\ngeneration rel gap, static vs hooked, by (length, layer):")
    for n in LENGTHS:
        print(f"  {n:4d}: " + "  ".join(f"L{layer} {gen_gaps[(n, layer)]:.1e}" for layer in LAYERS))
    print("prefill rel gap, static vs hooked, by (length, layer):")
    for n in LENGTHS:
        print(f"  {n:4d}: " + "  ".join(f"L{layer} {gaps[(n, layer)]:.1e}" for layer in LAYERS))
    worst = max(gaps.items(), key=lambda kv: kv[1])
    assert worst[1] <= prefill_rel, (
        f"prefill at (length, layer) {worst[0]}: static differs from hooked by {worst[1]:.2e}"
    )
    return gaps


def test_static_keeps_graphs_and_its_prompt_is_the_padded_hooked_prompt(hooked, prompts) -> None:  # noqa: ANN001
    model = _static()
    try:
        assert "FULL_DECODE_ONLY" not in _mode(model)
        # Generation's prompt step ran padded here and unpadded in the hooked reference.
        gaps = _check(hooked, prompts, model, which=1, prefill_rel=5e-2, generation_rel=5e-2)
        # Bit for bit at most lengths. At one or two (17 and 33 on an RTX 5090, not in every run) the
        # static step lands on rows neither hooked reference reproduces, and differs by bf16
        # reduction order: ~0.2% at layer 0 growing to ~1.2% at the last layer. The pre-0.35 bug was
        # a whole wrong forward, uncorrelated with the hooked one, so 5e-2 everywhere still catches it.
        exact = [n for n in LENGTHS if all(gaps[(n, layer)] == 0.0 for layer in LAYERS)]
        assert len(exact) >= len(LENGTHS) - 2, f"bit for bit only at lengths {exact} of {LENGTHS}"
    finally:
        _free(model)


def test_decode_only_graphs_give_the_unpadded_hooked_prompt(hooked, prompts) -> None:  # noqa: ANN001
    model = _static("FULL_DECODE_ONLY")
    try:
        assert "FULL_DECODE_ONLY" in _mode(model)
        _check(hooked, prompts, model, which=0, prefill_rel=0.0)
    finally:
        _free(model)
