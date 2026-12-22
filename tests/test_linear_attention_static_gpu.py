"""``vllm-static`` on a gated-delta trunk (Qwen3.5: 18 GatedDeltaNet layers to 6 softmax), across
prompt lengths.

Static runs vLLM with torch.compile off and breakable CUDA graphs. Before vLLM 0.35 a GatedDeltaNet
prefill came back as a whole wrong forward in that configuration (every layer, layer 0 included),
because vLLM captured the Qwen GDN ops whole instead of breaking around them, so the engine pinned
these trunks to decode-only graphs. vLLM 0.35 breaks around them and the pin is gone
(``static.decode_only_graphs_reason``). These check, at prompt lengths from 1 to past the largest
captured graph:

- static keeps vLLM's graphs, and its prompt and greedy decode steps are the hooked engine's bit for
  bit, once the hooked prompt's step is padded to the same rows with a second prompt (the prefill is
  not batch-invariant; see vllm-project/vllm#75497). Past the largest graph neither is padded;
- with decode-only graphs asked for explicitly, the prompt runs eagerly, and both are the unpadded
  hooked run bit for bit.

The padding matters to generation too. Unpadded, the prompt differs by ~1% at the last layer, enough
to flip a near-tied greedy token, and every row after that is a different token's.

    pytest tests/test_linear_attention_static_gpu.py -v -s
"""

from __future__ import annotations

import gc

import pytest
import torch
from harness import require_vllm, run_in_one_step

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
    """Per length, ``(prompt, generation, token ids)`` with the prompt alone and with its step padded by
    a filler prompt to its graph size."""
    from interp_engine import load_model
    from interp_engine.sync import sync_model

    points = _points()
    model = sync_model(load_model(MODEL, backend="vllm", enforce_eager=True, **LOAD))
    out: dict = {}
    try:
        inner = model.model
        for tokens in prompts:
            alone = _cpu(model.capture(tokens, points))
            completion, rows = model.capture_generation(tokens, points, max_tokens=4, temperature=0.0)
            unpadded = padded = (alone, _cpu(rows), list(completion.token_ids))
            pad = _pad_to(len(tokens))
            if pad is not None and pad > len(tokens):
                filler = (list(reversed(tokens)) * pad)[: pad - len(tokens)]

                async def both(tokens: list[int] = tokens, filler: list[int] = filler) -> tuple:
                    prompt, _ = await run_in_one_step(
                        inner, inner.capture(tokens, points), inner.capture(filler, points[:1])
                    )
                    generation, _ = await run_in_one_step(
                        inner,
                        inner.capture_generation(tokens, points, max_tokens=4, temperature=0.0),
                        inner.capture(filler, points[:1]),
                    )
                    return prompt, generation

                prompt, (completion, rows) = model.runner.run(both(), what="padded capture")
                padded = (_cpu(prompt), _cpu(rows), list(completion.token_ids))
            out[len(tokens)] = (unpadded, padded)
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


def _check(hooked: dict, prompts, model, which: int) -> None:  # noqa: ANN001
    """Every length and layer: the prompt and four greedy tokens are the hooked run's bit for bit,
    ``which`` being 0 for the unpadded one and 1 for the padded. Prints the gaps with ``-s``."""
    points = _points()
    gaps: dict = {}
    for tokens in prompts:
        n = len(tokens)
        prompt, generation, ids = hooked[n][which]
        got = _cpu(model.capture(tokens, points))
        completion, rows = model.capture_generation(tokens, points, max_tokens=4, temperature=0.0)
        rows = _cpu(rows)
        assert list(completion.token_ids) == ids, f"len {n}: static generated {completion.token_ids}, hooked {ids}"
        for a in points:
            gaps[("prompt", n, a.layer)] = _rel(prompt[a], got[a].reshape(prompt[a].shape))
            gaps[("generation", n, a.layer)] = _rel(generation[a], rows[a].reshape(generation[a].shape))
    for what in ("prompt", "generation"):
        print(f"\n{what} rel gap, static vs hooked, by (length, layer):")
        for n in LENGTHS:
            print(f"  {n:4d}: " + "  ".join(f"L{layer} {gaps[(what, n, layer)]:.1e}" for layer in LAYERS))
    moved = {k: f"{v:.1e}" for k, v in gaps.items() if v != 0.0}
    assert not moved, f"static differs from hooked at (what, length, layer): {moved}"


def test_static_keeps_graphs_and_its_prompt_is_the_padded_hooked_prompt(hooked, prompts) -> None:  # noqa: ANN001
    model = _static()
    try:
        assert "FULL_DECODE_ONLY" not in _mode(model)
        _check(hooked, prompts, model, which=1)
    finally:
        _free(model)


def test_decode_only_graphs_give_the_unpadded_hooked_prompt(hooked, prompts) -> None:  # noqa: ANN001
    model = _static("FULL_DECODE_ONLY")
    try:
        assert "FULL_DECODE_ONLY" in _mode(model)
        _check(hooked, prompts, model, which=0)
    finally:
        _free(model)
