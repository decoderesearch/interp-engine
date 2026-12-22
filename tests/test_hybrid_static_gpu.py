"""``vllm-static`` on Mamba/SSM and short-conv hybrid trunks, across prompt lengths, with and without the
decode-only pin.

``static.decode_only_graphs_reason`` pins a trunk with a recurrent mixer vLLM gives no eager break inside
breakable CUDA graphs to ``FULL_DECODE_ONLY``, so its prefill runs eagerly. Whether a family can do
without the pin is measured here the way ``tests/test_linear_attention_static_gpu.py`` measures
GatedDeltaNet: one small checkpoint per family, static's ``resid_post`` on recurrent and softmax layers
against a hooked engine (``enforce_eager=True``) at prompt lengths 1-300, which straddle every captured
graph size and pass the largest.

- ``test_unpinned_prefill_is_the_padded_hooked_prefill`` forces the pin off (whatever the engine would
  decide) and requires static's prompt to be the hooked prompt padded to the same rows, bit for bit, at
  all but at most two lengths, and within bf16 reduction-order noise (5e-2) at those two -- the same
  bar GatedDeltaNet passes. A recurrent op captured whole replays its capture-time state, which is a
  whole wrong forward and fails this by far more. Families measured to fail it are ``xfail(strict)``,
  so a later vLLM that fixes them shows up as an XPASS.
- ``test_pin_decision`` checks the engine's own decision on the family is the one measured.
- ``test_decode_only_prefill_is_the_unpadded_hooked_prefill`` is the control: with decode-only graphs
  the prompt runs eagerly and must be the unpadded hooked prompt bit for bit. A family that fails this
  is broken in capture, not in graphs.

Not here: Bamba (``BambaForCausalLM``), Jamba, Mamba and FalconMamba, which vLLM 0.35 no longer serves
(removed in 0.23 and 0.34; Bamba falls back to the Transformers backend, which refuses its Mamba
layers), and Jamba-sized checkpoints, which need more than one 32 GB card.

    pytest tests/test_hybrid_static_gpu.py -v -s            # every family
    pytest tests/test_hybrid_static_gpu.py -v -s -k lfm2    # one
"""

from __future__ import annotations

import asyncio
import gc
from dataclasses import dataclass, field

import pytest
import torch
from harness import require_vllm

require_vllm()

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="the vLLM backend initializes on CUDA"),
]


@dataclass(frozen=True)
class Family:
    name: str
    model: str
    #: Layer 0, a recurrent layer, a softmax layer (where there is one) and the last.
    layers: tuple[int, ...]
    #: What the unpinned run measured (RTX 5090, vLLM 0.35): True passes the bar above, False fails it
    #: (xfail), None unmeasured.
    unpinned_ok: bool | None
    gpu_memory_utilization: float = 0.3
    load: dict = field(default_factory=dict)
    #: Multi-GB weights that leave a 24 GB card (the CI L4) no room for the static buffers: run with
    #: ``-m xl`` on a bigger card.
    xl: bool = False


FAMILIES = [
    # short_conv: 10 conv to 6 softmax, CCACCACCACACACAC.
    Family("lfm2", "LiquidAI/LFM2-350M", (0, 2, 8, 15), unpinned_ok=True),
    # mamba_mixer2 in parallel with softmax attention on every layer (layer_types all `hybrid`).
    Family("falcon_h1", "tiiuae/Falcon-H1-0.5B-Base", (0, 12, 24, 35), unpinned_ok=True),
    # mamba_mixer2 / MLP / softmax blocks; 11 and 12 are Mamba and softmax.
    Family(
        "nemotron_h",
        "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
        (0, 11, 12, 41),
        unpinned_ok=True,
        gpu_memory_utilization=0.75,
        xl=True,
    ),
    # GraniteMoeHybrid: Bamba's mixer, softmax at 10, 13, 17, 27.
    Family("granite_h", "ibm-granite/granite-4.0-h-350m", (0, 10, 20, 31), unpinned_ok=True),
    # OLMo's own GatedDeltaNet with softmax every fourth layer.
    Family(
        "olmo_hybrid", "allenai/Olmo-Hybrid-7B", (0, 3, 18, 31), unpinned_ok=True, gpu_memory_utilization=0.75, xl=True
    ),
]

TEXT = (
    "The lighthouse keeper climbed the stairs at dusk, lit the lamp, and wrote in the log that the sea "
    "had been calm all day, though a strange signal had come in from the north just after noon. "
) * 12
LENGTHS = [1, 5, 17, 33, 64, 256, 300]
GRAPH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def _load(family: Family) -> dict:
    return {"max_model_len": 1024, "gpu_memory_utilization": family.gpu_memory_utilization, **family.load}


def _free(model) -> None:  # noqa: ANN001
    model.shutdown()
    gc.collect()
    torch.cuda.empty_cache()


def _points(family: Family):  # noqa: ANN202
    from interp_engine.address import Address

    return [Address("resid_post", layer) for layer in family.layers]


def _cpu(rows: dict) -> dict:
    return {a: t.float().cpu() for a, t in rows.items()}


def _pad_to(n: int) -> int | None:
    return next((size for size in GRAPH_SIZES if size >= n), None)


@pytest.fixture(
    scope="module",
    params=[pytest.param(f, id=f.name, marks=[pytest.mark.xl] if f.xl else []) for f in FAMILIES],
)
def family(request) -> Family:  # noqa: ANN001
    return request.param


@pytest.fixture(scope="module")
def prompts(family: Family) -> list[list[int]]:
    from transformers import AutoTokenizer

    ids = AutoTokenizer.from_pretrained(family.model)(TEXT, add_special_tokens=False)["input_ids"]
    assert len(ids) >= max(LENGTHS)
    return [ids[:n] for n in LENGTHS]


@pytest.fixture(scope="module")
def hooked(family: Family, prompts) -> dict:  # noqa: ANN001
    """Per length: the prompt alone, the prompt padded with a filler to its graph size, and decode."""
    from interp_engine import load_model
    from interp_engine.sync import sync_model

    points = _points(family)
    model = sync_model(load_model(family.model, backend="vllm", enforce_eager=True, **_load(family)))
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

                # One step only if the scheduler takes both together; retry until the filler changes
                # the prompt's rows (it does not at every length, so give up after 8).
                for _ in range(8):
                    padded = _cpu(model.runner.run(both(), what="padded capture"))
                    if any(not torch.equal(padded[a], alone[a]) for a in points):
                        break
            done, rows = model.capture_generation(tokens, points, max_tokens=4, temperature=0.0)
            out[len(tokens)] = (alone, padded, _cpu(rows), list(done.token_ids))
    finally:
        _free(model)
    return out


def _static(family: Family, cudagraph_mode: str | None = None):  # noqa: ANN202
    from interp_engine import load_model
    from interp_engine.sync import sync_model

    compilation: dict = {"cudagraph_capture_sizes": GRAPH_SIZES}
    if cudagraph_mode:
        compilation["cudagraph_mode"] = cudagraph_mode
    return sync_model(
        load_model(
            family.model,
            backend="vllm-static",
            static_points=_points(family),
            static_writes=[],
            extra_vllm_kwargs={"compilation_config": compilation},
            **_load(family),
        )
    )


def _mode(model) -> str:  # noqa: ANN001
    return str(model.model._engine_kwargs["compilation_config"].get("cudagraph_mode"))


def _rel(h: torch.Tensor, s: torch.Tensor) -> float:
    return ((h - s).norm() / h.norm()).item() if h.norm() > 0 else (h - s).norm().item()


def _measure(family: Family, hooked: dict, prompts, model, which: int) -> tuple[dict, dict, dict]:  # noqa: ANN001
    """Per (length, layer): prefill rel gap (0.0 = bit for bit), prefill max abs diff, generation rel gap.

    ``which`` 0 compares to the unpadded hooked prompt; 1 to the padded one, or the unpadded one where
    vLLM ran the step without a graph (whichever is closer)."""
    points = _points(family)
    gaps: dict = {}
    absd: dict = {}
    gen: dict = {}
    flips: dict = {}
    for tokens in prompts:
        ref = hooked[len(tokens)]
        got = _cpu(model.capture(tokens, points))
        refs = [ref[which]] if which == 0 else [ref[1], ref[0]]
        best = min(refs, key=lambda r: sum(_rel(r[a], got[a].reshape(r[a].shape)) for a in points))
        for a in points:
            h, s = best[a], got[a].reshape(best[a].shape)
            gaps[(len(tokens), a.layer)] = 0.0 if torch.equal(h, s) else _rel(h, s)
            absd[(len(tokens), a.layer)] = (h - s).abs().max().item()
        done, rows = model.capture_generation(tokens, points, max_tokens=4, temperature=0.0)
        rows = _cpu(rows)
        # Rows fed the same tokens: the prompt, and each decode step up to the first greedy token that
        # differs (a bf16 near-tie can flip one; after it the two runs read different inputs).
        ids = list(done.token_ids)
        same = next((j for j, (x, y) in enumerate(zip(ids, ref[3])) if x != y), len(ids))
        if same < len(ids):
            flips[len(tokens)] = (ref[3], ids)
        for a in points:
            h = ref[2][a]
            s = rows[a].reshape(h.shape)
            keep = len(tokens) + same
            gen[(len(tokens), a.layer)] = _rel(h[:keep], s[:keep])
    print(f"\n[{family.name}] mode={_mode(model)}")
    for title, table in (("prefill rel gap", gaps), ("prefill max abs", absd), ("generation rel gap", gen)):
        print(f"  {title}, static vs hooked, by (length, layer):")
        for n in LENGTHS:
            print(f"    {n:4d}: " + "  ".join(f"L{layer} {table[(n, layer)]:.1e}" for layer in family.layers))
    for n, (h, s) in flips.items():
        print(f"  greedy tokens differ at length {n}: hooked {h}, static {s} (generation gap on the rows before)")
    return gaps, absd, gen


def test_unpinned_prefill_is_the_padded_hooked_prefill(family: Family, hooked, prompts, monkeypatch, request) -> None:  # noqa: ANN001
    import interp_engine.vllm_backend as backend

    if family.unpinned_ok is False:
        request.applymarker(pytest.mark.xfail(strict=True, reason="measured wrong without the decode-only pin"))
    monkeypatch.setattr(backend, "decode_only_graphs_reason", lambda *args, **kwargs: None)
    model = _static(family)
    try:
        assert "FULL_DECODE_ONLY" not in _mode(model)
        gaps, absd, gen = _measure(family, hooked, prompts, model, which=1)
    finally:
        _free(model)
    exact = [n for n in LENGTHS if all(gaps[(n, layer)] == 0.0 for layer in family.layers)]
    worst = max(gaps.items(), key=lambda kv: kv[1])
    inexact = [n for n in LENGTHS if n not in exact]
    first = inexact[0] if inexact else None
    print(
        f"[{family.name}] bit for bit at {exact}; first inexact length {first}; worst rel {worst[1]:.2e} at "
        f"{worst[0]}; max abs {max(absd.values()):.3e}; worst generation rel {max(gen.values()):.2e}"
    )
    assert worst[1] <= 5e-2, f"prefill at (length, layer) {worst[0]}: static differs from hooked by {worst[1]:.2e}"
    assert len(exact) >= len(LENGTHS) - 2, f"bit for bit only at lengths {exact} of {LENGTHS}"
    assert max(gen.values()) < 5e-2, f"generation differs by {max(gen.values()):.2e}"


def test_pin_decision(family: Family) -> None:
    """The engine pins exactly the families measured wrong (or unmeasured) without the pin."""
    if family.unpinned_ok is None:
        pytest.skip("unmeasured")
    model = _static(family)
    try:
        pinned = "FULL_DECODE_ONLY" in _mode(model)
    finally:
        _free(model)
    assert pinned == (not family.unpinned_ok), f"{family.name}: mode {_mode(model)}"


def test_decode_only_prefill_is_the_unpadded_hooked_prefill(family: Family, hooked, prompts) -> None:  # noqa: ANN001
    model = _static(family, "FULL_DECODE_ONLY")
    try:
        assert "FULL_DECODE_ONLY" in _mode(model)
        gaps, _, gen = _measure(family, hooked, prompts, model, which=0)
    finally:
        _free(model)
    worst = max(gaps.items(), key=lambda kv: kv[1])
    assert worst[1] == 0.0, f"prefill at (length, layer) {worst[0]}: static differs from hooked by {worst[1]:.2e}"
    assert max(gen.values()) < 1e-2, f"generation differs by {max(gen.values()):.2e}"
