"""``project_generation`` and its stream on a real vLLM engine, hooked and static, against capture.

The worker projects its own rows, so the values must be what projecting ``capture_generation``'s rows
on this side gives -- for every activation, over prompt and decode rows, and with the generation
steered. The stream must give the same values position by position, paired with the same ids.

Two vLLM engines cannot share this process (static sets ``VLLM_USE_BREAKABLE_CUDAGRAPH``
process-wide), so hooked runs first and shuts down before static loads.
"""

from __future__ import annotations

import asyncio
import gc

import pytest
import torch
from harness import require_vllm

from interp_engine import DirectionSet, SteeringSpec, load_sae, sae_encoder
from interp_engine.address import Address
from interp_engine.directions import apply_set
from interp_engine.steer_specs import AddSpec, LayerSteeringSpec

require_vllm()

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="the vLLM backend initializes on CUDA"),
]

MODEL = "openai-community/gpt2"
PROMPT = "The capital of France is Paris, and the capital of Germany is"
MID = Address("resid_post", 6)
LAST = Address("resid_post", 11)
NEW = 6
WIDTH = 768
# gpt2-small res-jb 8/19692, the "France" latent; see tests/test_probe_semantics.py.
FRANCE_SAE, FRANCE = ("jbloom/GPT2-Small-SAEs-Reformatted", "blocks.8.hook_resid_pre"), 19692


def _sets() -> list[DirectionSet]:
    g = torch.Generator().manual_seed(0)
    W, b_enc, b_dec = (
        torch.randn(WIDTH, 64, generator=g) / 8,
        torch.randn(64, generator=g),
        torch.randn(WIDTH, generator=g),
    )
    return [
        DirectionSet(point=LAST, vectors=torch.randn(1, WIDTH, generator=g)),
        sae_encoder(MID, W, b_enc, b_dec=b_dec),
        sae_encoder(MID, W, b_enc, b_dec=b_dec, threshold=torch.rand(64, generator=g) * 4),
        sae_encoder(MID, W, b_enc, b_dec=b_dec, k=5),
    ]


def _steering() -> SteeringSpec:
    v = torch.randn(WIDTH, generator=torch.Generator().manual_seed(1))
    return SteeringSpec(
        layers={3: LayerSteeringSpec(operations=[AddSpec(vector=v * 8.0, scale=1.0)])}, point="resid_post"
    )


async def _runs(model, ids: list[int]) -> dict:
    sets = _sets()
    out: dict = {}
    for name, spec in (("plain", None), ("steered", _steering())):
        comp, caps = await model.capture_generation(
            ids, [MID, LAST], max_tokens=NEW, temperature=0.0, steering_spec=spec
        )
        reference = [apply_set(caps[s.point].float(), s) for s in sets]
        got = await model.project_generation(ids, sets, max_tokens=NEW, temperature=0.0, steering_spec=spec)
        steps = [
            s
            async for s in model.project_generation_stream(
                ids, sets, max_tokens=NEW, temperature=0.0, steering_spec=spec
            )
        ]
        prompt = await model.project(ids, sets, steering_spec=spec)
        out[name] = {
            "ids": [int(t) for t in comp.token_ids],
            "reference": reference,
            "got": got,
            "steps": steps,
            "prompt": prompt,
        }
    return out


async def _france(model) -> list[tuple[int, float]]:
    """The France latent over gpt2's greedy completion of a prompt it finishes with " France"."""
    sae = load_sae(*FRANCE_SAE, model=model)
    ids = model.to_tokens("Paris is the capital of")[0].tolist()  # with BOS, as the SAE was trained
    steps = [s async for s in model.project_generation_stream(ids, [sae], max_tokens=NEW, temperature=0.0)]
    return [(s.token_id, float(s.values[0][FRANCE])) for s in steps if s.is_generated]


@pytest.fixture(scope="module")
def runs():
    from transformers import AutoTokenizer

    from interp_engine import load_model

    ids = list(AutoTokenizer.from_pretrained(MODEL)(PROMPT)["input_ids"])
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    load_kw = {"dtype": "float32", "max_model_len": 512, "gpu_memory_utilization": 0.2}
    try:
        results = {}
        hooked = load_model(MODEL, backend="vllm", **load_kw)
        loop.run_until_complete(hooked.warmup())
        results["vllm"] = loop.run_until_complete(_runs(hooked, ids))
        results["vllm"]["france"] = loop.run_until_complete(_france(hooked))
        loop.run_until_complete(hooked.shutdown())
        hooked = None
        gc.collect()
        torch.cuda.empty_cache()
        static = load_model(
            MODEL,
            backend="vllm-static",
            static_points=[MID, LAST, Address("resid_pre", 8)],
            static_writes=[Address("resid_post", 3)],
            **load_kw,
        )
        loop.run_until_complete(static.warmup())
        results["vllm-static"] = loop.run_until_complete(_runs(static, ids))
        results["vllm-static"]["france"] = loop.run_until_complete(_france(static))
        loop.run_until_complete(static.shutdown())
        yield results, len(ids)
    finally:
        asyncio.set_event_loop(None)
        loop.close()


def _close(a: torch.Tensor, b: torch.Tensor) -> None:
    torch.testing.assert_close(a.float(), b.float(), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("backend", ["vllm", "vllm-static"])
@pytest.mark.parametrize("which", ["plain", "steered"])
def test_the_worker_projection_is_the_projection_of_the_capture(runs, backend: str, which: str) -> None:
    results, n_prompt = runs
    r = results[backend][which]
    assert r["got"].token_ids == r["ids"]
    for i, (got, want) in enumerate(zip(r["got"].values, r["reference"], strict=True)):
        assert tuple(got.shape) == tuple(want.shape) == (n_prompt + NEW - 1, int(want.shape[1])), i
        _close(got, want)
    for got, want in zip(r["prompt"], r["reference"], strict=True):
        _close(got, want[:n_prompt])


@pytest.mark.parametrize("backend", ["vllm", "vllm-static"])
@pytest.mark.parametrize("which", ["plain", "steered"])
def test_the_stream_gives_the_same_values_one_position_at_a_time(runs, backend: str, which: str) -> None:
    results, n_prompt = runs
    r = results[backend][which]
    steps = r["steps"]
    assert [s.position for s in steps] == list(range(n_prompt + NEW - 1))
    assert [s.next_token_id for s in steps[n_prompt - 1 :]] == r["ids"]
    assert [s.is_generated for s in steps] == [p >= n_prompt for p in range(len(steps))]
    for i, values in enumerate(r["got"].values):
        _close(torch.stack([s.values[i] for s in steps]), values)


def test_steering_moved_the_reads(runs) -> None:
    results, _ = runs
    plain, steered = results["vllm"]["plain"]["got"].values[0], results["vllm"]["steered"]["got"].values[0]
    n = min(len(plain), len(steered))
    assert not torch.allclose(plain[:n], steered[:n], atol=1e-2), "the steer must reach the probe at resid_post.11"


@pytest.mark.parametrize("backend", ["vllm", "vllm-static"])
def test_the_france_latent_lights_up_on_the_generated_france(runs, backend: str) -> None:
    from transformers import AutoTokenizer

    acts = runs[0][backend]["france"]
    france = AutoTokenizer.from_pretrained(MODEL).encode(" France")
    assert acts[0][0] == france[0] and acts[0][1] > 25, acts
    assert all(v < 5 for _, v in acts[1:]), acts
