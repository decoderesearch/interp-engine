"""``project_top`` on a real vLLM engine, hooked and static, against selecting on this side.

The worker projects its rows and keeps each row's ``top_n`` largest values, so only those values and
their ids cross. They must be what capturing the rows, projecting them here and taking ``topk``
gives -- in bf16, the dtype a dashboard runs in. Selection is compared tie-tolerantly: the values,
in order, must agree, and the ids the worker chose must carry those values in the reference.

Two vLLM engines cannot share this process (static sets ``VLLM_USE_BREAKABLE_CUDAGRAPH``
process-wide), so hooked runs first and shuts down before static loads.
"""

from __future__ import annotations

import asyncio
import gc

import pytest
import torch
from harness import require_vllm

from interp_engine import DirectionSet, load_sae, sae_encoder
from interp_engine.address import Address
from interp_engine.directions import apply_set, top_of

require_vllm()

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="the vLLM backend initializes on CUDA"),
]

MODEL = "openai-community/gpt2"
PROMPT = "Paris is the capital of France, and Berlin is the capital of Germany. The"
MID = Address("resid_pre", 8)
LAST = Address("resid_post", 11)
WIDTH = 768
TOP = 16
# gpt2-small res-jb layer 8, d_sae 24576, ReLU: the SAE tests/test_probe_semantics.py reads.
SAE = ("jbloom/GPT2-Small-SAEs-Reformatted", "blocks.8.hook_resid_pre")


def _sets(model) -> list[DirectionSet]:
    g = torch.Generator().manual_seed(0)
    W, b_enc = torch.randn(WIDTH, 512, generator=g) / 8, torch.randn(512, generator=g)
    return [
        load_sae(*SAE, model=model),
        sae_encoder(MID, W, b_enc, threshold=torch.rand(512, generator=g) * 2),
        sae_encoder(LAST, W, b_enc, k=8),
        DirectionSet(point=LAST, vectors=torch.randn(1, WIDTH, generator=g)),  # k = 1 < top_n
    ]


def _picked(n: int) -> list[int]:
    return [n - 1, 0, 3, n - 1]


async def _run(model, ids: list[int]) -> dict:
    sets = _sets(model)
    caps = await model.capture(ids, [MID, LAST])
    reference = [apply_set(caps[s.point].float(), s) for s in sets]
    got = await model.project_top(ids, sets, top_n=TOP)
    rows = await model.capture(ids, [MID, LAST], rows=_picked(len(ids)))
    return {"reference": reference, "got": got, "caps": caps, "rows": rows}


@pytest.fixture(scope="module")
def runs():
    from transformers import AutoTokenizer

    from interp_engine import load_model

    ids = list(AutoTokenizer.from_pretrained(MODEL)(PROMPT)["input_ids"])
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    load_kw = {"dtype": "bfloat16", "max_model_len": 512, "gpu_memory_utilization": 0.2}
    try:
        results = {}
        hooked = load_model(MODEL, backend="vllm", **load_kw)
        loop.run_until_complete(hooked.warmup())
        results["vllm"] = loop.run_until_complete(_run(hooked, ids))
        loop.run_until_complete(hooked.shutdown())
        hooked = None
        gc.collect()
        torch.cuda.empty_cache()
        static = load_model(MODEL, backend="vllm-static", static_points=[MID, LAST], **load_kw)
        loop.run_until_complete(static.warmup())
        results["vllm-static"] = loop.run_until_complete(_run(static, ids))
        loop.run_until_complete(static.shutdown())
        yield results, len(ids)
    finally:
        asyncio.set_event_loop(None)
        loop.close()


@pytest.mark.parametrize("backend", ["vllm", "vllm-static"])
def test_the_worker_top_n_is_the_top_n_of_the_projected_capture(runs, backend: str) -> None:
    results, n_prompt = runs
    r = results[backend]
    for i, (got, dense) in enumerate(zip(r["got"], r["reference"], strict=True)):
        width = min(TOP, int(dense.shape[1]))
        assert tuple(got.ids.shape) == tuple(got.values.shape) == (n_prompt, width), i
        assert got.ids.dtype == torch.int64 and got.values.dtype == torch.float32, i
        _, want = top_of(dense, TOP)
        # bf16 rows, fp32 projection on two devices: the values agree to bf16 rounding of the rows.
        scale = float(dense.abs().max())
        torch.testing.assert_close(got.values, want, rtol=1e-2, atol=1e-2 * scale)
        # The ids chosen carry those values in the reference: equal up to a near-tie swap.
        torch.testing.assert_close(dense.gather(-1, got.ids), got.values, rtol=1e-2, atol=1e-2 * scale)
        assert (got.values[:, :-1] >= got.values[:, 1:]).all(), "largest first"


def test_the_sae_reads_something_and_the_engines_agree(runs) -> None:
    """Not a vacuous all-zero read: the SAE fires on every row, and hooked and static pick alike."""
    results, _ = runs
    hooked, static = results["vllm"]["got"][0], results["vllm-static"]["got"][0]
    assert (hooked.values[:, 0] > 0).all()
    agree = (hooked.ids[:, :4] == static.ids[:, :4]).float().mean()
    assert agree > 0.9, agree


@pytest.mark.parametrize("backend", ["vllm", "vllm-static"])
def test_capture_rows_are_the_whole_captures_rows_bit_for_bit(runs, backend: str) -> None:
    """``rows=`` is cut on the worker (hooked and static alike) and must equal indexing the whole capture."""
    results, n_prompt = runs
    r = results[backend]
    for p in (MID, LAST):
        assert torch.equal(r["rows"][p], r["caps"][p][_picked(n_prompt)]), p
