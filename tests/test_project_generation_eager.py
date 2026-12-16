"""Eager's ``project_generation_stream`` projects inside the cached decode loop, one step per token.

It must read what ``project_generation`` reads after the loop (the recapture every backend is checked
against): the same ids, and the same values at every prompt and generated position, plain and
steered, for points whose eager capture reshapes its rows (``value``, ``mlp_pre``). And it must yield
as it goes: position ``p`` is out before the forward that samples token ``p + 2`` runs.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
import torch

from interp_engine import DirectionSet, SteeringSpec, sae_encoder
from interp_engine.address import Address
from interp_engine.steer_specs import AddSpec, LayerSteeringSpec

WIDTH = 768
MID = Address("resid_post", 6)
NEW = 6


def _sets() -> list[DirectionSet]:
    g = torch.Generator().manual_seed(0)
    W, b_enc, b_dec = (
        torch.randn(WIDTH, 64, generator=g) / 8,
        torch.randn(64, generator=g),
        torch.randn(WIDTH, generator=g),
    )
    return [
        DirectionSet(point=Address("resid_post", 11), vectors=torch.randn(1, WIDTH, generator=g)),
        sae_encoder(MID, W, b_enc, b_dec=b_dec),
        sae_encoder(MID, W, b_enc, b_dec=b_dec, threshold=torch.rand(64, generator=g) * 4),
        sae_encoder(MID, W, b_enc, b_dec=b_dec, k=5),
        DirectionSet(point=Address("value", 2), vectors=torch.randn(3, WIDTH, generator=g)),
        DirectionSet(point=Address("mlp_pre", 4), vectors=torch.randn(2, 4 * WIDTH, generator=g)),
    ]


def _steering() -> SteeringSpec:
    v = torch.randn(WIDTH, generator=torch.Generator().manual_seed(1))
    return SteeringSpec(
        layers={3: LayerSteeringSpec(operations=[AddSpec(vector=v * 8.0, scale=1.0)])}, point="resid_post"
    )


def _stream(model: Any, ids: list[int], sets: list[DirectionSet], spec: Any) -> list:
    async def run() -> list:
        gen = model.project_generation_stream(ids, sets, max_tokens=NEW, temperature=0.0, steering_spec=spec)
        return [s async for s in gen]

    return asyncio.run(run())


@pytest.mark.parametrize("steered", [False, True], ids=["plain", "steered"])
def test_the_stream_reads_what_the_read_after_reads(gpt2: Any, prompt: str, steered: bool) -> None:
    ids = gpt2.to_tokens(prompt)[0].tolist()
    sets, spec = _sets(), _steering() if steered else None
    reference = asyncio.run(gpt2.project_generation(ids, sets, max_tokens=NEW, temperature=0.0, steering_spec=spec))
    steps = _stream(gpt2, ids, sets, spec)

    assert len(reference.token_ids) == NEW
    assert [s.position for s in steps] == list(range(len(ids) + NEW - 1))
    assert [s.token_id for s in steps] == ids + reference.token_ids[:-1]
    assert [s.next_token_id for s in steps] == ids[1:] + reference.token_ids
    assert [s.is_generated for s in steps] == [p >= len(ids) for p in range(len(steps))]
    for i, want in enumerate(reference.values):
        got = torch.stack([s.values[i] for s in steps])
        assert got.device.type == "cpu" and got.dtype == torch.float32
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4, msg=f"set {i} at {sets[i].point}")


def test_steering_moves_the_streamed_values(gpt2: Any, prompt: str) -> None:
    ids = gpt2.to_tokens(prompt)[0].tolist()
    sets = _sets()[:1]
    plain, steered = _stream(gpt2, ids, sets, None), _stream(gpt2, ids, sets, _steering())
    assert not torch.allclose(plain[-1].values[0], steered[-1].values[0]), "the spec must reach the loop"


def test_each_position_goes_out_before_the_next_forward(gpt2: Any, prompt: str) -> None:
    ids = gpt2.to_tokens(prompt)[0].tolist()
    forwards: list[int] = []
    handle = gpt2.hf_model.register_forward_pre_hook(lambda *_: forwards.append(1))

    async def run() -> list[tuple[int, int]]:
        seen = []
        gen = gpt2.project_generation_stream(ids, _sets()[:1], max_tokens=NEW, temperature=0.0)
        async for step in gen:
            seen.append((step.position, len(forwards)))
        return seen

    try:
        seen = asyncio.run(run())
    finally:
        handle.remove()
    n = len(ids)
    # The prefill's forward gives every prompt position; each decode forward gives one more.
    assert all(f == 1 for p, f in seen if p < n)
    assert [f for p, f in seen if p >= n] == list(range(2, NEW + 1))
