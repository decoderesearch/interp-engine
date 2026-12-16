"""A real SAE latent, loaded with ``load_sae``, fires where its meaning says and stays off elsewhere.

The arithmetic tests (``test_directions.py``, ``test_probes.py``) hold the sets to SAELens's formulas on
random weights. This one checks that the whole path, from a Hub checkpoint through the folded bias to
``project`` and the generation stream, gives a known feature its known behaviour. That catches what
arithmetic on random weights cannot: a wrong point, a transposed ``W_enc``, a dropped ``b_dec``.

The latent is gpt2-small res-jb layer 8, index 19692 (Joseph Bloom's residual SAEs, read at
``blocks.8.hook_resid_pre``). Neuronpedia explains it as mentions of the country "France" and puts its
maximum activation near 45 (https://www.neuronpedia.org/gpt2-small/8-res-jb/19692). Every res-jb latent
fires hugely on gpt2's BOS token, which is a property of the SAE, so position 0 is left out of the
control assertions.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from interp_engine import load_sae
from interp_engine.address import Address

pytestmark = pytest.mark.hub

REPO, FOLDER = "jbloom/GPT2-Small-SAEs-Reformatted", "blocks.8.hook_resid_pre"
FRANCE = 19692


@pytest.fixture(scope="module")
def sae(gpt2: Any) -> Any:
    return load_sae(REPO, FOLDER, model=gpt2)


def _france(model: Any, sae: Any, text: str) -> list[tuple[str, float]]:
    ids = model.to_tokens(text)[0].tolist()
    (values,) = asyncio.run(model.project(ids, [sae]))
    assert tuple(values.shape) == (len(ids), 24576)
    return [(model.to_string([t]), float(v)) for t, v in zip(ids, values[:, FRANCE], strict=True)]


def test_the_sae_loads_at_its_hooks_point(sae: Any) -> None:
    assert sae.point == Address("resid_pre", 8)
    assert tuple(sae.vectors.shape) == (24576, 768) and sae.nonlinearity == "relu"


@pytest.mark.parametrize(
    ("text", "token"),
    [
        ("I spent last summer travelling around France.", " France"),
        ("The French government announced new rules.", " French"),
    ],
)
def test_the_france_latent_fires_on_france(gpt2: Any, sae: Any, text: str, token: str) -> None:
    acts = _france(gpt2, sae, text)[1:]
    top = max(acts, key=lambda a: a[1])
    assert top[0] == token and top[1] > 25, acts
    assert all(v < 5 for t, v in acts if t != token), acts


@pytest.mark.parametrize(
    "text", ["I spent last summer travelling around Japan.", "We had pasta for dinner on Tuesday."]
)
def test_the_france_latent_stays_off_elsewhere(gpt2: Any, sae: Any, text: str) -> None:
    acts = _france(gpt2, sae, text)[1:]
    assert all(v < 1 for _, v in acts), acts


def _stream(model: Any, sae: Any, text: str) -> list[Any]:
    ids = model.to_tokens(text)[0].tolist()

    async def run() -> list[Any]:
        return [s async for s in model.project_generation_stream(ids, [sae], max_tokens=6, temperature=0.0)]

    return [s for s in asyncio.run(run()) if s.is_generated]


def test_the_stream_lights_up_when_the_model_generates_france(gpt2: Any, sae: Any) -> None:
    # gpt2 completes this greedily with " France", and the latent reads that token once it is fed back.
    generated = _stream(gpt2, sae, "Paris is the capital of")
    acts = [(gpt2.to_string([s.token_id]), float(s.values[0][FRANCE])) for s in generated]
    assert acts[0][0] == " France" and acts[0][1] > 25, acts
    assert all(v < 5 for _, v in acts[1:]), acts


def test_the_stream_stays_off_when_it_does_not(gpt2: Any, sae: Any) -> None:
    generated = _stream(gpt2, sae, "He moved from Germany to")
    acts = [(gpt2.to_string([s.token_id]), float(s.values[0][FRANCE])) for s in generated]
    assert " France" not in [t for t, _ in acts] and all(v < 1 for _, v in acts), acts
