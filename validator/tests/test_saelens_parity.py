"""interp-engine's SAE sets read what SAELens's own ``encode`` reads, on real SAEs and real activations.

One SAE per activation function the engine folds: a standard ReLU SAE on gpt2 (res-jb), a JumpReLU
Gemma Scope 2 SAE on gemma-3-270m (a sandwich-norm family, where the hook name's point is the one the
model has to resolve), and a TopK SAEBench SAE on pythia-70m. Each is loaded twice, through SAELens
(``from_saelens``) and from the Hub files without it (``load_sae``, where the files are SAELens's
format), and both are compared with ``sae.encode`` on the activation the engine captured at the set's
point.

This lives in the validator because sae-lens is a validator dependency and never an engine one. CI
installs the validator without sae-lens, so there this skips; run it where sae-lens is installed::

    uv run --with "sae-lens>=6" pytest validator/tests/test_saelens_parity.py   # from the repo root

It downloads the models and SAEs from the Hub, and gemma-3-270m is gated, so it needs HF_TOKEN.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

import pytest
import torch

sae_lens = pytest.importorskip("sae_lens")

from interp_engine import from_saelens, load_model, load_sae  # noqa: E402

PROMPT = "The Eiffel Tower is in Paris, the capital of France. It was finished in 1889."

CASES = [
    # (model, release, sae_id, files to load_sae: (repo, folder) or None, activation)
    (
        "gpt2",
        "gpt2-small-res-jb",
        "blocks.8.hook_resid_pre",
        ("jbloom/GPT2-Small-SAEs-Reformatted", "blocks.8.hook_resid_pre"),
        "relu",
    ),
    ("google/gemma-3-270m", "gemma-scope-2-270m-pt-res", "layer_12_width_16k_l0_medium", None, "jumprelu"),
    (
        "EleutherAI/pythia-70m-deduped",
        "sae_bench_pythia70m_sweep_topk_ctx128_0730",
        "blocks.3.hook_resid_post__trainer_10",
        None,
        "topk",
    ),
]


def _saelens(release: str, sae_id: str) -> Any:
    loaded = sae_lens.SAE.from_pretrained(release=release, sae_id=sae_id, device="cpu")
    return loaded[0] if isinstance(loaded, tuple) else loaded


@pytest.mark.parametrize(("name", "release", "sae_id", "files", "activation"), CASES, ids=[c[-1] for c in CASES])
def test_the_engine_encodes_what_saelens_encodes(
    name: str, release: str, sae_id: str, files: tuple[str, str] | None, activation: str
) -> None:
    if name.startswith("google/") and not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
        pytest.skip(f"{name} is gated; set HF_TOKEN")
    model = load_model(name, device="cpu", dtype="float32", attn_implementation="eager")
    sae = _saelens(release, sae_id)
    ids = model.to_tokens(PROMPT)[0].tolist()

    sets = [from_saelens(sae, model=model)]
    if files is not None:
        sets.append(load_sae(*files, model=model))
    assert sets[0].nonlinearity == activation
    (rows,) = asyncio.run(model.capture(ids, [sets[0].point])).values()
    with torch.no_grad():
        want = sae.encode(rows.float())
    assert int((want > 0).sum()) > len(ids), "the prompt must light up some features"

    for got in asyncio.run(model.project(ids, sets)):
        assert tuple(got.shape) == tuple(want.shape)
        torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)
        assert torch.equal(got > 0, want > 0) or int(((got > 0) != (want > 0)).sum()) <= 2, (
            "the same features fire, up to a feature sitting on its threshold"
        )
