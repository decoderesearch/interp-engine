"""The hooked worker's ``rows=`` cut: exact indexing of a whole-prompt capture, refusing a short one."""

from __future__ import annotations

import pytest
import torch

from interp_engine.vllm_capture.requests import pick_prompt_rows


def test_the_cut_is_indexing_the_whole_capture() -> None:
    caps = {"resid_post.3": torch.randn(7, 5).bfloat16(), "attn_scores.1": torch.randn(7, 2, 7)}
    rows = [6, 0, 3, 6]
    got = pick_prompt_rows(caps, rows, 7)
    for key, tensor in caps.items():
        assert torch.equal(got[key], tensor[rows]), key
        assert got[key].dtype == tensor.dtype


def test_a_short_capture_is_refused_rather_than_cut() -> None:
    with pytest.raises(RuntimeError, match="prefix cache"):
        pick_prompt_rows({"resid_post.3": torch.randn(4, 5)}, [0, 3], 7)
