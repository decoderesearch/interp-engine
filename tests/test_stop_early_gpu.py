"""``capture(stop_early=True)`` on CUDA/bf16: the same tensors as the full pass, bit for bit.

The CPU tests (test_stop_early.py) cover the mechanics in fp32. This checks the configuration the
dashboards run, bf16 on a GPU with a padded batch, where a kernel that chose its path from the
whole pass (it should not) would show up as a rounding difference.

    pytest tests/test_stop_early_gpu.py -v
"""

from __future__ import annotations

import pytest
import torch

from interp_engine import capture, load_model, sync_model

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
]

MODELS = ["openai-community/gpt2", "Qwen/Qwen2.5-0.5B"]


@pytest.mark.parametrize("hf_id", MODELS)
def test_stop_early_is_the_full_pass_bit_for_bit_on_cuda(hf_id: str) -> None:
    model = load_model(hf_id, backend="eager", device="cuda", dtype="bfloat16")
    sync_model(model).warmup()
    try:
        n = model.n_layers
        points = [("resid_pre", 1), ("mlp_act", n // 2), ("attn_out", n // 2), ("resid_post", n // 2 + 1)]
        torch.manual_seed(0)
        tokens = torch.randint(100, 5000, (8, 128), device="cuda")
        mask = torch.ones_like(tokens)
        mask[:4, :37] = 0  # left padding on half the rows
        full = capture(model, tokens, points, attention_mask=mask)
        early = capture(model, tokens, points, attention_mask=mask, stop_early=True)
        assert early.output is None
        for p in points:
            assert torch.equal(full[p], early[p]), p
    finally:
        del model
        torch.cuda.empty_cache()
