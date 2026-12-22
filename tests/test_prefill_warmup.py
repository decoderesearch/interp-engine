"""The prefill-shape sweep warmup runs: which lengths, and when it is on."""

from __future__ import annotations

import pytest

from interp_engine.vllm_backend import PREFILL_WARMUP_ENV, prefill_warmup_lengths


def test_a_looped_trunk_sweeps_every_bucket_up_to_the_batch_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PREFILL_WARMUP_ENV, raising=False)
    lengths = prefill_warmup_lengths(looped=True, max_batched=8192, max_model_len=131072, graph_sizes=[1, 2, 512])
    assert lengths == [16, 17, 32, 33, 64, 65, 128, 129, 256, 257, 512, 513, 1024, 1025, 2048, 2049, 4096, 4097, 8192]


def test_it_is_off_by_default_on_an_ordinary_trunk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PREFILL_WARMUP_ENV, raising=False)
    assert prefill_warmup_lengths(looped=False, max_batched=8192, max_model_len=8192, graph_sizes=[512]) == []


def test_the_env_forces_it_either_way(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PREFILL_WARMUP_ENV, "1")
    assert prefill_warmup_lengths(looped=False, max_batched=100, max_model_len=0, graph_sizes=[]) == [
        16,
        17,
        32,
        33,
        64,
        65,
        100,
    ]
    monkeypatch.setenv(PREFILL_WARMUP_ENV, "0")
    assert prefill_warmup_lengths(looped=True, max_batched=8192, max_model_len=8192, graph_sizes=[512]) == []


def test_the_context_caps_the_sweep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PREFILL_WARMUP_ENV, raising=False)
    lengths = prefill_warmup_lengths(looped=True, max_batched=8192, max_model_len=600, graph_sizes=[512])
    # One short of the context: each warmup prompt generates a token, which must fit too.
    assert lengths == [16, 17, 32, 33, 64, 65, 128, 129, 256, 257, 512, 513, 599]


def test_a_batch_cap_at_the_context_leaves_room_for_the_token(monkeypatch: pytest.MonkeyPatch) -> None:
    # Inkling-2-Mini on the test pod: max_num_batched_tokens raised to 8192, max_model_len 4096. The
    # longest prompt was 4096 and vLLM refused it ("longer than the maximum model length of 4096").
    monkeypatch.delenv(PREFILL_WARMUP_ENV, raising=False)
    lengths = prefill_warmup_lengths(looped=True, max_batched=8192, max_model_len=4096, graph_sizes=[512])
    assert max(lengths) == 4095
    assert 4096 not in lengths
