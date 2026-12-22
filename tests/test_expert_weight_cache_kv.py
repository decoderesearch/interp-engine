"""The decoded expert-weight cache waits for vLLM's KV cache to reach its final size."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from interp_engine.vllm_capture import expert_weights as ew


@pytest.fixture(autouse=True)
def _clean_checkpoint():
    saved = dict(ew._CHECKPOINT)
    ew._CHECKPOINT.clear()
    yield
    ew._CHECKPOINT.clear()
    ew._CHECKPOINT.update(saved)


def _worker(*, extensible: bool, blocks: int | None):
    calls = []
    worker = SimpleNamespace(
        cache_config=SimpleNamespace(num_gpu_blocks=blocks, enable_extensible_kv_cache=extensible),
    )

    def extend_kv_cache(num_blocks: int) -> None:
        calls.append(num_blocks)
        worker.cache_config.num_gpu_blocks = num_blocks

    worker.extend_kv_cache = extend_kv_cache
    return worker, calls


def test_no_kv_cache_yet_is_not_allocated() -> None:
    worker, _ = _worker(extensible=False, blocks=None)
    ew._CHECKPOINT.update(cache_config=worker.cache_config)
    assert not ew.kv_cache_allocated()


def test_a_fixed_kv_cache_counts_once_its_blocks_are_set() -> None:
    worker, _ = _worker(extensible=False, blocks=4888)
    ew._CHECKPOINT.update(cache_config=worker.cache_config)
    assert ew.kv_cache_allocated()


def test_an_extensible_kv_cache_counts_only_after_extend() -> None:
    # initialize_from_config sets a provisional count; warmup runs; extend_kv_cache sizes it. A cache
    # decided in between took ~30 GiB from Inkling-2-Mini's KV cache.
    worker, calls = _worker(extensible=True, blocks=2)
    ew._CHECKPOINT.update(cache_config=worker.cache_config, kv_extended=False)
    ew.watch_kv_extension(worker)
    assert not ew.kv_cache_allocated()
    worker.extend_kv_cache(20448)
    assert calls == [20448]
    assert ew.kv_cache_allocated()


def test_watching_twice_wraps_once() -> None:
    worker, calls = _worker(extensible=True, blocks=2)
    ew._CHECKPOINT.update(cache_config=worker.cache_config)
    ew.watch_kv_extension(worker)
    first = worker.extend_kv_cache
    ew.watch_kv_extension(worker)
    assert worker.extend_kv_cache is first
    worker.extend_kv_cache(8)
    assert calls == [8]


def test_a_worker_without_extend_is_left_alone() -> None:
    worker = SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks=8))
    ew.watch_kv_extension(worker)
    assert not hasattr(worker, "extend_kv_cache")
