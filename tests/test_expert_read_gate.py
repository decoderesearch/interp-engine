"""Static expert reads rebuild only while a registered capture asks for them."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from interp_engine.address import parse_address
from interp_engine.vllm_capture import static as st


def _site(point: str) -> st._Site:
    return st._Site(address=parse_address(point), shape=(4, 2))


def _worker(cap_points: dict[str, set[str]] | None):
    worker = SimpleNamespace()
    if cap_points is not None:
        state = st.StaticState()
        state.cap_points.update(cap_points)
        worker._ie_static = state
    return worker


@pytest.fixture(autouse=True)
def _gate_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(st.EXPERT_READ_GATE_ENV, raising=False)


def test_nothing_registered_skips_every_read() -> None:
    named = {"expert_act": _site("expert_act.24"), "expert_indices": _site("expert_indices.24")}
    assert st._gated_reads(named, _worker({})) is None


def test_a_capture_of_another_point_skips_this_visit() -> None:
    # A lens or SAE capture registers resid/mlp_in reads; the experts at 24 stay idle.
    named = {"expert_act": _site("expert_act.24")}
    assert st._gated_reads(named, _worker({"r1": {"mlp_in.24", "resid_post.47"}})) is None


def test_only_the_named_points_are_rebuilt() -> None:
    act, idx = _site("expert_act.24"), _site("expert_indices.24")
    live = st._gated_reads({"expert_act": act, "expert_indices": idx}, _worker({"r1": {"expert_indices.24"}}))
    assert live == {"expert_indices": idx}


def test_any_registered_request_turns_it_on() -> None:
    act = _site("expert_act.36")
    worker = _worker({"r1": {"mlp_in.24"}, "r2": {"expert_act.36"}})
    assert st._gated_reads({"expert_act": act}, worker) == {"expert_act": act}


def test_the_env_switch_rebuilds_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(st.EXPERT_READ_GATE_ENV, "0")
    named = {"expert_act": _site("expert_act.24")}
    assert st._gated_reads(named, _worker({})) == named


def test_no_worker_or_no_state_rebuilds_everything() -> None:
    named = {"expert_act": _site("expert_act.24")}
    assert st._gated_reads(named, None) == named
    assert st._gated_reads(named, _worker(None)) == named
