"""``project``: the direction-set arithmetic, its refusals, and the vLLM worker's half, on the CPU.

The vLLM path projects on the worker, so what crosses ``collective_rpc`` is ``[n, k]`` and not
``[n, d_model]``. These tests hold the worker function and the client's decode to the same
arithmetic that eager runs after a capture.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
import torch

from interp_engine import directions
from interp_engine.address import Address, format_address
from interp_engine.api import DirectionSet
from interp_engine.residual_basis import ResidualBasis
from interp_engine.vllm_backend import VLLMModel
from interp_engine.vllm_capture import project as worker_project
from interp_engine.vllm_capture._payload import decode_tensor_payload, encode_tensor_payload

D = 6
N = 5


def _rows(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def _encoder(k: int = 4) -> DirectionSet:
    return DirectionSet(Address("resid_post", 3), _rows(k, D, seed=1), bias=_rows(k, seed=2), nonlinearity="relu")


# --- arithmetic -----------------------------------------------------------------------------------
def test_a_probe_is_the_dot_product_with_its_direction() -> None:
    rows, v = _rows(N, D), _rows(1, D, seed=1)
    got = directions.apply_directions(rows, v)
    assert got.shape == (N, 1) and got.dtype == torch.float32
    torch.testing.assert_close(got[:, 0], rows @ v[0])


def test_an_encoder_adds_its_bias_then_applies_its_relu() -> None:
    rows, s = _rows(N, D), _encoder()
    got = directions.apply_directions(rows, s.vectors, s.bias, s.nonlinearity)
    torch.testing.assert_close(got, torch.relu(rows @ s.vectors.T + s.bias))
    assert (got == 0).any(), "the seed must exercise the ReLU"


def test_jumprelu_is_saelens_relu_times_the_threshold_mask() -> None:
    rows, v, b = _rows(N, D), _rows(64, D, seed=1), _rows(64, seed=2)
    threshold = _rows(64, seed=3) * 3
    got = directions.apply_directions(rows, v, b, "jumprelu", threshold=threshold)
    pre = rows @ v.T + b
    torch.testing.assert_close(got, torch.relu(pre) * (pre > threshold).float())
    assert ((pre > 0) & (pre <= threshold)).any(), "the seed must exercise the threshold"
    assert ((pre < 0) & (pre > threshold)).any(), "and a negative threshold, where the relu still zeroes"


def test_topk_keeps_the_k_largest_pre_activations_through_a_relu() -> None:
    rows, v, b = _rows(N, D), _rows(8, D, seed=1), _rows(8, seed=2)
    got = directions.apply_directions(rows, v, b, "topk", k_active=3)
    pre = rows @ v.T + b
    top = pre.topk(3, dim=-1)
    want = torch.zeros_like(pre).scatter(-1, top.indices, top.values.relu())
    torch.testing.assert_close(got, want)
    assert ((got != 0).sum(-1) <= 3).all()


def test_topk_projects_a_stream_stack_per_row() -> None:
    rows, v = _rows(N, 3, D), _rows(8, D, seed=1)
    got = directions.apply_directions(rows, v, None, "topk", k_active=2)
    torch.testing.assert_close(got[:, 1], directions.apply_directions(rows[:, 1], v, None, "topk", k_active=2))


def test_an_activation_missing_its_parameter_is_refused_where_it_runs() -> None:
    with pytest.raises(ValueError, match="threshold"):
        directions.apply_directions(_rows(N, D), _rows(2, D), nonlinearity="jumprelu")
    with pytest.raises(ValueError, match="k_active"):
        directions.apply_directions(_rows(N, D), _rows(2, D), nonlinearity="topk")


def test_low_precision_rows_are_projected_in_float32() -> None:
    rows, v = _rows(N, D).to(torch.bfloat16), _rows(2, D, seed=1)
    got = directions.apply_directions(rows, v)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, rows.float() @ v.T)


def test_a_stream_stack_is_projected_per_stream() -> None:
    rows, v = _rows(N, 3, D), _rows(2, D, seed=1)
    got = directions.apply_directions(rows, v)
    assert got.shape == (N, 3, 2)
    torch.testing.assert_close(got[:, 1], rows[:, 1] @ v.T)


def test_directions_of_the_wrong_width_are_refused() -> None:
    with pytest.raises(ValueError, match="basis of its point"):
        directions.apply_directions(_rows(N, D), _rows(1, D + 1))


# --- refusals before a forward ------------------------------------------------------------------
@pytest.mark.parametrize(
    ("s", "match"),
    [
        (DirectionSet("resid_post.3", _rows(D)), r"\[k, width\]"),
        (DirectionSet("resid_post.3", _rows(0, D)), r"k >= 1"),
        (DirectionSet("resid_post.3", _rows(2, D), bias=_rows(3)), r"bias must be \[2\]"),
        (DirectionSet("resid_post.3", _rows(2, D), nonlinearity="gelu"), "nonlinearity"),
        (DirectionSet("resid_post.3", _rows(2, D), nonlinearity="jumprelu"), "threshold goes with"),
        (DirectionSet("resid_post.3", _rows(2, D), threshold=_rows(2)), "threshold goes with"),
        (
            DirectionSet("resid_post.3", _rows(2, D), nonlinearity="jumprelu", threshold=_rows(3)),
            r"threshold must be \[2\]",
        ),
        (DirectionSet("resid_post.3", _rows(2, D), nonlinearity="topk"), "k_active goes with"),
        (DirectionSet("resid_post.3", _rows(2, D), k_active=1), "k_active goes with"),
        (DirectionSet("resid_post.3", _rows(2, D), nonlinearity="topk", k_active=3), r"k_active must be in \[1, 2\]"),
    ],
)
def test_a_malformed_set_is_refused(s: DirectionSet, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        directions.check_directions([s])


def test_no_sets_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one"):
        directions.check_directions([])


def test_a_point_given_as_text_resolves_to_its_address() -> None:
    assert directions.check_directions([DirectionSet("resid_post.3", _rows(1, D))]) == [Address("resid_post", 3)]


# --- local backends: one capture, then the projection -------------------------------------------
class _Capturing:
    def __init__(self) -> None:
        self.calls: list[list[Address]] = []
        self.rows = {Address("resid_post", 3): _rows(N, D), Address("mlp_out", 1): _rows(N, D, seed=5)}

    async def capture(self, ids: Any, points: list[Address], *, steering_spec: Any = None) -> dict:
        self.calls.append(points)
        return {p: self.rows[p] for p in points}


def test_sets_at_one_point_share_one_capture_and_keep_their_order() -> None:
    model = _Capturing()
    probe = DirectionSet(Address("mlp_out", 1), _rows(1, D, seed=3))
    sets = [_encoder(), probe, _encoder(2)]
    got = asyncio.run(directions.project_by_capture(model, [1, 2, 3, 4, 5], sets))
    assert model.calls == [[Address("resid_post", 3), Address("mlp_out", 1)]]
    assert [tuple(t.shape) for t in got] == [(N, 4), (N, 1), (N, 2)]
    torch.testing.assert_close(got[1], model.rows[Address("mlp_out", 1)] @ probe.vectors.T)


# --- the vLLM worker's half ---------------------------------------------------------------------
@pytest.mark.parametrize("static", [False, True])
def test_the_worker_projects_its_own_rows_and_sends_only_the_values(
    monkeypatch: pytest.MonkeyPatch, static: bool
) -> None:
    rows = {"resid_post.3": _rows(N, D)}
    used: list[str] = []

    def collect(kind: str) -> Any:
        def read(worker: object, req_id: str) -> dict[str, torch.Tensor]:
            used.append(kind)
            return rows

        return read

    monkeypatch.setattr(worker_project, "collect_request_rows", collect("request"))
    monkeypatch.setattr(worker_project, "collect_static_rows", collect("static"))
    s = _encoder()
    wire = [directions.to_wire(s), directions.to_wire(DirectionSet("mlp_out.1", _rows(1, D)))]
    out = worker_project.worker_collect_projected(object(), "rid", wire, static)
    assert used == ["static" if static else "request"]
    assert set(out) == {"0"}, "a point with no rows is left out, for the caller to name"
    torch.testing.assert_close(
        decode_tensor_payload(out["0"]), directions.apply_directions(rows["resid_post.3"], s.vectors, s.bias, "relu")
    )


@pytest.mark.parametrize(
    "s",
    [
        DirectionSet(
            "resid_post.3",
            _rows(4, D, seed=1),
            bias=_rows(4, seed=2),
            nonlinearity="jumprelu",
            threshold=_rows(4, seed=3),
        ),
        DirectionSet("resid_post.3", _rows(4, D, seed=1), nonlinearity="topk", k_active=2),
    ],
)
def test_every_field_survives_the_wire(s: DirectionSet) -> None:
    back = directions.from_wire(directions.to_wire(s))
    rows = _rows(N, D)
    assert (back.nonlinearity, back.k_active) == (s.nonlinearity, s.k_active)
    torch.testing.assert_close(directions.apply_set(rows, back), directions.apply_set(rows, s))


@pytest.mark.parametrize("static", [False, True])
def test_a_generation_registers_its_sets_once_and_drains_values(monkeypatch: pytest.MonkeyPatch, static: bool) -> None:
    """The streaming RPCs: sets held on the worker, each drain projects only what is new."""
    chunks = [{"resid_post.3": _rows(3, D)}, {}, {"resid_post.3": _rows(1, D, seed=7)}]
    tail = {"resid_post.3": _rows(1, D, seed=8)}
    monkeypatch.setattr(
        worker_project, "drain_static_rows" if static else "drain_request_rows", lambda w, r: chunks.pop(0)
    )
    monkeypatch.setattr(worker_project, "collect_static_rows" if static else "collect_request_rows", lambda w, r: tail)
    worker = type("W", (), {})()
    s = _encoder()
    worker_project.worker_register_projection(worker, "rid", [directions.to_wire(s)])
    got = [worker_project.worker_drain_projected(worker, "rid", static) for _ in range(3)]
    assert [set(g) for g in got] == [{"0"}, set(), {"0"}]
    assert tuple(decode_tensor_payload(got[0]["0"]).shape) == (3, 4)
    last = worker_project.worker_collect_projected(worker, "rid", None, static)
    torch.testing.assert_close(decode_tensor_payload(last["0"]), directions.apply_set(tail["resid_post.3"], s))
    with pytest.raises(RuntimeError, match="register_projection"):
        worker_project.worker_drain_projected(worker, "rid", static)
    worker_project.worker_release_projection(worker, "rid")  # idempotent once collected


# --- steps: rows and ids paired per position ----------------------------------------------------
def test_steps_wait_for_both_the_rows_and_the_next_token() -> None:
    prompt = [10, 11, 12]
    pairer = directions.StepPairer(prompt, 2)
    a, b = _rows(6, 2), _rows(6, 1, seed=1)
    assert [s.position for s in pairer.add({0: a[:3], 1: b[:3]}, [])] == [0, 1]
    # Position 2's next token is the first generated one.
    first = pairer.add({}, [20])
    assert [(s.position, s.token_id, s.next_token_id, s.is_generated) for s in first] == [(2, 12, 20, False)]
    # One set's rows can land before the other's.
    assert pairer.add({0: a[3:5]}, [20, 21, 22]) == []
    steps = pairer.add({1: b[3:5]}, [20, 21, 22])
    assert [(s.position, s.token_id, s.next_token_id, s.is_generated) for s in steps] == [
        (3, 20, 21, True),
        (4, 21, 22, True),
    ]
    torch.testing.assert_close(steps[1].values[0], a[4])
    torch.testing.assert_close(steps[1].values[1], b[4])
    pairer.check_complete()


def test_a_short_generation_is_named_not_truncated() -> None:
    pairer = directions.StepPairer([1, 2], 1)
    pairer.add({0: _rows(2, 1)}, [3, 4])
    with pytest.raises(RuntimeError, match="2 of the generation's 3 positions"):
        pairer.check_complete()


def test_eager_streams_the_same_values_project_generation_returns() -> None:
    class _Generating:
        async def capture_generation(self, ids: Any, points: list[Address], **kw: Any) -> Any:
            completion = type("C", (), {"token_ids": [7, 8, 9]})()
            return completion, {p: _rows(len(ids) + 2, D) for p in points}

    s = _encoder()
    got = asyncio.run(
        directions.project_generation_by_capture(
            _Generating(), [1, 2, 3], [s], max_tokens=3, temperature=0.0, seed=None, steering_spec=None
        )
    )
    assert got.token_ids == [7, 8, 9] and tuple(got.values[0].shape) == (5, 4)
    steps = directions.steps_of([1, 2, 3], got)
    assert [s.next_token_id for s in steps] == [2, 3, 7, 8, 9]
    torch.testing.assert_close(torch.stack([st.values[0] for st in steps]), got.values[0])


def test_the_wire_names_a_point_as_the_worker_keys_it() -> None:
    wire = directions.to_wire(DirectionSet("resid_post.3", _rows(1, D)))
    assert wire["point"] == format_address(Address("resid_post", 3))
    assert wire["bias"] is None and wire["nonlinearity"] == "none"
    assert wire["threshold"] is None and wire["k_active"] is None


# --- the vLLM client ----------------------------------------------------------------------------
def _vllm(payload: dict[str, tuple], *, on_worker: bool = True) -> tuple[VLLMModel, list[dict]]:
    """A VLLMModel with no engine: the forward-and-collect returns ``payload``."""
    model = object.__new__(VLLMModel)
    model._engine_kwargs = {"enforce_eager": True}
    model._residual_basis = ResidualBasis()
    model._static_reads = frozenset()
    model.tensor_parallel_size = 1
    model.num_hidden_layers = 12
    model._projects_on_worker = on_worker
    seen: list[dict] = []

    async def forward(ids: Any, pts: list[str], steering_spec: Any, picked: Any, *, sets: Any = None) -> Any:
        seen.append({"pts": pts, "sets": sets})
        return payload, False

    model._captured_forward = forward  # type: ignore[method-assign]
    return model, seen


def test_the_client_registers_each_point_once_and_decodes_per_set() -> None:
    values = [_rows(N, 4), _rows(N, 1, seed=9)]
    model, seen = _vllm({"0": encode_tensor_payload(values[0]), "1": encode_tensor_payload(values[1])})
    sets = [_encoder(), DirectionSet("resid_post.3", _rows(1, D))]
    got = asyncio.run(model.project(list(range(N)), sets))
    assert seen[0]["pts"] == ["resid_post.3"]
    assert [w["point"] for w in seen[0]["sets"]] == ["resid_post.3", "resid_post.3"]
    for g, v in zip(got, values, strict=True):
        torch.testing.assert_close(g, v)


def test_the_client_names_a_set_whose_point_came_back_empty() -> None:
    model, _ = _vllm({})
    with pytest.raises(RuntimeError, match=r"no rows at resid_post\.3 for DirectionSet 0"):
        asyncio.run(model.project(list(range(N)), [_encoder()]))


def test_the_client_refuses_a_short_projection() -> None:
    model, _ = _vllm({"0": encode_tensor_payload(_rows(N - 1, 4))})
    with pytest.raises(RuntimeError, match="4 rows"):
        asyncio.run(model.project(list(range(N)), [_encoder()]))


def test_a_worker_without_the_rpc_captures_then_projects_on_the_client() -> None:
    model, seen = _vllm({}, on_worker=False)
    rows = _rows(N, D)

    async def capture(ids: Any, points: list[Address], *, steering_spec: Any = None) -> dict:
        return dict.fromkeys(points, rows)

    model.capture = capture  # type: ignore[method-assign]
    s = _encoder()
    got = asyncio.run(model.project(list(range(N)), [s]))
    assert not seen
    torch.testing.assert_close(got[0], directions.apply_directions(rows, s.vectors, s.bias, "relu"))


# --- the vLLM client over a generation ------------------------------------------------------------
class _Out:
    def __init__(self, ids: list[int]) -> None:
        self.outputs = [type("O", (), {"token_ids": ids})()]


def _generating_vllm(replies: dict[str, list[Any]], gen: list[int]) -> tuple[VLLMModel, list[tuple[str, tuple]]]:
    """A VLLMModel with no engine: each RPC answers from ``replies`` in order, the generation yields ``gen``."""
    model, _ = _vllm({})
    calls: list[tuple[str, tuple]] = []

    async def rpc(name: str, args: tuple = ()) -> Any:
        calls.append((name, args))
        return [replies[name].pop(0)] if name in replies else None

    async def open_projection(ids: Any, addresses: Any, steering: Any, what: str) -> tuple:
        return ["resid_post.3"], "rid", False, None

    async def run_one(prompt: Any, sp: Any, request_id: str) -> _Out:
        return _Out(gen)

    async def engine_generate(prompt: Any, sp: Any, rid: str, lora: Any):
        for i in range(1, len(gen) + 1):
            yield _Out(gen[:i])

    async def unregister(rid: str, registered: Any) -> None:
        calls.append(("unregister", (rid,)))

    model.engine = type("E", (), {"collective_rpc": staticmethod(rpc)})()
    model._open_projection = open_projection  # type: ignore[method-assign]
    model._run_one = run_one  # type: ignore[method-assign]
    model._engine_generate = engine_generate  # type: ignore[method-assign]
    model._unregister_write = unregister  # type: ignore[method-assign]
    model._prompt = lambda ids, private_kv_for: ids  # type: ignore[method-assign]
    return model, calls


@pytest.fixture
def _vllm_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    """``SamplingParams`` without vLLM installed: the client only builds one and hands it on."""
    import sys
    import types

    if "vllm" not in sys.modules:
        monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **kw: kw))


@pytest.mark.usefixtures("_vllm_sampling")
def test_a_generation_projects_on_the_worker_and_checks_the_row_count() -> None:
    values = _rows(N + 2, 4)
    model, calls = _generating_vllm({"collect_projected": [{"0": encode_tensor_payload(values)}]}, [7, 8, 9])
    got = asyncio.run(model.project_generation(list(range(N)), [_encoder()], max_tokens=3))
    assert got.token_ids == [7, 8, 9]
    torch.testing.assert_close(got.values[0], values)
    name, args = calls[0]
    assert name == "collect_projected" and args[1][0]["nonlinearity"] == "relu", "the sets ride with the collect"

    short, _ = _generating_vllm({"collect_projected": [{"0": encode_tensor_payload(values[:-1])}]}, [7, 8, 9])
    with pytest.raises(RuntimeError, match="generation of 7 positions"):
        asyncio.run(short.project_generation(list(range(N)), [_encoder()], max_tokens=3))


@pytest.mark.usefixtures("_vllm_sampling")
def test_a_streamed_generation_sends_its_sets_once_and_pairs_each_position() -> None:
    values = _rows(N + 2, 4)
    drains = [{"0": encode_tensor_payload(values[:N])}, {}, {"0": encode_tensor_payload(values[N : N + 1])}]
    tail = {"0": encode_tensor_payload(values[N + 1 :])}
    model, calls = _generating_vllm({"drain_projected": drains, "collect_projected": [tail]}, [7, 8, 9])

    async def run() -> list:
        return [s async for s in model.project_generation_stream(list(range(N)), [_encoder()], max_tokens=3)]

    steps = asyncio.run(run())
    assert [s.position for s in steps] == list(range(N + 2))
    assert [s.next_token_id for s in steps[N - 1 :]] == [7, 8, 9]
    torch.testing.assert_close(torch.stack([s.values[0] for s in steps]), values)
    names = [c[0] for c in calls]
    assert names.count("register_projection") == 1 and names.count("drain_projected") == 3
    assert ("collect_projected", ("rid", None, False)) in calls, "the final collect uses the held sets"
    assert names[-2:] == ["release_projection", "unregister"]


# --- project_top: the largest values per row, selected where the rows are ----------------------
def test_top_of_is_topk_largest_first_with_int64_ids() -> None:
    values = _rows(N, 9)
    ids, top = directions.top_of(values, 3)
    want = torch.topk(values, 3, dim=-1)
    assert ids.dtype == torch.int64 and tuple(ids.shape) == (N, 3)
    torch.testing.assert_close(top, want.values)
    torch.testing.assert_close(values.gather(-1, ids), top)
    ids, top = directions.top_of(values[:, :2], 5)
    assert tuple(ids.shape) == tuple(top.shape) == (N, 2), "a set narrower than top_n keeps all k"


@pytest.mark.parametrize("bad", [0, -1, 2.5, True])
def test_top_n_must_be_a_positive_int(bad: Any) -> None:
    with pytest.raises(ValueError, match="top_n"):
        directions.check_top_n(bad)


@pytest.mark.parametrize("static", [False, True])
def test_the_worker_sends_only_the_top_n_and_their_ids(monkeypatch: pytest.MonkeyPatch, static: bool) -> None:
    rows = {"resid_post.3": _rows(N, D)}
    monkeypatch.setattr(worker_project, "collect_static_rows" if static else "collect_request_rows", lambda w, r: rows)
    wide, probe = _encoder(8), DirectionSet("resid_post.3", _rows(1, D, seed=4))
    wire = [{**directions.to_wire(wide), "top_n": 3}, directions.to_wire(probe)]
    out = worker_project.worker_collect_projected(object(), "rid", wire, static)
    assert set(out) == {"0", "0.ids", "1"}, "a set without top_n is sent whole, as project sends it"
    dense = directions.apply_set(rows["resid_post.3"], wide)
    ids, top = directions.top_of(dense, 3)
    assert torch.equal(decode_tensor_payload(out["0.ids"]), ids)
    torch.testing.assert_close(decode_tensor_payload(out["0"]), top)
    torch.testing.assert_close(decode_tensor_payload(out["1"]), directions.apply_set(rows["resid_post.3"], probe))


def test_the_client_decodes_the_worker_s_top_n() -> None:
    dense = _rows(N, 8)
    ids, top = directions.top_of(dense, 3)
    model, seen = _vllm({"0": encode_tensor_payload(top), "0.ids": encode_tensor_payload(ids)})
    got = asyncio.run(model.project_top(list(range(N)), [_encoder(8)], top_n=3))
    assert seen[0]["sets"][0]["top_n"] == 3, "top_n rides with the wired set"
    assert torch.equal(got[0].ids, ids)
    torch.testing.assert_close(got[0].values, top)


def test_a_worker_older_than_project_top_sends_every_value_and_the_client_selects() -> None:
    dense = _rows(N, 8)
    model, _ = _vllm({"0": encode_tensor_payload(dense)})
    got = asyncio.run(model.project_top(list(range(N)), [_encoder(8)], top_n=3))
    ids, top = directions.top_of(dense, 3)
    assert torch.equal(got[0].ids, ids)
    torch.testing.assert_close(got[0].values, top)


def test_project_top_refuses_a_bad_top_n_before_any_forward() -> None:
    model, seen = _vllm({})
    with pytest.raises(ValueError, match="top_n"):
        asyncio.run(model.project_top(list(range(N)), [_encoder()], top_n=0))
    assert seen == []


def test_a_capture_side_backend_selects_after_projecting() -> None:
    class _Capturing:
        async def capture(self, ids: Any, points: list[Address], *, steering_spec: Any = None) -> dict:
            return dict.fromkeys(points, _rows(len(ids), D))

    s = _encoder(8)
    got = asyncio.run(directions.project_top_by_capture(_Capturing(), [1, 2, 3], [s], 2))
    ids, top = directions.top_of(directions.apply_set(_rows(3, D), s), 2)
    assert torch.equal(got[0].ids, ids)
    torch.testing.assert_close(got[0].values, top)
