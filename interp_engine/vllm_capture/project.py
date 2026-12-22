"""The worker half of ``project``: read a request's rows, project them, send the values.

A ``[n, width]`` capture per point would cross ``collective_rpc`` as it is; a projection of it is
``[n, k]``. So the worker collects the rows as :func:`worker_collect_request` or
:func:`worker_collect_static` does, applies each direction set on its own device, and encodes only
the values. Every rank runs this, so the sharded gathers inside the collect stay collective.

A generation drains many times, so its sets are sent once, with :func:`worker_register_projection`,
and held on the worker's device under the request id until the final collect takes them. An SAE
encoder is ``d_sae x width``; resending it with every drain would cost more than the rows it saves.

``project_top`` goes one step further for an SAE read by a dashboard, where ``[n, d_sae]`` values
would outweigh the rows themselves: a wired set carrying ``top_n`` is reduced here to each row's
``top_n`` largest values, sent as those values plus their ids (under ``"{i}.ids"``).
"""

from __future__ import annotations

import torch

from interp_engine.address import format_address, to_address
from interp_engine.api import DirectionSet
from interp_engine.directions import apply_set, from_wire, top_of
from interp_engine.vllm_capture._payload import encode_payload_dict
from interp_engine.vllm_capture.requests import collect_request_rows, drain_request_rows
from interp_engine.vllm_capture.static import collect_static_rows, drain_static_rows

_HELD = "_ie_projection_sets"


def _held(worker: object) -> dict[str, list[DirectionSet]]:
    held = getattr(worker, _HELD, None)
    if held is None:
        held = {}
        setattr(worker, _HELD, held)
    return held


def _device(worker: object) -> torch.device | None:
    device = getattr(worker, "device", None)
    return device if isinstance(device, torch.device) else None


def _project(
    rows: dict[str, torch.Tensor], sets: list[DirectionSet], tops: list[int | None] | None = None
) -> dict[str, tuple]:
    """One payload per set whose point has rows, keyed by the set's index as a string.

    A set with a ``top_n`` in ``tops`` sends its rows' ``top_n`` largest values under that key and
    their ids under ``"{i}.ids"``.
    """
    out: dict[str, torch.Tensor] = {}
    for i, s in enumerate(sets):
        got = rows.get(format_address(to_address(s.point)))
        if got is None:
            continue
        values = apply_set(got, s)
        top_n = tops[i] if tops is not None else None
        if top_n is None:
            out[str(i)] = values
        else:
            out[f"{i}.ids"], out[str(i)] = top_of(values, top_n)
    return encode_payload_dict(out)


def worker_register_projection(worker: object, req_id: str, sets: list[dict]) -> None:
    """Hold ``sets`` (see ``directions.to_wire``) on the worker's device for ``req_id``'s drains."""
    device = _device(worker)
    _held(worker)[req_id] = [from_wire(spec, device) for spec in sets]


def _held_sets(worker: object, req_id: str, *, take: bool) -> list[DirectionSet]:
    held = _held(worker)
    found = held.pop(req_id, None) if take else held.get(req_id)
    if found is None:
        raise RuntimeError(f"no direction sets are registered for {req_id}; register_projection comes first.")
    return found


def worker_collect_projected(worker: object, req_id: str, sets: list[dict] | None, static: bool) -> dict[str, tuple]:
    """Collect + deregister ``req_id``'s rows, then project each of ``sets`` (see ``directions.to_wire``).

    ``sets=None`` projects with, and releases, the sets :func:`worker_register_projection` holds.
    Returns one payload per set, keyed by its index as a string. A set whose point captured no rows
    is left out, so the caller can say which point came back empty. A wired set with a ``top_n``
    (``project_top``) is reduced to that many values per row, with their ids under ``"{i}.ids"``.
    """
    rows = collect_static_rows(worker, req_id) if static else collect_request_rows(worker, req_id)
    if sets is None:
        return _project(rows, _held_sets(worker, req_id, take=True))
    device = _device(worker)
    return _project(rows, [from_wire(spec, device) for spec in sets], [spec.get("top_n") for spec in sets])


def worker_drain_projected(worker: object, req_id: str, static: bool) -> dict[str, tuple]:
    """Take ``req_id``'s rows so far, WITHOUT deregistering, and project them with its held sets.

    The streaming counterpart of :func:`worker_collect_projected`, as ``worker_drain_request`` is of
    ``worker_collect_request``: each call returns the values of the rows appended since the last.
    """
    sets = _held_sets(worker, req_id, take=False)
    rows = drain_static_rows(worker, req_id) if static else drain_request_rows(worker, req_id)
    return _project(rows, sets)


def worker_release_projection(worker: object, req_id: str) -> None:
    """Drop ``req_id``'s held sets, if any: for a request whose collect never ran."""
    _held(worker).pop(req_id, None)
