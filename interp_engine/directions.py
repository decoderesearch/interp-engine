"""Direction sets: the ``project`` operation's arithmetic, shared by every backend.

A :class:`~interp_engine.api.DirectionSet` is ``k`` directions read at one point. A probe is
``k = 1``; an SAE encoder is ``k = d_sae`` with a bias and a ReLU, JumpReLU or TopK. Projecting
``[n, ..., width]`` rows gives ``[n, ..., k]`` float32 values. The vLLM worker runs
:func:`apply_directions` on its own rows (``vllm_capture.project``); a backend whose capture is
local reads, then projects, here. :mod:`interp_engine.probes` builds sets from probe weights and
SAE checkpoints.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from interp_engine.address import Address, format_address, to_address
from interp_engine.api import DirectionSet, ProjectedGeneration, ProjectionStep, TopProjection

NONLINEARITIES = ("none", "relu", "jumprelu", "topk")


def check_directions(sets: Sequence[DirectionSet]) -> list[Address]:
    """Refuse a malformed set before any forward; return each set's address, in order."""
    if not sets:
        raise ValueError("project needs at least one DirectionSet.")
    addresses = []
    for i, s in enumerate(sets):
        if s.vectors.dim() != 2 or int(s.vectors.shape[0]) == 0:
            raise ValueError(f"DirectionSet {i}: vectors must be [k, width] with k >= 1, got {tuple(s.vectors.shape)}.")
        k = int(s.vectors.shape[0])
        if s.bias is not None and tuple(s.bias.shape) != (k,):
            raise ValueError(f"DirectionSet {i}: bias must be [{k}], got {tuple(s.bias.shape)}.")
        if s.nonlinearity not in NONLINEARITIES:
            raise ValueError(f"DirectionSet {i}: nonlinearity must be one of {NONLINEARITIES}, got {s.nonlinearity!r}.")
        if (s.threshold is not None) != (s.nonlinearity == "jumprelu"):
            raise ValueError(f"DirectionSet {i}: a threshold goes with nonlinearity 'jumprelu', and only with it.")
        if s.threshold is not None and tuple(s.threshold.shape) != (k,):
            raise ValueError(f"DirectionSet {i}: threshold must be [{k}], got {tuple(s.threshold.shape)}.")
        if (s.k_active is not None) != (s.nonlinearity == "topk"):
            raise ValueError(f"DirectionSet {i}: k_active goes with nonlinearity 'topk', and only with it.")
        if s.k_active is not None and not 1 <= int(s.k_active) <= k:
            raise ValueError(f"DirectionSet {i}: k_active must be in [1, {k}], got {s.k_active}.")
        addresses.append(to_address(s.point))
    return addresses


def apply_directions(
    rows: torch.Tensor,
    vectors: torch.Tensor,
    bias: torch.Tensor | None = None,
    nonlinearity: str = "none",
    threshold: torch.Tensor | None = None,
    k_active: int | None = None,
) -> torch.Tensor:
    """``[n, ..., width]`` rows against ``[k, width]`` vectors -> ``[n, ..., k]`` float32.

    The one copy of the arithmetic: eager runs it after a capture, the vLLM worker on its own rows.
    ``jumprelu`` and ``topk`` are SAELens's definitions -- ``relu(pre) * (pre > threshold)``, and the
    ``k_active`` largest ``pre`` of each row through a relu with the rest zero -- so an encoder loaded
    from there reads here what it reads there.
    """
    if int(rows.shape[-1]) != int(vectors.shape[-1]):
        raise ValueError(
            f"The rows are {int(rows.shape[-1])} wide and the directions {int(vectors.shape[-1])}; "
            "a DirectionSet must be in the basis of its point."
        )
    out = rows.float() @ vectors.to(rows.device, torch.float32).T
    if bias is not None:
        out = out + bias.to(out.device, torch.float32)
    if nonlinearity == "relu":
        out = out.clamp_min(0)
    elif nonlinearity == "jumprelu":
        if threshold is None:
            raise ValueError("nonlinearity 'jumprelu' needs a threshold.")
        out = out.clamp_min(0) * (out > threshold.to(out.device, torch.float32))
    elif nonlinearity == "topk":
        if k_active is None:
            raise ValueError("nonlinearity 'topk' needs k_active.")
        top = torch.topk(out, int(k_active), dim=-1, sorted=False)
        out = torch.zeros_like(out).scatter_(-1, top.indices, top.values.clamp_min(0))
    elif nonlinearity != "none":
        raise ValueError(f"nonlinearity must be one of {NONLINEARITIES}, got {nonlinearity!r}.")
    return out


def apply_set(rows: torch.Tensor, s: DirectionSet) -> torch.Tensor:
    """:func:`apply_directions` with one set's own fields."""
    return apply_directions(rows, s.vectors, s.bias, s.nonlinearity, s.threshold, s.k_active)


def check_top_n(top_n: int) -> int:
    """``top_n`` as an int, refused unless it is at least 1."""
    if isinstance(top_n, bool) or int(top_n) != top_n or int(top_n) < 1:
        raise ValueError(f"top_n must be an int >= 1, got {top_n!r}.")
    return int(top_n)


def top_of(values: torch.Tensor, top_n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``top_n`` largest of each row of ``[n, k]`` values, largest first: ``(ids int64, values)``.

    The one copy of ``project_top``'s selection, run by the vLLM worker on its own device and by a
    backend that projects here. A set with fewer than ``top_n`` directions keeps all ``k``.
    """
    got = torch.topk(values, min(int(top_n), int(values.shape[-1])), dim=-1, sorted=True)
    return got.indices.to(torch.int64), got.values


def to_wire(s: DirectionSet) -> dict[str, Any]:
    """One set as the worker RPC takes it: tensors as payloads, the point as its canonical key."""
    from interp_engine.vllm_capture._payload import encode_tensor_payload

    def payload(t: torch.Tensor | None) -> tuple | None:
        return None if t is None else encode_tensor_payload(t.detach().cpu())

    return {
        "point": format_address(to_address(s.point)),
        "vectors": payload(s.vectors),
        "bias": payload(s.bias),
        "nonlinearity": s.nonlinearity,
        "threshold": payload(s.threshold),
        "k_active": None if s.k_active is None else int(s.k_active),
    }


def from_wire(spec: dict[str, Any], device: torch.device | str | None = None) -> DirectionSet:
    """:func:`to_wire`'s inverse, its tensors on ``device``: what the worker projects with."""
    from interp_engine.vllm_capture._payload import decode_tensor_payload

    def tensor(key: str) -> torch.Tensor | None:
        payload = spec.get(key)
        if payload is None:
            return None
        t = decode_tensor_payload(payload)
        return t if device is None else t.to(device)

    vectors = tensor("vectors")
    if vectors is None:
        raise ValueError("a wired DirectionSet has no vectors.")
    k_active = spec.get("k_active")
    return DirectionSet(
        point=to_address(spec["point"]),
        vectors=vectors,
        bias=tensor("bias"),
        nonlinearity=spec.get("nonlinearity", "none"),
        threshold=tensor("threshold"),
        k_active=None if k_active is None else int(k_active),
    )


async def project_by_capture(
    model: Any, prompt_token_ids: Sequence[int], sets: Sequence[DirectionSet], steering_spec: Any = None
) -> list[torch.Tensor]:
    """Capture every set's point in one forward, then project here."""
    addresses = check_directions(sets)
    captured = await model.capture(prompt_token_ids, list(dict.fromkeys(addresses)), steering_spec=steering_spec)
    return [apply_set(captured[a], s) for a, s in zip(addresses, sets, strict=True)]


async def project_top_by_capture(
    model: Any, prompt_token_ids: Sequence[int], sets: Sequence[DirectionSet], top_n: int, steering_spec: Any = None
) -> list[TopProjection]:
    """:func:`project_by_capture`, then each set's ``top_n`` per row."""
    top_n = check_top_n(top_n)
    values = await project_by_capture(model, prompt_token_ids, sets, steering_spec)
    out = []
    for v in values:
        ids, top = top_of(v, top_n)
        out.append(TopProjection(ids=ids, values=top))
    return out


async def project_generation_by_capture(
    model: Any,
    prompt_token_ids: Sequence[int],
    sets: Sequence[DirectionSet],
    *,
    max_tokens: int,
    temperature: float,
    seed: int | None,
    steering_spec: Any,
) -> ProjectedGeneration:
    """Capture every set's point over a generation, then project here."""
    addresses = check_directions(sets)
    completion, captured = await model.capture_generation(
        prompt_token_ids,
        list(dict.fromkeys(addresses)),
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        steering_spec=steering_spec,
    )
    return ProjectedGeneration(
        token_ids=[int(t) for t in completion.token_ids],
        values=[apply_set(captured[a], s) for a, s in zip(addresses, sets, strict=True)],
    )


class StepPairer:
    """Turns projected rows and sampled ids, arriving separately, into :class:`ProjectionStep` s.

    A streaming generation hands over rows and ids as each lands, and the two run apart: a drain
    can bring rows whose next token is not sampled yet, or a token whose rows an earlier drain
    took. :meth:`add` takes whatever is new and returns the steps that are now complete, in order.
    """

    def __init__(self, prompt_token_ids: Sequence[int], n_sets: int) -> None:
        self.prompt = [int(t) for t in prompt_token_ids]
        self.ids = list(self.prompt)
        self.pending: list[torch.Tensor | None] = [None] * n_sets
        self.next = 0

    def add(self, values: dict[int, torch.Tensor], token_ids: Sequence[int]) -> list[ProjectionStep]:
        """``values`` maps a set's index to its new ``[rows, k]``; ``token_ids`` is every id so far."""
        for i, v in values.items():
            held = self.pending[i]
            self.pending[i] = v if held is None else torch.cat([held, v], dim=0)
        self.ids = self.prompt + [int(t) for t in token_ids]
        ready = min((0 if v is None else int(v.shape[0]) for v in self.pending), default=0)
        ready = max(min(ready, len(self.ids) - 1 - self.next), 0)
        steps = []
        for i in range(ready):
            position = self.next + i
            steps.append(
                ProjectionStep(
                    position=position,
                    token_id=self.ids[position],
                    next_token_id=self.ids[position + 1],
                    is_generated=position >= len(self.prompt),
                    values=[v[i] for v in self.pending if v is not None],
                )
            )
        if ready:
            self.pending = [None if v is None else v[ready:] for v in self.pending]
            self.next += ready
        return steps

    def check_complete(self) -> None:
        """After the generation: every row the forwards produced has gone out as a step."""
        want = len(self.ids) - 1
        short = [i for i, v in enumerate(self.pending) if self.next + (0 if v is None else int(v.shape[0])) < want]
        if self.next < want or short:
            raise RuntimeError(
                f"projected {self.next} of the generation's {want} positions; DirectionSet(s) {short} came back short."
            )


def steps_of(prompt_token_ids: Sequence[int], generated: ProjectedGeneration) -> list[ProjectionStep]:
    """A whole :class:`ProjectedGeneration` as its steps: the stream of a backend that projects last."""
    pairer = StepPairer(prompt_token_ids, len(generated.values))
    steps = pairer.add(dict(enumerate(generated.values)), generated.token_ids)
    pairer.check_complete()
    return steps
