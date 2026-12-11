"""Looped trunks: decoder layers that run more than once per forward, and the visit numbering for them.

A looped model (Inkling 2, ``Inkling2LoopForCausalLM``) runs a prelude of layers once, then a *core* of
layers ``num_passes`` times with shared weights, then a coda once. One physical layer therefore produces
several different tensors per forward pass, one per pass, and a layer index alone cannot name one.

The engine's addressing rule already says what to do (see :mod:`interp_engine.address`): ``layer`` is the
position in **flattened forward order**, so on a looped trunk it counts *visits* -- every execution of a
decoder layer, in the order the forward runs them. On Inkling 2 Mini (24 layers, core 6-17, 3 passes):

* visits 0-5 are layers 0-5 (the prelude),
* visits 6-17, 18-29 and 30-41 are layers 6-17 on passes 0, 1 and 2,
* visits 42-47 are layers 18-23 (the coda).

The model numbers its layers this way itself: its speculative drafter's ``aux_hidden_state_layers`` are
visit indices. On every ordinary trunk a visit is just a layer, so nothing outside a looped model sees
a difference.

This module is the one place the numbering is computed, shared by the eager backend (which counts module
calls) and the vLLM worker (which taps the model's own visit loop), so the two cannot disagree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["LoopPlan", "loop_plan", "visit_index"]


@dataclass(frozen=True, slots=True)
class LoopPlan:
    """The visit order of a looped trunk: ``n_blocks`` decoder layers, ``core_start``..``core_end - 1``
    run ``passes`` times. Passes are numbered from 0."""

    n_blocks: int
    core_start: int
    core_end: int
    passes: int

    def __post_init__(self) -> None:
        if not 0 <= self.core_start < self.core_end <= self.n_blocks:
            raise ValueError(
                f"a loop core of layers {self.core_start}..{self.core_end - 1} does not fit a trunk of "
                f"{self.n_blocks} layers"
            )
        if self.passes < 1:
            raise ValueError(f"a loop needs at least one pass, got {self.passes}")

    @property
    def core_len(self) -> int:
        return self.core_end - self.core_start

    @property
    def n_visits(self) -> int:
        """How many layer executions one forward runs: the flattened layer count."""
        return self.n_blocks + (self.passes - 1) * self.core_len

    @property
    def visits(self) -> tuple[tuple[int, int], ...]:
        """``(layer, pass)`` for every visit, in forward order. The prelude and coda run as pass 0."""
        out = [(i, 0) for i in range(self.core_start)]
        out += [(i, p) for p in range(self.passes) for i in range(self.core_start, self.core_end)]
        out += [(i, 0) for i in range(self.core_end, self.n_blocks)]
        return tuple(out)

    def in_core(self, layer: int) -> bool:
        return self.core_start <= layer < self.core_end

    def visit(self, layer: int, pass_: int = 0) -> int:
        """The visit index of physical ``layer`` on loop pass ``pass_`` (0-based)."""
        if not 0 <= layer < self.n_blocks:
            raise IndexError(f"layer {layer} is out of range for a trunk of {self.n_blocks} layers")
        if not self.in_core(layer):
            if pass_ != 0:
                raise ValueError(
                    f"layer {layer} is outside the loop core (layers {self.core_start}-{self.core_end - 1}), "
                    f"so it runs once, as pass 0; got pass {pass_}"
                )
            return layer if layer < self.core_start else layer + (self.passes - 1) * self.core_len
        if not 0 <= pass_ < self.passes:
            raise ValueError(
                f"pass {pass_} is out of range: the core runs {self.passes} times (passes 0-{self.passes - 1})"
            )
        return self.core_start + pass_ * self.core_len + (layer - self.core_start)

    def locate(self, visit: int) -> tuple[int, int]:
        """``(layer, pass)`` for ``visit``: the inverse of :meth:`visit`."""
        if not 0 <= visit < self.n_visits:
            raise IndexError(f"visit {visit} is out of range: this model runs {self.n_visits} (0-{self.n_visits - 1})")
        return self.visits[visit]

    def describe(self, visit: int) -> str:
        """``"visit 18 (layer 6, loop pass 1 of 0-2)"``: for error messages and metadata."""
        layer, pass_ = self.locate(visit)
        if not self.in_core(layer):
            return f"visit {visit} (layer {layer}, outside the loop)"
        return f"visit {visit} (layer {layer}, loop pass {pass_} of 0-{self.passes - 1})"


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _from_holder(holder: Any, n_blocks: int | None) -> LoopPlan | None:
    """A plan from one config object, or None when it describes no loop."""
    if holder is None:
        return None
    # vLLM and the raw checkpoint: a `loop_config` mapping. transformers folds it into flat fields.
    loop = holder.get("loop_config") if isinstance(holder, dict) else getattr(holder, "loop_config", None)
    if loop is not None:
        get = loop.get if isinstance(loop, dict) else (lambda key, _l=loop: getattr(_l, key, None))
        start, end, passes = _int(get("core_start")), _int(get("core_end")), _int(get("num_passes"))
    else:
        get = holder.get if isinstance(holder, dict) else (lambda key, _h=holder: getattr(_h, key, None))
        start, end = _int(get("loop_layer_index_start")), _int(get("loop_layer_index_end"))
        passes = _int(get("loop_num_passes"))
    if start is None or end is None or passes is None or passes < 2:
        return None
    blocks = n_blocks
    if blocks is None:
        get = holder.get if isinstance(holder, dict) else (lambda key, _h=holder: getattr(_h, key, None))
        blocks = _int(get("num_hidden_layers"))
    if blocks is None:
        return None
    return LoopPlan(n_blocks=blocks, core_start=start, core_end=end, passes=passes)


def loop_plan(config: Any, n_blocks: int | None = None) -> LoopPlan | None:
    """The loop of the model ``config`` describes, or None on an ordinary trunk.

    Reads the config or its text config, as an object or a dict, in either spelling: ``loop_config``
    (``core_start``/``core_end``/``num_passes``, as the checkpoint and vLLM state it) or transformers'
    flattened ``loop_layer_index_start``/``loop_layer_index_end``/``loop_num_passes``. A single pass is
    no loop. ``n_blocks`` overrides the config's layer count with the module tree's.
    """
    if config is None:
        return None
    text = None
    if isinstance(config, dict):
        text = config.get("text_config")
    else:
        getter = getattr(config, "get_text_config", None)
        try:
            text = getter() if callable(getter) else getattr(config, "text_config", None)
        except Exception:  # noqa: BLE001 - a config without a text half is an ordinary one
            text = getattr(config, "text_config", None)
    for holder in (config, text):
        plan = _from_holder(holder, n_blocks)
        if plan is not None:
            return plan
    return None


def visit_index(plan: LoopPlan | None, layer: int, pass_: int, n_blocks: int) -> int:
    """The layer index naming physical ``layer`` on pass ``pass_``: the layer itself on an ordinary trunk."""
    if plan is not None:
        return plan.visit(layer, pass_)
    if not 0 <= layer < n_blocks:
        raise IndexError(f"layer {layer} is out of range for a model with {n_blocks} layers")
    if pass_ != 0:
        raise ValueError(f"this model runs each layer once, so only pass 0 exists; got pass {pass_}")
    return layer
