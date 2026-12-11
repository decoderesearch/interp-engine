"""Visit addressing on the vLLM worker, for a looped trunk (Inkling 2).

vLLM's looped Inkling 2 never calls a decoder layer as a module. Its forward walks ``(layer, pass)``
visits itself and runs each through ``Inkling2LoopModel._run_layer``, so a hook on a decoder layer never
fires, and a hook on a core layer's attention or MLP fires once per pass. See :mod:`interp_engine.loop`
for the visit numbering this serves.

Three pieces, all installed the first time a visit is asked for:

* ``_run_layer`` is wrapped to record which visit is running (:func:`current_visit`), and to call two
  per-visit identity taps with the trunk's running block state before and after the visit. Those taps
  are what ``resid_pre`` and ``resid_post`` resolve to: the same tensor the model's own drafter reads
  as a layer's hidden state, and the one transformers' implementation passes between decoder layers.
* A :class:`LoopVisit` stands in for the decoder layer at one visit. Attribute lookups fall through to
  the physical layer, so every sublayer resolver finds its attention and MLP unchanged.
* :func:`gate` makes a hook on a physical sublayer act only while its own visit runs, and
  :func:`visit_of` tells the static wrapper which visit a site belongs to.

Capture and steering both use it. The residual taps are read-only: a write there would be discarded.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import torch

from interp_engine.loop import LoopPlan, loop_plan

__all__ = ["LOOP_TAP_NAMES", "LoopVisit", "current_visit", "gate", "layer_at", "loop_model", "visit_of"]

#: The rows of `points.LOOP_POINTS`, each read off an identity tap the visit loop calls.
LOOP_TAP_NAMES = ("q_in", "k_in", "v_in", "q_message", "k_message", "v_message", "mlp_message")

#: The visit running right now on this worker, or None between visits. One worker process serves one
#: model, and a forward runs its visits one after another, so a single slot is enough.
_CURRENT: list[int | None] = [None]
#: The :class:`LoopVisit` running now, for the taps called from inside the visit (attention inputs, messages).
_CURRENT_VISIT: list[LoopVisit | None] = [None]


class _ResidualTap(torch.nn.Module):
    """An identity the patched visit loop calls with the block state, so hooks have a module to sit on."""

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden


class LoopVisit(torch.nn.Module):
    """The decoder layer at one visit of a looped trunk.

    Holds the physical layer without registering it as a child, so nothing walks the shared weights
    twice. ``resid_in`` and ``resid_out`` are this visit's own residual taps.
    """

    def __init__(self, physical: torch.nn.Module, visit: int, layer: int, pass_: int) -> None:
        super().__init__()
        object.__setattr__(self, "_ie_physical", physical)
        self.visit_index = visit
        self.layer_index = layer
        self.pass_index = pass_
        self.resid_in = _ResidualTap()
        self.resid_out = _ResidualTap()
        # The split attention inputs and loop messages (`points.LOOP_POINTS`), one identity tap each.
        self.loop_taps = torch.nn.ModuleDict({name: _ResidualTap() for name in LOOP_TAP_NAMES})

    @property
    def physical(self) -> torch.nn.Module:
        return object.__getattribute__(self, "_ie_physical")

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_ie_physical"), name)


def current_visit() -> int | None:
    return _CURRENT[0]


def loop_model(model: torch.nn.Module) -> torch.nn.Module | None:
    """The module that runs the visit loop (``Inkling2LoopModel``), or None on an ordinary trunk."""
    if not isinstance(model, torch.nn.Module):
        return None
    cached = model.__dict__.get("_ie_loop_model", False)
    if cached is not False:
        return cached
    found = None
    for module in model.modules():
        if hasattr(module, "loop_core") and callable(getattr(type(module), "_run_layer", None)):
            found = module
            break
    model.__dict__["_ie_loop_model"] = found
    return found


def _plan_for(looped: torch.nn.Module, n_blocks: int) -> LoopPlan:
    core = looped.loop_core
    config = getattr(looped, "config", None)
    passes = getattr(config, "num_loop_passes", None)
    plan = loop_plan(config, n_blocks=n_blocks) if passes is None else None
    if plan is not None:
        return plan
    if not isinstance(passes, int) or not isinstance(core, range):
        raise RuntimeError(f"{type(looped).__name__} runs a visit loop whose core or pass count is not readable")
    return LoopPlan(n_blocks=n_blocks, core_start=core.start, core_end=core.stop, passes=passes)


def _install(looped: torch.nn.Module, layers: torch.nn.ModuleList) -> list[LoopVisit]:
    plan = _plan_for(looped, len(layers))
    visits = [LoopVisit(layers[layer], v, layer, pass_) for v, (layer, pass_) in enumerate(plan.visits)]
    original = looped._run_layer  # pyright: ignore[reportAttributeAccessIssue]

    def _run_layer(i: int, pass_idx: int, stack: torch.Tensor, num_blocks: int, *rest: Any, **kwargs: Any) -> Any:
        visit = visits[plan.visit(i, pass_idx)]
        _CURRENT[0] = visit.visit_index
        _CURRENT_VISIT[0] = visit
        try:
            visit.resid_in(stack[num_blocks])
            done, outputs = original(i, pass_idx, stack, num_blocks, *rest, **kwargs)
            visit.resid_out(stack[done])
        finally:
            _CURRENT[0] = None
            _CURRENT_VISIT[0] = None
        return done, outputs

    for layer in layers:
        attention = getattr(layer, "attention", None)
        if isinstance(attention, torch.nn.Module):
            attention.register_forward_pre_hook(_tap_attention_inputs)
        elif callable(attention) and not getattr(attention, "_ie_wrapped", False):
            # vLLM's Inkling layers define `attention` as a method, not a submodule, so there is no
            # module to hook: shadow the bound method on the instance instead.
            layer.__dict__["attention"] = _tapped_attention(attention)
    _wrap_message_mix(looped)

    # A plain attribute shadows the method for `self._run_layer(...)` inside `forward`.
    looped.__dict__["_run_layer"] = _run_layer
    looped.__dict__["_ie_visits"] = visits
    looped.__dict__["_ie_plan"] = plan
    return visits


def _tap_attention_inputs(_m: torch.nn.Module, args: tuple) -> None:
    """Hand the running visit's ``q_in``/``k_in``/``v_in`` taps the inputs its attention was called with.

    ``attention(positions, inputs, tau)``: ``inputs`` holds one normed input per projection, or one for
    all three on a single-input layer. Returns None, so the call is untouched.
    """
    visit = _CURRENT_VISIT[0]
    if visit is None or len(args) < 2:
        return
    inputs = args[1]
    n = len(inputs)
    taps = visit.loop_taps
    for j, name in enumerate(("q_in", "k_in", "v_in")):
        taps[name](inputs[j if j < n else 0])


def _tapped_attention(original: Any) -> Any:
    """``original`` (a layer's bound ``attention`` method), handing its inputs to the visit's taps first."""

    def attention(*args: Any, **kwargs: Any) -> Any:
        _tap_attention_inputs(None, args)  # pyright: ignore[reportArgumentType]
        return original(*args, **kwargs)

    attention._ie_wrapped = True  # pyright: ignore[reportFunctionMemberAccess]
    return attention


def _wrap_message_mix(looped: torch.nn.Module) -> None:
    """Tap the loop messages, which the visit forms with one ``attn_res`` call and keeps as a local.

    The only ``attn_res`` call inside a visit is the message mix (the block mixes run fused inside the
    short convolutions), so the wrapper reads its result as the four messages, in query, key, value, MLP
    order, whenever a visit is running. Installed once per module that defines the model.
    """
    module = sys.modules.get(type(looped).__module__)
    original = getattr(module, "attn_res", None)
    if module is None or not callable(original) or getattr(original, "_ie_wrapped", False):
        return

    def attn_res(*args: Any, **kwargs: Any) -> Any:
        out = original(*args, **kwargs)
        visit = _CURRENT_VISIT[0]
        if visit is not None and isinstance(out, torch.Tensor) and out.shape[0] == 4:
            taps = visit.loop_taps
            for j, name in enumerate(("q_message", "k_message", "v_message", "mlp_message")):
                taps[name](out[j])
        return out

    attn_res._ie_wrapped = True  # type: ignore[attr-defined]
    module.attn_res = attn_res  # type: ignore[attr-defined]


def layer_at(model: torch.nn.Module, index: int, layers: torch.nn.ModuleList | None = None) -> torch.nn.Module:
    """The layer address ``index`` names: ``layers[index]``, or on a looped trunk that visit's stand-in."""
    from interp_engine.vllm_capture._tree import _get_layers

    if layers is None:
        layers = _get_layers(model)
    looped = loop_model(model)
    if looped is None:
        return layers[index]
    visits = looped.__dict__.get("_ie_visits") or _install(looped, layers)
    if not 0 <= index < len(visits):
        plan = looped.__dict__["_ie_plan"]
        raise IndexError(
            f"layer {index} is out of range: this looped model runs {plan.n_visits} layer visits per forward "
            f"(0-{plan.n_visits - 1}; layers {plan.core_start}-{plan.core_end - 1} run {plan.passes} times)"
        )
    return visits[index]


def visit_of(layer: object) -> int | None:
    """The visit ``layer`` stands for, or None for an ordinary decoder layer."""
    return layer.visit_index if isinstance(layer, LoopVisit) else None


def gate(layer: object, hook: Callable[..., Any]) -> Callable[..., Any]:
    """``hook``, acting only while ``layer``'s visit runs. Unchanged for an ordinary layer.

    A core layer's sublayers run once per pass, so a hook installed for one visit also sees the
    others; returning None from a forward hook leaves the call untouched.
    """
    visit = visit_of(layer)
    if visit is None:
        return hook

    def _gated(*args: Any, **kwargs: Any) -> Any:
        if _CURRENT[0] != visit:
            return None
        return hook(*args, **kwargs)

    return _gated
