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

Capture and steering both use it. The residual can be written, though not where the taps first sit:

* ``resid_post`` is written inside the visit's last fused kernel (``mlp_sconv``), which updates the block
  state and forms the next visit's inputs from it in one call. :func:`_steerable_mix` runs that kernel,
  hands its result to the visit's ``resid_out`` tap, and when a write changed it, restores the state and
  runs the kernel again with the change added to ``addend`` (the attention output the kernel adds
  unconvolved). The kernel's update is linear in ``addend``, so the second run writes exactly the steered
  state and forms the next inputs from it.
* ``resid_pre`` is written where the visit's input is not the previous visit's output: visit 0 (the
  embeddings) and the first visit of every loop pass after the first, which restarts from the prelude's
  state. There the block state is edited and the attention inputs formed from it again. At every other
  visit ``resid_pre`` is the previous visit's ``resid_post``, and the frontend sends the write there.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable
from typing import Any

import torch

from interp_engine.loop import LoopPlan, loop_plan
from interp_engine.vllm_capture.loop_attn import INNER_TAP_NAMES, tap_router, tapped_inner_attention

__all__ = [
    "LOOP_TAP_NAMES",
    "LoopVisit",
    "current_visit",
    "gate",
    "layer_at",
    "loop_model",
    "looped_resid_write_reason",
    "visit_of",
]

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


def _may_write(tap: torch.nn.Module) -> bool:
    """Whether a call of ``tap`` can change what it returns: a forward hook, or a static wrap with a write."""
    return bool(tap._forward_hooks or tap._forward_pre_hooks) or bool(getattr(tap, "_ie_static_writes", False))


def _tap_and_delta(tap: torch.nn.Module, state: torch.Tensor) -> torch.Tensor | None:
    """Call ``tap`` on ``state`` and return what a write added, or None when nothing could write.

    A hook writes by returning a new tensor; a static wrap writes with ``add_`` into ``state`` itself.
    The difference against a copy taken first covers both.
    """
    if not _may_write(tap):
        tap(state)
        return None
    in_place = bool(getattr(tap, "_ie_static_writes", False))
    before = state.clone() if in_place else state
    steered = tap(state)
    if steered is state and not in_place:
        return None  # only reads ran: a hook writes by returning a new tensor
    return steered - before


class _AttnTap(torch.nn.Module):
    """Called with a visit's clipped query, cached keys and values, sinks, bias profile and positions."""

    def forward(self, *tensors: torch.Tensor) -> None:
        return None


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
        #: Whether this visit's input is something other than the previous visit's output: visit 0, and a
        #: loop pass's restart from the prelude. Set by the installer, which knows the core.
        self.restarts = visit == 0
        self.resid_in = _ResidualTap()
        self.resid_out = _ResidualTap()
        # The split attention inputs and loop messages (`points.LOOP_POINTS`), one identity tap each.
        self.loop_taps = torch.nn.ModuleDict({name: _ResidualTap() for name in LOOP_TAP_NAMES})
        # `z`, `value` and `router_logits`, formed inside fused kernels (`vllm_capture.loop_attn`).
        self.inner_taps = torch.nn.ModuleDict({name: _ResidualTap() for name in INNER_TAP_NAMES})
        # The attention pattern's inputs, handed over as one call (`vllm_capture.loop_attn`).
        self.attn_tap = _AttnTap()

    @property
    def physical(self) -> torch.nn.Module:
        return object.__getattribute__(self, "_ie_physical")

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_ie_physical"), name)


@contextlib.contextmanager
def _pinned(visit: LoopVisit):
    """Make ``visit`` the running one for the duration: a replayed graph's eager call, which the loop
    that sets it does not reach."""
    saved = (_CURRENT[0], _CURRENT_VISIT[0])
    _CURRENT[0], _CURRENT_VISIT[0] = visit.visit_index, visit
    try:
        yield
    finally:
        _CURRENT[0], _CURRENT_VISIT[0] = saved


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
    for visit in visits:
        visit.restarts = visit.visit_index == 0 or (visit.layer_index == plan.core_start and visit.pass_index > 0)
    original: Any = looped._run_layer  # pyright: ignore[reportAttributeAccessIssue]
    module = sys.modules.get(type(looped).__module__)
    # What the model decodes. The last visit hands `forward` the blocks mixed with the output query
    # through the final norm, and `forward` returns that for lm_head: the final norm never runs as a
    # module (the fused mix reads only its weight), so this tap is where `final_norm` is.
    final_tap = _ResidualTap()
    last_visit = plan.n_visits - 1

    def _run_layer(i: int, pass_idx: int, stack: torch.Tensor, num_blocks: int, *rest: Any, **kwargs: Any) -> Any:
        visit = visits[plan.visit(i, pass_idx)]
        _CURRENT[0] = visit.visit_index
        _CURRENT_VISIT[0] = visit
        visit.__dict__["_ie_resid_out_done"] = False
        try:
            partial = stack[num_blocks]
            if visit.restarts:
                # This visit's input is not the previous visit's output, so a write lands here. At every
                # other visit the worker refuses it at registration (`looped_resid_write_reason`).
                delta = _tap_and_delta(visit.resid_in, partial)
                if delta is not None:
                    if not getattr(visit.resid_in, "_ie_static_writes", False):
                        # A hook hands its write back; a static wrap has already added it in place.
                        partial.add_(delta)
                    if rest and rest[0] is not None:
                        # A pass restart hands in the prelude's mixes, formed once from the unsteered
                        # state: form them again from this one, as the loop formed them.
                        attn_res = getattr(module, "attn_res", None)
                        mix: Any = getattr(attn_res, "_ie_original", None) or attn_res
                        query = looped.attn_res.attn_queries[i - 1]  # pyright: ignore[reportAttributeAccessIssue, reportIndexIssue]
                        rest = (mix(stack[:num_blocks], partial, None, query, None, 0.0, True), *rest[1:])
            else:
                visit.resid_in(partial)
            done, outputs = original(i, pass_idx, stack, num_blocks, *rest, **kwargs)
            if not visit.__dict__["_ie_resid_out_done"]:
                visit.resid_out(stack[done])
            if visit.visit_index == last_visit:
                final_tap(outputs[0])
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
    for visit in visits:
        _size_inner_taps(visit)
    for layer in layers:
        attn = getattr(layer, "attn", None)
        inner = getattr(attn, "_attention", None)
        if callable(inner) and not getattr(inner, "_ie_wrapped", False) and hasattr(attn, "_pass_cache"):
            attn.__dict__["_attention"] = tapped_inner_attention(attn, inner, lambda: _CURRENT_VISIT[0], _pinned)
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, torch.nn.Module) and isinstance(
            getattr(getattr(mlp, "gate", None), "weight", None), torch.Tensor
        ):
            mlp.register_forward_pre_hook(tap_router(lambda: _CURRENT_VISIT[0]))
    for layer in layers:
        sconv = getattr(layer, "mlp_sconv", None)
        for method in ("conv_mix", "all_reduce_mix"):
            bound = getattr(sconv, method, None)
            if callable(bound) and not getattr(bound, "_ie_wrapped", False):
                sconv.__dict__[method] = _steerable_mix(bound)
    _wrap_message_mix(looped)

    # A plain attribute shadows the method for `self._run_layer(...)` inside `forward`.
    looped.__dict__["_run_layer"] = _run_layer
    looped.__dict__["_ie_visits"] = visits
    looped.__dict__["_ie_plan"] = plan
    looped.__dict__["_ie_final_tap"] = final_tap
    return visits


def loop_final_tap(model: torch.nn.Module) -> torch.nn.Module | None:
    """The tap called with what a looped trunk decodes (the final norm's output), or None on an ordinary trunk."""
    looped = loop_model(model)
    if looped is None:
        return None
    if "_ie_final_tap" not in looped.__dict__:
        layer_at(model, 0)  # installs the visit loop
    return looped.__dict__["_ie_final_tap"]


def _size_inner_taps(visit: LoopVisit) -> None:
    """Give each inner tap the width its point has at this visit, for a static buffer to be sized by.

    Read off the physical layer: the sliding and full layers differ in head count and width.
    """
    attn = getattr(visit.physical, "attn", None)
    heads, kv_heads, head_dim = (getattr(attn, name, None) for name in ("num_heads", "num_kv_heads", "head_dim"))
    if isinstance(heads, int) and isinstance(head_dim, int):
        visit.inner_taps["z"]._ie_width = heads * head_dim  # pyright: ignore[reportArgumentType]
    if isinstance(kv_heads, int) and isinstance(head_dim, int):
        visit.inner_taps["value"]._ie_width = kv_heads * head_dim  # pyright: ignore[reportArgumentType]
    weight = getattr(getattr(getattr(visit.physical, "mlp", None), "gate", None), "weight", None)
    if isinstance(weight, torch.Tensor):
        visit.inner_taps["router_logits"]._ie_width = int(weight.shape[0])  # pyright: ignore[reportArgumentType]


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


def _steerable_mix(original: Any) -> Any:
    """A visit's last fused kernel (``mlp_sconv.conv_mix`` / ``all_reduce_mix``), with ``resid_post`` writable.

    Both are called as ``(x or workspace, positions, out, stack, last, queries, norm, ..., addend=,
    residual=)``: ``out`` becomes ``residual + addend + conv(x)``, the new block state, and the return value
    is the next visit's inputs mixed from it. See the module docstring for why a write reruns the kernel.
    """

    def mix(*args: Any, **kwargs: Any) -> Any:
        visit = _CURRENT_VISIT[0]
        out = args[2] if len(args) > 2 else None
        addend = kwargs.get("addend")
        if visit is None or not isinstance(out, torch.Tensor) or not _may_write(visit.resid_out):
            return original(*args, **kwargs)
        if addend is None:
            raise RuntimeError("cannot write resid_post here: the kernel was given no addend to carry the write")
        start = out.clone()
        result = original(*args, **kwargs)
        visit.__dict__["_ie_resid_out_done"] = True
        delta = _tap_and_delta(visit.resid_out, out)
        if delta is None:
            return result
        out.copy_(start)
        return original(*args, **{**kwargs, "addend": addend + delta.to(addend.dtype)})

    mix._ie_wrapped = True  # pyright: ignore[reportFunctionMemberAccess]
    return mix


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
    attn_res._ie_original = original  # type: ignore[attr-defined]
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


def looped_resid_write_reason(layer: object, point: str) -> str | None:
    """Why a write of ``point`` at this visit cannot land, or None. None for an ordinary layer."""
    if not isinstance(layer, LoopVisit) or point not in ("resid_pre", "resid_post", "resid_mid"):
        return None
    if point == "resid_mid":
        return "a looped model has no single residual between its attention and its MLP"
    if point == "resid_pre" and not layer.restarts:
        return (
            f"resid_pre at visit {layer.visit_index} is the previous visit's resid_post, which the frontend "
            "writes instead; the next attention inputs are formed there"
        )
    return None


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
