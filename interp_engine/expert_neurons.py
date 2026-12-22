"""Per-expert MoE neurons, client side: capture ``(expert, unit)`` activations off a vLLM model.

Helpers beside :meth:`VLLMModel.capture` for the MoE points -- ``expert_act.L``,
``expert_indices.L``, ``expert_weights.L``, and the pre-activations ``expert_gate.L`` / ``expert_up.L``
-- which are canonical points served on both backends
(:mod:`interp_engine.vllm_capture.moe_experts` has the vLLM mechanism, :func:`eager_expert_acts` the
eager one). What is here is what a plain ``capture`` does not give: the whole decomposition per layer,
a few chosen ``(expert, unit)`` neurons selected on the worker, and a one-neuron steering spec.
``docs/USAGE.md`` (MoE expert neurons) has the usage and limits, ``docs/PERFORMANCE.md`` the
validation and cost.

``L`` is the layer coordinate every other point uses, so on a looped trunk (Inkling 2) it is the
*visit*: ``expert_act.30`` is physical layer 6 on its third pass.

    >>> model = load_model("thinkingmachines/Inkling-2-Mini", backend="vllm", enforce_eager=True)
    >>> layers = capture_experts(model, token_ids, [6, 18, 30])
    >>> d = layers[30]                      # ExpertDecomposition
    >>> d.indices.shape, d.acts.shape       # [T, 8], [T, 8, 1152]
    >>> neuron(d, expert=17, unit=301)      # [T], 0 where the token did not route to expert 17

A dashboard that wants one flat neuron index per layer uses ``expert * d_expert + unit``
(:func:`~interp_engine.vllm_capture.moe_experts.flat_neuron_ids`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import torch

from interp_engine.address import Address
from interp_engine.vllm_capture.moe_experts import (
    EXPERT_POINTS,
    ExpertDecomposition,
    flat_neuron_ids,
    neuron,
    to_dense,
)

__all__ = [
    "EXPERT_POINTS",
    "ExpertDecomposition",
    "acapture_expert_neurons",
    "acapture_experts",
    "aexpert_shape",
    "capture_expert_neurons",
    "capture_experts",
    "expert_neuron_steering",
    "expert_neuron_vector",
    "expert_shape",
    "flat_neuron_ids",
    "neuron",
    "to_dense",
]


async def acapture_experts(
    model: Any, prompt_token_ids: Sequence[int], layers: Sequence[int]
) -> dict[int, ExpertDecomposition]:
    """One forward of ``prompt_token_ids``; ``{layer: ExpertDecomposition}`` over its prompt rows.

    ``model`` is a :class:`~interp_engine.vllm_backend.VLLMModel` on a hooked (``enforce_eager=True``)
    engine. Refused by the worker, at registration, on a block it cannot rebuild (see
    :mod:`interp_engine.vllm_capture.moe_experts` for which those are).
    """
    from vllm import SamplingParams  # pyright: ignore[reportMissingImports]

    from interp_engine.vllm_capture._payload import decode_capture_payload

    if getattr(model, "_use_static_capture", lambda: False)():
        raise NotImplementedError("expert neurons need hooked capture (enforce_eager=True), not static taps")
    await model._ensure_engine()
    pts = [str(Address(name, int(layer))) for layer in layers for name in EXPERT_POINTS]
    # (gate and up ride the same rebuild as expert_act, so asking for them costs memory, not a GEMM)
    rid = model._new_request_id("np-experts")
    await model.engine.collective_rpc("register_capture", args=(rid, pts))
    try:
        await model._run_one(
            model._prompt(prompt_token_ids, private_kv_for=rid),
            SamplingParams(max_tokens=1, temperature=0.0),
            request_id=rid,
        )
    finally:
        payloads = await model.engine.collective_rpc("collect_request", args=(rid,))
    payload = payloads[0] if isinstance(payloads, list | tuple) else payloads
    got = decode_capture_payload(payload)
    n = len(prompt_token_ids)
    out: dict[int, ExpertDecomposition] = {}
    for layer in layers:
        parts = {name: got.get(Address(name, int(layer))) for name in EXPERT_POINTS}
        missing = [k for k, v in parts.items() if v is None]
        if missing:
            raise RuntimeError(f"vLLM captured no rows for {missing} at layer {layer}")
        rows = {k: v[:n] for k, v in parts.items()}  # type: ignore[index]
        out[int(layer)] = ExpertDecomposition(
            indices=rows["expert_indices"].long(),
            weights=rows["expert_weights"],
            acts=rows["expert_act"],
            gate=rows["expert_gate"],
            up=rows["expert_up"],
        )
    return out


async def acapture_expert_neurons(
    model: Any, prompt_token_ids: Sequence[int], neurons: dict[int, Sequence[tuple[int, int]]]
) -> dict[int, torch.Tensor]:
    """Only the neurons asked for: ``{layer: [(expert, unit), ...]}`` -> ``{layer: [tokens, n]}``.

    Each column is that neuron's activation where the token routed to its expert and 0 where it did
    not -- the column :func:`to_dense` would give, without building the ``n_experts * d_expert`` basis
    or sending ``[tokens, top_k, d_expert]`` to the host. The selection is made on the worker, so what
    crosses the process boundary is ``tokens * n`` values.
    """
    from vllm import SamplingParams  # pyright: ignore[reportMissingImports]

    from interp_engine.vllm_capture._payload import decode_capture_payload

    if getattr(model, "_use_static_capture", lambda: False)():
        raise NotImplementedError("expert neurons need hooked capture (enforce_eager=True), not static taps")
    selection: dict[int, list[int]] = {}
    for layer, pairs in neurons.items():
        n_experts, d_expert = await aexpert_shape(model, int(layer))
        flat = []
        for expert, unit in pairs:
            if not (0 <= expert < n_experts and 0 <= unit < d_expert):
                raise ValueError(f"neuron ({expert}, {unit}) is outside {n_experts} experts x {d_expert} units")
            flat.append(int(expert) * d_expert + int(unit))
        selection[int(layer)] = flat
    pts = [str(Address("expert_act", layer)) for layer in selection]
    rid = model._new_request_id("np-expert-neurons")
    await model.engine.collective_rpc("register_expert_selection", args=(rid, selection))
    await model.engine.collective_rpc("register_capture", args=(rid, pts))
    try:
        await model._run_one(
            model._prompt(prompt_token_ids, private_kv_for=rid),
            SamplingParams(max_tokens=1, temperature=0.0),
            request_id=rid,
        )
    finally:
        payloads = await model.engine.collective_rpc("collect_request", args=(rid,))
    payload = payloads[0] if isinstance(payloads, list | tuple) else payloads
    got = decode_capture_payload(payload)
    n = len(prompt_token_ids)
    out: dict[int, torch.Tensor] = {}
    for layer in selection:
        rows = got.get(Address("expert_act", layer))
        if rows is None:
            raise RuntimeError(f"vLLM captured no rows for expert_act at layer {layer}")
        out[layer] = rows[:n]
    return out


def capture_expert_neurons(
    model: Any, prompt_token_ids: Sequence[int], neurons: dict[int, Sequence[tuple[int, int]]]
) -> dict[int, torch.Tensor]:
    """Sync twin of :func:`acapture_expert_neurons`."""
    from interp_engine.sync import SyncModel, sync_model

    sync = model if isinstance(model, SyncModel) else sync_model(model)
    return sync._runner.run(
        acapture_expert_neurons(sync._model, prompt_token_ids, neurons), what="capture_expert_neurons()"
    )


def capture_experts(
    model: Any, prompt_token_ids: Sequence[int], layers: Sequence[int]
) -> dict[int, ExpertDecomposition]:
    """Sync twin of :func:`acapture_experts`, for a model from ``load_model`` (a ``SyncModel``) or a ``VLLMModel``."""
    from interp_engine.sync import SyncModel, sync_model

    sync = model if isinstance(model, SyncModel) else sync_model(model)
    return sync._runner.run(acapture_experts(sync._model, prompt_token_ids, layers), what="capture_experts()")


# --- steering one neuron ---------------------------------------------------------------------------


async def aexpert_shape(model: Any, layer: int) -> tuple[int, int]:
    """``(n_experts, d_expert)`` of the MoE block at ``layer``: the neuron basis a steering vector at
    ``expert_act`` spans is ``n_experts * d_expert`` wide."""
    await model._ensure_engine()
    got = await model.engine.collective_rpc("expert_shape", args=(int(layer),))
    n_experts, d_expert = got[0] if isinstance(got, list | tuple) and isinstance(got[0], list | tuple) else got
    return int(n_experts), int(d_expert)


def expert_shape(model: Any, layer: int) -> tuple[int, int]:
    """Sync twin of :func:`aexpert_shape`."""
    from interp_engine.sync import SyncModel, sync_model

    sync = model if isinstance(model, SyncModel) else sync_model(model)
    return sync._runner.run(aexpert_shape(sync._model, layer), what="expert_shape()")


def expert_neuron_vector(n_experts: int, d_expert: int, expert: int, unit: int) -> torch.Tensor:
    """The one-hot vector over the flat neuron basis that picks out ``(expert, unit)``."""
    if not (0 <= expert < n_experts and 0 <= unit < d_expert):
        raise ValueError(f"neuron ({expert}, {unit}) is outside {n_experts} experts x {d_expert} units")
    v = torch.zeros(n_experts * d_expert)
    v[expert * d_expert + unit] = 1.0
    return v


def expert_neuron_steering(
    layer: int,
    expert: int,
    unit: int,
    shape: tuple[int, int],
    *,
    scale: float | None = None,
    add: float | None = None,
    clamp: tuple[float | None, float | None] | None = None,
) -> Any:
    """A :class:`~interp_engine.steer_specs.SteeringSpec` on one MoE neuron, ``expert_act.{layer}``.

    Exactly one of: ``scale`` multiplies the neuron's activation (``0`` is zero-ablation), ``add`` adds
    a constant to it, ``clamp`` clamps it into ``(min, max)``. ``shape`` is :func:`expert_shape`'s.
    Only tokens routed to ``expert`` change, because only they ran it; the change reaches the block's
    output through the down projection and the routing weight, as the kernel would have carried it.

        >>> shape = expert_shape(model, 6)
        >>> spec = expert_neuron_steering(6, expert=17, unit=301, shape=shape, scale=0.0)
        >>> model.capture(tokens, ["resid_post.12"], steering_spec=spec)
    """
    from interp_engine.steer_specs import (
        AddSpec,
        LayerSteeringSpec,
        OrthogonalDecompSpec,
        ProjectionCapSpec,
        SteeringSpec,
    )

    given = [x is not None for x in (scale, add, clamp)]
    if sum(given) != 1:
        raise ValueError("give exactly one of scale=, add=, clamp=")
    v = expert_neuron_vector(*shape, expert, unit)
    if scale is not None:
        op: Any = OrthogonalDecompSpec(vector=v, coeff=float(scale))
    elif add is not None:
        op = AddSpec(vector=v, scale=float(add))
    else:
        lo, hi = clamp  # type: ignore[misc]
        op = ProjectionCapSpec(vector=v, min=lo, max=hi)
    return SteeringSpec(layers={int(layer): LayerSteeringSpec(operations=[op])}, point="expert_act")


# --- the transformers reference (what the eager backend would serve) -------------------------------


def _hf_gate_up_fn(experts: Any) -> tuple[Any, int]:
    """``(fn(expert, rows) -> [rows, 2 * d_expert], d_expert)``: transformers' first GEMM for one expert."""
    weight = experts.gate_up_proj
    transposed = bool(getattr(experts, "is_transposed", False))
    bias = getattr(experts, "gate_up_proj_bias", None)
    d_expert = weight.shape[-1 if transposed else 1] // 2

    def fn(e: int, rows: torch.Tensor) -> torch.Tensor:
        w = weight[e].T if transposed else weight[e]
        return torch.nn.functional.linear(rows, w, None if bias is None else bias[e])

    return fn, d_expert


def hf_gate_up_interleaved(experts: Any) -> bool:
    """Whether transformers' experts lay gate and up out interleaved (``_apply_gate`` reads ``0::2`` /
    ``1::2``: Inkling 2, gpt-oss) rather than every gate column before every up column.

    Found by asking the experts' own activation, not by name: every gated activation served here is 0
    where its gate is 0, so the layout is the one whose zeroed gate columns zero the output.
    """
    cached = experts.__dict__.get("_ie_interleaved")
    if cached is not None:
        return cached
    if not hasattr(experts, "_apply_gate"):
        experts.__dict__["_ie_interleaved"] = False
        return False
    _, d = _hf_gate_up_fn(experts)
    gen = torch.Generator().manual_seed(0)
    # On the experts' own device: a kernel-backed activation (a hub silu on CUDA) has no CPU kernel.
    probe = (torch.rand(4, 2 * d, generator=gen) + 0.5).to(experts.gate_up_proj.device)

    def zero_where_gates_zero(gate_columns: slice) -> bool:
        z = probe.clone()
        z[:, gate_columns] = 0
        return experts._apply_gate(z).abs().max().item() == 0

    # Stacked first: zeroing the first half silences a stacked block entirely but leaves an interleaved
    # one's last units running, whereas zeroing the even columns of a stacked block with an odd width
    # silences it too (unit u's gate is even for even u, its up even for odd u).
    if zero_where_gates_zero(slice(0, d)):
        interleaved = False
    elif zero_where_gates_zero(slice(0, None, 2)):
        interleaved = True
    else:
        raise ValueError(
            f"{type(experts).__name__}._apply_gate: cannot tell whether gate and up are interleaved, so "
            "expert_gate / expert_up cannot be split from its gate_up_proj"
        )
    experts.__dict__["_ie_interleaved"] = interleaved
    return interleaved


def hf_experts_gate_up(experts: Any, x: torch.Tensor, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(gate, up)``, each ``[tokens, top_k, d_expert]`` in ``x``'s dtype: each slot's expert's two
    projections before the activation, from transformers' own fused experts (``expert_gate`` /
    ``expert_up``)."""
    from interp_engine.vllm_capture.moe_experts import _per_expert

    fn, d_expert = _hf_gate_up_fn(experts)
    full = _per_expert(x, indices.long(), 2 * d_expert, fn, x.dtype)
    if hf_gate_up_interleaved(experts):
        return full[..., 0::2].contiguous(), full[..., 1::2].contiguous()
    gate, up = full.chunk(2, dim=-1)
    return gate.contiguous(), up.contiguous()


def hf_experts_acts(experts: Any, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """``[tokens, top_k, d_expert]``: each slot's expert's hidden activation, from transformers' own
    fused experts, in ``x``'s dtype.

    ``gate_up_proj`` is ``[E, 2 * d_expert, d_model]``, or ``[E, d_model, 2 * d_expert]`` where
    transformers marks it transposed (gpt-oss), with ``gate_up_proj_bias`` added where there is one.
    The activation is the experts' own ``_apply_gate`` where they have one (interleaved gate/up:
    Inkling 2, gpt-oss), else ``act_fn(gate) * up`` on gate rows then up rows.
    """
    from interp_engine.vllm_capture.moe_experts import _per_expert

    weight = experts.gate_up_proj
    transposed = bool(getattr(experts, "is_transposed", False))
    bias = getattr(experts, "gate_up_proj_bias", None)
    d_expert = weight.shape[-1 if transposed else 1] // 2

    def fn(e: int, rows: torch.Tensor) -> torch.Tensor:
        w = weight[e].T if transposed else weight[e]
        gate_up = torch.nn.functional.linear(rows, w, None if bias is None else bias[e])
        if hasattr(experts, "_apply_gate"):
            return experts._apply_gate(gate_up.float())
        gate, up = gate_up.float().chunk(2, dim=-1)
        return experts.act_fn(gate) * up

    return _per_expert(x, indices.long(), d_expert, fn, torch.float32).to(x.dtype)


def _eager_experts(model: Any, layer: int) -> Any:
    """The transformers experts module at ``layer``, refused where :func:`hf_experts_acts` cannot read it."""
    model.arch.moe_router(layer)  # a dense layer is refused with the router's own message
    experts = getattr(model.arch.mlp_module(layer), "experts", None)
    weight = getattr(experts, "gate_up_proj", None)
    if not isinstance(weight, torch.Tensor) or weight.dim() != 3:
        raise ValueError(
            f"expert_act on layer {layer} ({model.arch.architecture}) needs transformers' fused experts "
            f"(experts.gate_up_proj [n_experts, 2 * d_expert, d_model]); {type(experts).__name__} has none"
        )
    if not weight.is_floating_point():
        raise ValueError(
            f"expert_act on layer {layer} ({model.arch.architecture}): the experts are still packed "
            f"({weight.dtype}); load the model dequantized (for gpt-oss, Mxfp4Config(dequantize=True))"
        )
    if not (hasattr(experts, "act_fn") or hasattr(experts, "_apply_gate")):
        raise ValueError(
            f"expert_act on layer {layer} ({model.arch.architecture}): {type(experts).__name__} has neither "
            "act_fn nor _apply_gate, so the eager rebuild cannot tell what its activation is"
        )
    return experts


def eager_expert_act_refusal(model: Any, layer: int) -> str | None:
    """Why the eager backend cannot serve ``expert_act`` at ``layer``, or None when it can."""
    try:
        _eager_experts(model, layer)
    except (ValueError, AttributeError) as exc:
        return str(exc)
    return None


@contextmanager
def eager_expert_acts(
    model: Any, layers: Sequence[int], *, detach: bool = True
) -> Iterator[Mapping[int, torch.Tensor]]:
    """``expert_act`` on the eager backend, for forwards run inside this context.

    A pre-hook on each layer's experts module reads the routing transformers already chose (its
    ``top_k_index`` argument) and rebuilds the activation from the experts' own weights, as the vLLM
    worker does from vLLM's. Yields ``{layer: [tokens, top_k, d_expert]}``, flat over the batch;
    ``capture`` restores the batch axis. Empty ``layers`` installs nothing.
    """
    with eager_expert_points(model, [Address("expert_act", int(layer)) for layer in layers], detach=detach) as got:
        yield _ByLayer(got)


class _ByLayer(Mapping[int, torch.Tensor]):
    """A live ``{layer: tensor}`` view of one point's ``{address: tensor}`` store."""

    def __init__(self, store: dict[Address, torch.Tensor]) -> None:
        self.store = store

    def __getitem__(self, layer: int) -> torch.Tensor:
        return self.store[Address("expert_act", int(layer))]

    def __iter__(self) -> Iterator[int]:
        return (int(a.layer) for a in self.store)  # type: ignore[arg-type]

    def __len__(self) -> int:
        return len(self.store)


#: The expert points the eager backend rebuilds at the experts module (the routing ones are hooked).
EAGER_REBUILT_EXPERT_POINTS = frozenset({"expert_act", "expert_gate", "expert_up"})


@contextmanager
def eager_expert_points(
    model: Any, addresses: Sequence[Address], *, detach: bool = True, on_read: Callable[[], None] | None = None
) -> Iterator[dict[Address, torch.Tensor]]:
    """:func:`eager_expert_acts` for any of ``expert_act`` / ``expert_gate`` / ``expert_up``: yields
    ``{address: [tokens, top_k, d_expert]}``. The gate and up come from the same GEMM the activation is
    computed from, run once per layer whichever of the three are asked for. ``on_read`` is called each time
    a layer's points are stored, and may raise to end the forward."""
    store: dict[Address, torch.Tensor] = {}
    wanted: dict[int, set[str]] = {}
    for a in addresses:
        if a.name not in EAGER_REBUILT_EXPERT_POINTS or a.layer is None:
            raise ValueError(f"not an eager-rebuilt expert point: {a}")
        wanted.setdefault(int(a.layer), set()).add(a.name)
    if not wanted:
        yield store
        return
    handles = []
    for experts, by_call in _experts_by_call(model, sorted(wanted)).items():

        def _pre(_m, args, kwargs, experts=experts, by_call=by_call, calls=[0]):  # noqa: ANN001, B006
            call, calls[0] = calls[0], calls[0] + 1
            layer = by_call.get(call if None not in by_call else None)
            if layer is None:
                return  # another pass of a looped core layer, which nobody asked for
            x, idx, _ = _experts_call(args, kwargs)
            names = wanted[layer]
            if any(Address(n, layer) in store for n in names):
                raise ValueError(f"layer {layer}'s experts ran twice in one forward pass")
            got: dict[str, torch.Tensor] = {}
            if "expert_act" in names:
                got["expert_act"] = hf_experts_acts(experts, x, idx)
            if names & {"expert_gate", "expert_up"}:
                got["expert_gate"], got["expert_up"] = hf_experts_gate_up(experts, x, idx)
            for n in names:
                store[Address(n, layer)] = got[n].detach().clone() if detach else got[n]
            if on_read is not None:
                on_read()

        handles.append(experts.register_forward_pre_hook(_pre, with_kwargs=True))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


def _experts_by_call(model: Any, layers: Sequence[int]) -> dict[Any, dict[int | None, int]]:
    """``{experts module: {call: layer}}`` for ``layers``, refusing any the eager rebuild cannot serve.

    On a looped trunk a core layer's experts run once per pass, and a visit index names one of those
    calls (``slot.occurrence``); everywhere else the key is None, one call per forward.
    """
    loop = model.arch.loop
    out: dict[Any, dict[int | None, int]] = {}
    for layer in sorted(set(layers)):
        reason = eager_expert_act_refusal(model, layer)
        if reason is not None:
            raise ValueError(reason)
        experts = _eager_experts(model, layer)
        occurrence = None
        if loop is not None:
            slot = model.arch.slot_for(layer)
            occurrence = slot.occurrence if loop.in_core(slot.block) else None
        out.setdefault(experts, {})[occurrence] = layer
    return out


def _experts_call(args: tuple, kwargs: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``(x [T, d_model], indices [T, top_k], weights [T, top_k] or None)`` from a call of transformers'
    experts: ``(hidden_states, top_k_index, top_k_weights)``, or gpt-oss's own
    ``(hidden_states, router_indices, routing_weights)``."""
    x = args[0] if args else kwargs["hidden_states"]
    idx = args[1] if len(args) > 1 else kwargs.get("top_k_index", kwargs.get("router_indices"))
    w = args[2] if len(args) > 2 else kwargs.get("top_k_weights", kwargs.get("routing_weights"))
    if idx is None:
        raise ValueError("the experts were called without their routing indices")
    x = x.reshape(-1, x.shape[-1])
    idx = idx.reshape(x.shape[0], -1).long()
    if w is not None:
        w = w.reshape(x.shape[0], -1)
        if w.shape[-1] != idx.shape[-1]:  # dense [T, n_experts] scores: keep the routed slots'
            w = w.gather(-1, idx)
    return x, idx, w


class _HFExperts:
    """The two things :class:`~interp_engine.vllm_capture.moe_experts.ExpertWrite` asks of a block --
    one expert's activation and one expert's down projection -- from transformers' fused experts."""

    output_scale = 1.0  # transformers folds any routed scaling into the routing weights it passes in

    def __init__(self, experts: Any) -> None:
        self.experts = experts
        self.transposed = bool(getattr(experts, "is_transposed", False))
        down = experts.down_proj
        self.d_model = int(down.shape[-1] if self.transposed else down.shape[1])

    def act(self, expert: int, x: torch.Tensor) -> torch.Tensor:
        return hf_experts_acts(self.experts, x, torch.full((x.shape[0], 1), expert, device=x.device))[:, 0]

    def down_delta(self, expert: int, delta: torch.Tensor) -> torch.Tensor:
        w = self.experts.down_proj[expert]
        w = w.T if self.transposed else w  # [d_model, d_expert]
        return torch.nn.functional.linear(delta.to(w.dtype), w)


def eager_expert_write(model: Any, layer: int, specs: list[dict], keep: Any) -> tuple[Any, Any, Any]:
    """``(experts module, pre hook, forward hook)`` that steer ``expert_act.{layer}`` on the eager backend.

    The same correction the vLLM worker adds (:class:`~interp_engine.vllm_capture.moe_experts.ExpertWrite`):
    the ops run on the routed activations of the experts their vectors touch, and the change reaches the
    experts' output through each slot's routing weight and its expert's down projection, so a steer here
    and a steer there are one computation. ``specs`` are worker-form dicts
    (:func:`~interp_engine.steer_specs.steering_spec_to_worker_specs`); ``keep(n_rows, device)`` gives the
    per-row multiplier the position mask asks for, or None.
    """
    from interp_engine.vllm_capture.moe_experts import ExpertWrite

    reason = eager_expert_act_refusal(model, layer)
    if reason is not None:
        raise ValueError(f"cannot steer expert_act.{layer}: {reason}")
    (experts, by_call), *_ = _experts_by_call(model, [layer]).items()
    occurrence = next(iter(by_call))
    hf = _HFExperts(experts)
    weight = experts.gate_up_proj
    n_experts = int(weight.shape[0])
    d_expert = int(weight.shape[-1 if hf.transposed else 1]) // 2
    write = ExpertWrite(specs, n_experts, d_expert, weight.device)
    pending: list[torch.Tensor | None] = [None]
    calls = [0]

    def _pre(_m, args, kwargs):  # noqa: ANN001
        pending[0] = None
        call, calls[0] = calls[0], calls[0] + 1
        if occurrence is not None and call % model.arch.loop.passes != occurrence:
            return
        x, idx, w = _experts_call(args, kwargs)
        if w is None:
            raise ValueError(f"steering expert_act.{layer}: the experts were called without routing weights")
        with torch.no_grad():
            slots = write.slots(idx)
            delta = write.delta(write.support_acts(hf, x, slots), slots)  # pyright: ignore[reportArgumentType]
            rows = keep(x.shape[0], x.device)
            if rows is not None:
                delta = delta * rows.view(-1, 1, 1)
            pending[0] = write.correction(hf, delta, slots, w)  # pyright: ignore[reportArgumentType]

    def _post(_m, _args, _kwargs, output):  # noqa: ANN001
        correction, pending[0] = pending[0], None
        if correction is None:
            return None
        out = output[0] if isinstance(output, tuple) else output
        new = out + correction.reshape(out.shape).to(out.dtype)
        return (new, *output[1:]) if isinstance(output, tuple) else new

    return experts, _pre, _post


def hf_expert_decomposition(block: Any, hidden_states: torch.Tensor) -> ExpertDecomposition:
    """The same tensors from a transformers sparse block, by its own router and its own weights.

    For the 3-D experts layout transformers 5 uses across Mixtral / Qwen-MoE / OLMoE / PhiMoE
    (``experts.gate_up_proj [E, 2 * d_expert, d_model]``, gate first, ``experts.act_fn``) and a router
    returning ``(logits, weights, indices)``. It is the reference the vLLM capture is validated
    against (``benchmarks/moe_expert_neurons.py``), and the shape an eager implementation would take.
    """
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    _, weights, indices = block.gate(x)
    acts = hf_experts_acts(block.experts, x, indices)
    gate, up = hf_experts_gate_up(block.experts, x, indices)
    return ExpertDecomposition(indices=indices.long(), weights=weights.float(), acts=acts, gate=gate, up=up)
