"""Additive steering as write-hooks, for the single-request path.

The modifier factory here is shared: :mod:`~interp_engine.vllm_capture.requests` builds the
same closures per request and folds them into its combined hooks, so the arithmetic a steer
performs is defined once regardless of which path installs it.
"""

from __future__ import annotations

from typing import Any

import torch

from interp_engine.steer_specs import SteerMethod, steer_method, subspace_patch_basis
from interp_engine.vllm_capture._tree import _attn_out_proj, _get_layers, _worker_model, absent_point_reason
from interp_engine.vllm_capture.moe_experts import EXPERT_POINTS, install_global_expert_write

# --- worker-side steering (additive write-hooks) -----------------------------


def _one_stream(modify, stream: int):
    """Confine a modifier's delta to one stream of a ``[tokens, streams, width]`` point.

    The whole delta arithmetic is shared with the single-stream case rather than reimplemented per
    op: every op reduces over the last axis only, so run against the stack it already produces a
    per-stream answer, and restricting *which* stream is written is a scatter afterwards. That also
    keeps ``projection_cap`` and ``orthogonal`` meaning what they say -- the projection is taken
    against the stream being steered, not against a collapse of all of them.

    Refuses a 2-D point rather than steering it as if the coordinate had not been given: a caller who
    named a stream on a tensor that has none has the wrong point, and silently ignoring a selector is
    how a correct-looking tensor answers a question nobody asked.
    """

    def _modify(full: torch.Tensor) -> torch.Tensor:
        if full.dim() < 3:
            raise ValueError(
                f"stream={stream} was given for a point whose activations are {tuple(full.shape)}, "
                "which has no stream axis: only the residual points of a hyper-connection trunk carry "
                "one. Drop the coordinate, or steer resid_streams."
            )
        if not 0 <= stream < full.shape[-2]:
            raise ValueError(f"stream={stream} is out of range for {full.shape[-2]} residual streams")
        # `modify` may return anything broadcastable to `full` (a bare `[width]` for the add op, a
        # per-stream `[tokens, streams, width]` for the projections), so it is broadcast out before
        # one stream of it is kept.
        broadcast = torch.zeros_like(full) + modify(full)
        delta = torch.zeros_like(full)
        delta[..., stream, :] = broadcast[..., stream, :]
        return delta

    return _modify


def _make_steer_modifiers(specs: list[dict], dev, dt):
    """One ``modify`` for every op at one site, applied in order as eager applies a layer's ops.

    Each op reads the residual the ops before it wrote, and the delta returned is their sum, so a
    site that holds one write slot still carries all of them.
    """
    mods = [_make_steer_modifier(s, dev, dt) for s in specs]
    if len(mods) == 1:
        return mods[0]

    def _modify_all(full: torch.Tensor) -> torch.Tensor:
        total = mods[0](full)
        out = full + total
        for modify in mods[1:]:
            delta = modify(out)
            out = out + delta
            total = total + delta
        return total

    return _modify_all


def _make_steer_modifier(spec: dict, dev, dt):
    """Return ``modify(full_resid) -> delta`` (the tensor to ADD to the residual).

    ``op`` is a :class:`~interp_engine.steer_specs.SteerMethod`. ``additive`` -> constant
    ``coeff*vector`` (broadcast). ``projection_cap`` -> clamp the residual's projection onto
    ``vector`` into ``[min, max]`` by adding ``(clamp(proj)-proj)*unit_vector``. ``orthogonal`` ->
    rescale the projection onto ``vector`` by ``coeff`` (``h -> (I-P)h + coeff*P h``) by adding
    ``(coeff-1)*proj*unit_vector``, matching the eager ``OrthogonalProjector``. ``norm_scaled_add``,
    ``ablate`` and ``swap`` are the lens's writes, as ``interp_engine.steer`` computes them.
    ``subspace_patch`` takes a ``(2, d)`` ``vector`` and exchanges the residual's two coordinates in
    its span, as ``interp_engine.steer.subspace_patch_delta`` does.

    ``spec["stream"]`` restricts the delta to one residual stream of a hyper-connection trunk; see
    :func:`_one_stream`. Absent or None, every op broadcasts across the stream axis, which is the
    right default for a point that has no such axis and the only sane one for a point that does --
    the alternative would be to pick a stream on the caller's behalf.
    """
    op = steer_method(spec.get("op", SteerMethod.ADDITIVE))
    vec = torch.tensor(spec["vector"], dtype=torch.float32)
    stream = spec.get("stream")
    if stream is not None:
        return _one_stream(_make_steer_modifier({**spec, "stream": None}, dev, dt), int(stream))

    # Compute norms, projections, and scaling in fp32 before casting deltas back to the residual
    # dtype: in fp16, `1e-12` underflows to 0 (causing 0/0 NaNs) and intermediate norms/products
    # overflow 65504 even when the final delta fits cleanly. Matches `steer.py` and `static_program.py`.
    match op:
        case SteerMethod.ADDITIVE:
            delta = (vec * float(spec["coeff"])).to(dev, dt)

            def _modify_add(_full: torch.Tensor) -> torch.Tensor:
                return delta

            return _modify_add

        case SteerMethod.ORTHOGONAL:
            unit = (vec / torch.linalg.vector_norm(vec).clamp_min(1e-12)).to(dev)
            coeff = float(spec["coeff"])

            def _modify_orthogonal(full: torch.Tensor) -> torch.Tensor:
                proj = (full.to(torch.float32) * unit).sum(dim=-1, keepdim=True)  # [T,1]
                return ((coeff - 1.0) * proj * unit).to(full.dtype)

            return _modify_orthogonal

        case SteerMethod.PROJECTION_CAP:
            unit = (vec / torch.linalg.vector_norm(vec).clamp_min(1e-12)).to(dev)
            lo = spec.get("min")
            hi = spec.get("max")

            def _modify_projection_cap(full: torch.Tensor) -> torch.Tensor:
                proj = (full.to(torch.float32) * unit).sum(dim=-1, keepdim=True)  # [T,1]
                capped = proj
                if lo is not None:
                    capped = torch.clamp(capped, min=float(lo))
                if hi is not None:
                    capped = torch.clamp(capped, max=float(hi))
                return ((capped - proj) * unit).to(full.dtype)

            return _modify_projection_cap

        # The lens's three writes, in the expressions `interp_engine.steer` gives them
        # (`norm_scaled_add_delta`, `ablate_delta`, `swap_delta`); `tests/test_steer_math_parity.py`
        # holds the two sides together.
        case SteerMethod.NORM_SCALED_ADD:
            vec_dev = vec.to(dev)
            eps = float(spec.get("eps", 1e-12))
            strength = float(spec["coeff"])
            max_frac = float(spec.get("max_fraction", 1.0))

            def _modify_norm_scaled_add(full: torch.Tensor) -> torch.Tensor:
                h = full.to(torch.float32)
                scale = torch.linalg.vector_norm(h, dim=-1, keepdim=True)
                injected = (strength * scale) * vec_dev
                injected_norm = torch.linalg.vector_norm(injected, dim=-1, keepdim=True)
                max_norm = max_frac * scale
                clamp = torch.where(
                    injected_norm > max_norm,
                    max_norm / injected_norm.clamp_min(eps),
                    torch.ones_like(injected_norm),
                )
                return (injected * clamp).to(full.dtype)

            return _modify_norm_scaled_add

        case SteerMethod.ABLATE:
            unit = (vec / torch.linalg.vector_norm(vec).clamp_min(float(spec.get("eps", 1e-12)))).to(dev)

            def _modify_ablate(full: torch.Tensor) -> torch.Tensor:
                proj = (full.to(torch.float32) * unit).sum(dim=-1, keepdim=True)
                return (-(proj * unit)).to(full.dtype)

            return _modify_ablate

        case SteerMethod.SWAP:
            eps = float(spec.get("eps", 1e-12))
            source_unit = (vec / torch.linalg.vector_norm(vec).clamp_min(eps)).to(dev)
            target = torch.tensor(spec["target"], dtype=torch.float32)
            target_unit = (target / torch.linalg.vector_norm(target).clamp_min(eps)).to(dev)

            def _modify_swap(full: torch.Tensor) -> torch.Tensor:
                coefficient = (full.to(torch.float32) * source_unit).sum(dim=-1, keepdim=True)
                return (coefficient * (target_unit - source_unit)).to(full.dtype)

            return _modify_swap

        case SteerMethod.SUBSPACE_PATCH:
            # `subspace_patch_delta`'s expression, with the pseudoinverse taken once per spec rather
            # than per forward. V⁺ and not Vᵀ: the pair is not orthonormal, and the transpose puts the
            # exchanged coordinates somewhere else while the update still lies in the span, so the
            # mistake would not show. fp32 throughout, cast back for the add.
            basis, inverse = subspace_patch_basis(spec["vector"])
            basis, inverse = basis.to(dev), inverse.to(dev)
            patch_coeff = float(spec.get("coeff", 1.0))

            def _modify_subspace_patch(full: torch.Tensor) -> torch.Tensor:
                coordinates = full.to(torch.float32) @ inverse
                return ((patch_coeff * coordinates.flip(-1) - coordinates) @ basis).to(full.dtype)

            return _modify_subspace_patch


def worker_install_steering(worker: object, specs: list[dict]) -> None:
    """Install steering write-hooks on the worker model, replacing those an earlier call installed.

    A global lens intervention (``worker_install_lens_intervention``) installed beside them is kept;
    :func:`worker_clear_steering` removes both.

    ``specs`` items: ``{"layer": int, "point": "resid_post"|"resid_pre"|"z"|"expert_act",
    "op": a SteerMethod value, "vector": list[float], and op args ("coeff" for
    additive and orthogonal; "min"/"max" for projection_cap)}``. Applied to all token positions.
    Single request-locked use (no per-request demux). Requires enforce_eager.

    ``expert_act`` takes the per-request write's vector (the flat ``n_experts * d_expert`` neuron basis)
    and arithmetic (:class:`~interp_engine.vllm_capture.moe_experts.ExpertWrite`), and is refused where
    a per-request steer of it would be. A layer's ``expert_act`` specs are applied in order, as one write.

    All or nothing: a call that raises leaves none of its own hooks in place (the earlier call's are
    already gone).
    """
    previous = getattr(worker, "_np_steering_own", [])
    for h in previous:
        h.remove()
    replaced = {id(h) for h in previous}
    kept = [h for h in getattr(worker, "_np_steering", []) if id(h) not in replaced]
    worker._np_steering = kept  # type: ignore[attr-defined]
    worker._np_steering_own = []  # type: ignore[attr-defined]
    model = _worker_model(worker)
    param = next(model.parameters())
    dev, dt = param.device, param.dtype
    handles: list = []
    try:
        _install_steering(worker, model, specs, dev, dt, handles)
    except BaseException:
        for h in handles:
            h.remove()
        raise
    worker._np_steering = kept + handles  # type: ignore[attr-defined]
    worker._np_steering_own = handles  # type: ignore[attr-defined]


def _install_steering(worker: object, model: torch.nn.Module, specs: list[dict], dev, dt, handles: list) -> None:  # noqa: ANN001
    layers = _get_layers(model)
    experts: dict[int, list[dict]] = {}

    for s in specs:
        point = s["point"]
        if point in EXPERT_POINTS:
            # The per-request gate, so the global form refuses exactly what a per-request steer would: the
            # routing points, a block the rebuild cannot read, a graph-replaying engine.
            from interp_engine.vllm_capture._tp import shard_write_spec
            from interp_engine.vllm_capture.requests import _write_site

            site = _write_site(worker, s)
            experts.setdefault(int(site.layer or 0), []).append(shard_write_spec(model, site, s))
            continue
        layer = layers[int(s["layer"])]
        modify = _make_steer_modifier(s, dev, dt)

        if point == "resid_post":
            # Fused layer output (hidden, residual); resid_post == hidden + residual.
            def _mk_post(mod):
                def _hook(_m, _a, output: Any):
                    # Re-bind after isinstance: pyright narrows `tuple` to `tuple[()]`.
                    if isinstance(output, tuple):
                        out: Any = output
                        residual = out[1] if len(out) > 1 else None
                        full = out[0] + residual if residual is not None else out[0]
                        return (out[0] + mod(full), *out[1:])
                    return output + mod(output)

                return _hook

            handles.append(layer.register_forward_hook(_mk_post(modify)))
        elif point == "resid_pre":
            # decoder layer forward(positions, hidden_states, residual)
            def _mk_pre(mod):
                def _pre(_m, args: Any):
                    residual = args[2] if len(args) > 2 else None
                    full = args[1] + residual if residual is not None else args[1]
                    return (args[0], args[1] + mod(full), *args[2:])

                return _pre

            handles.append(layer.register_forward_pre_hook(_mk_pre(modify)))
        elif point == "z":
            # z == input to o_proj, where one is called. Asked per layer because a family can fuse
            # the projection away (DeepSeek-V4, every platform), and there the pre-hook below would
            # install on a module the kernel never calls -- a steer that silently does nothing,
            # which is the one outcome worse than refusing to steer.
            if (reason := absent_point_reason(model, "z", layer)) is not None:
                raise ValueError(f"vLLM cannot steer 'z' on layer {int(s['layer'])}: {reason}")

            # The arg IS the full tensor, so the delta needs no slicing.
            def _mk_z(mod):
                def _pre(_m, args):
                    return (args[0] + mod(args[0]), *args[1:])

                return _pre

            handles.append(_attn_out_proj(layer).register_forward_pre_hook(_mk_z(modify)))
        else:
            raise ValueError(f"Unsupported steering point {point!r}")

    for layer_index, group in experts.items():
        handles.append(install_global_expert_write(model, layer_index, group, dev))


def worker_clear_steering(worker: object) -> None:
    for h in getattr(worker, "_np_steering", []):
        h.remove()
    worker._np_steering = []  # type: ignore[attr-defined]
    worker._np_steering_own = []  # type: ignore[attr-defined]
