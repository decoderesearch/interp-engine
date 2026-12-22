"""Attention internals of a looped trunk (Inkling 2) on the vLLM worker: ``z``, ``value``, ``router_logits``
and the attention pattern, per visit.

vLLM's Inkling attention never calls a submodule for any of these. Its projection is one fused ``qkvr``
GEMM read through a bare ``linear`` call, the short convolutions, norms and clips of q/k/v run inside one
prologue kernel that writes k and v straight into the paged KV cache, the output gate is applied inside
the attention kernel, and the router is a weight handed to a routing kernel. So each point is formed here
from what the kernel consumed or produced, at the step the eager model forms it:

* ``z`` is the attention output before its sigmoid gate (what transformers' ``o_proj`` reads): the
  kernel's gated output divided by ``sigmoid(gate)``.
* ``value`` is the value after its short convolution and norm, read back out of the KV cache rows the
  prologue just wrote.
* ``router_logits`` is ``x @ gate.weight.T`` in fp32, on the MLP's input.
* The pattern is rebuilt from the clipped, scaled query, the cached keys, the hidden-state-conditioned
  relative position bias and the per-token sink logit, the way ``eager_attention_forward`` forms it.

Everything here runs inside ``_attention``'s eager break, so it runs on every forward, a replayed graph
included, and reads the forward's own attention metadata.
"""

from __future__ import annotations

from typing import Any

import torch

__all__ = [
    "INNER_TAP_NAMES",
    "LOOP_ATTN_ROLES",
    "loop_attn_payload",
    "looped_attention_pattern",
    "tap_router",
    "tapped_inner_attention",
]

#: The order the visit's attention tap is called with (see :func:`tapped_inner_attention`).
LOOP_ATTN_ROLES = ("q", "k", "v", "sinks", "rel", "positions")

#: The points read off a visit's own identity taps rather than a module of the physical layer.
INNER_TAP_NAMES = ("z", "value", "router_logits")

_ATTENTION_ARGS = (
    "positions",
    "q",
    "r",
    "gate",
    "sinks",
    "k",
    "v",
    "k_dynamic",
    "v_dynamic",
    "tau",
    "output",
    "pass_idx",
)


def wants(tap: torch.nn.Module) -> bool:
    """Whether anything listens on ``tap``: a hook, or a static wrap (which replaces ``forward``)."""
    return bool(tap._forward_hooks or tap._forward_pre_hooks) or "forward" in tap.__dict__


def _l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """transformers' ``Inkling2LoopL2Clip``: scale each head vector down to ``threshold`` if longer."""
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)


def _tau(tau: torch.Tensor | None, n: int) -> torch.Tensor | None:
    if tau is None:
        return None
    flat = tau.float().reshape(-1)
    return flat[:n] if flat.numel() >= n else None


def _live_rows(attn: Any, pass_idx: int, n: int) -> int:
    """How many of this forward's ``n`` rows are real tokens.

    A piecewise CUDA graph runs the forward padded up to its captured size (13 prompt tokens run as
    16), and the kernel's tensors carry the padding; the attention metadata says how many rows are
    live. Without this the pattern came back ``[heads, 16, 16]`` for a 13-token prompt. Eager forwards
    and decode-only graphs never pad a prefill, so there the answer is ``n``.
    """
    try:
        from vllm.forward_context import get_forward_context  # pyright: ignore[reportMissingImports]

        metadata = get_forward_context().attn_metadata
        layer_name, _ = attn._pass_cache(pass_idx)
        live = getattr(metadata.get(layer_name), "num_actual_tokens", None) if isinstance(metadata, dict) else None
    except Exception:  # noqa: BLE001 - no forward context (a profiling run, the CPU tests): nothing padded
        return n
    return min(n, int(live)) if live else n


def _cached_kv(attn: Any, pass_idx: int, n: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The ``[n, kv_heads, head_dim]`` key and value rows the prologue wrote for this forward's tokens."""
    from vllm.forward_context import get_forward_context  # pyright: ignore[reportMissingImports]

    metadata = get_forward_context().attn_metadata
    layer_name, kv_cache = attn._pass_cache(pass_idx)
    if not isinstance(metadata, dict) or kv_cache.numel() == 0 or layer_name not in metadata:
        return None
    md = metadata[layer_name]
    key_cache, value_cache = attn._split_kv_cache(kv_cache)
    slots = md.slot_mapping[:n].long()  # pyright: ignore[reportAttributeAccessIssue]
    block = key_cache.shape[1]
    # A warmup or padded forward hands slots that address nothing (-1, or whatever an unfilled
    # buffer holds): read slot 0 for those and zero the row, rather than index out of the cache.
    valid = (slots >= 0) & (slots < key_cache.shape[0] * block)
    safe = torch.where(valid, slots, torch.zeros_like(slots))
    blocks, offsets = safe // block, safe % block
    keep = valid.view(-1, 1, 1)
    keys = key_cache[blocks, offsets].float() * keep
    values = value_cache[blocks, offsets].float() * keep
    if keys.shape[0] < n:
        return None  # fewer slots than tokens: nothing this forward can be read against
    return keys, values


def tapped_inner_attention(attn: Any, original: Any, current_visit: Any, pinned: Any) -> Any:
    """``original`` (an attention module's bound ``_attention``), handing the visit's taps what it formed.

    ``current_visit`` returns the running :class:`~interp_engine.vllm_capture.loop.LoopVisit`, or None;
    ``pinned(visit)`` is a context that makes ``visit`` the running one.

    ``original`` is an eager break: under a breakable graph capture it is recorded as a Python call
    that replay makes again. The taps run inside that same call (its undecorated body plus theirs, as
    one break), so they run on replay too, with hooks installed after the graph was captured. The
    visit is read when the forward is *recorded* and bound into the call, because on replay the loop
    that sets it does not run; it is pinned while the taps run, so a static wrap on them picks the
    right visit's buffers.
    """
    body = getattr(original, "__wrapped__", None)
    run = (lambda *a, **kw: body(attn, *a, **kw)) if body is not None else original

    def _taps(visit: Any, a: dict) -> None:
        taps = visit.inner_taps
        want_z, want_v, want_attn = wants(taps["z"]), wants(taps["value"]), wants(visit.attn_tap)
        if not (want_z or want_v or want_attn):
            return
        pass_idx = int(a.get("pass_idx", 0) or 0)
        n = _live_rows(attn, pass_idx, a["output"].shape[0])
        output, gate = a["output"][:n], a["gate"][:n]
        if want_z:
            taps["z"]((output.float() / torch.sigmoid(gate.float())).to(output.dtype))
        if not (want_v or want_attn):
            return
        kv = _cached_kv(attn, pass_idx, n)
        if kv is None:
            return  # a profiling run: no metadata, nothing written to the cache
        k, v = kv
        if want_v:
            taps["value"](v.reshape(n, -1).to(output.dtype))
        if want_attn:
            heads, head_dim = attn.num_heads, attn.head_dim
            tau = None if attn.is_local else _tau(a.get("tau"), n)
            q = a["q"][:n].float().view(n, heads, head_dim) * attn.q_scale.float()
            q = _l2_clip(q, attn.qk_clip)
            r = a["r"][:n].float().view(n, heads, attn.d_rel) * attn.r_scale.float()
            r = _l2_clip(r, attn.rel_clip)
            if tau is not None:
                q, r = q * tau[:, None, None], r * tau[:, None, None]
            rel = r @ attn.rel_logits_proj.float()  # [n, heads, rel_extent]
            visit.attn_tap(q, k, v, a["sinks"][:n].float().view(n, heads), rel, a["positions"][:n])

    try:
        from vllm.compilation.breakable_cudagraph import (  # pyright: ignore[reportMissingImports]
            eager_break_during_capture,
        )
    except Exception:  # noqa: BLE001 - no vLLM (the CPU tests): nothing is captured into a graph
        eager_break_during_capture = None

    def _attention(*args: Any, **kwargs: Any) -> Any:
        visit = current_visit()
        if visit is None:
            return original(*args, **kwargs)

        def _call(*a: Any, **kw: Any) -> Any:
            result = run(*a, **kw)
            named: dict[str, Any] = dict(zip(_ATTENTION_ARGS, a, strict=False))
            named.update(kw)
            with pinned(visit):
                _taps(visit, named)
            return result

        if body is None or eager_break_during_capture is None:
            return _call(*args, **kwargs)
        return eager_break_during_capture(_call)(*args, **kwargs)

    _attention._ie_wrapped = True  # pyright: ignore[reportFunctionMemberAccess]
    return _attention


def tap_router(current_visit: Any) -> Any:
    """A forward pre-hook for a physical MoE block: hand the running visit its ``router_logits``."""

    def _pre(mlp: torch.nn.Module, args: tuple) -> None:
        visit = current_visit()
        if visit is None or not args or not wants(visit.inner_taps["router_logits"]):
            return
        weight: torch.Tensor = mlp.gate.weight  # pyright: ignore[reportAttributeAccessIssue, reportAssignmentType]
        x = args[0]
        visit.inner_taps["router_logits"](torch.nn.functional.linear(x.float(), weight.float()))

    return _pre


def looped_attention_pattern(
    q: torch.Tensor,
    k: torch.Tensor,
    sinks: torch.Tensor,
    rel: torch.Tensor,
    positions: torch.Tensor,
    *,
    scaling: float,
    window: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(scores, probs)``, each ``[heads, n, n]``, for one request's ``n`` tokens.

    ``q`` ``[n, heads, d]`` clipped and scaled; ``k`` ``[n, kv_heads, d]`` from the cache; ``sinks``
    ``[n, heads]``; ``rel`` ``[n, heads, extent]`` the per-token bias profile over backward distance.
    ``scores`` is the pre-softmax matrix with the causal (and sliding) mask applied; ``probs`` its softmax
    with each row's sink logit in the denominator, so a row sums to less than one, as eager's does.
    """
    n, heads, _ = q.shape
    group = heads // k.shape[1]
    keys = k.repeat_interleave(group, dim=1)  # [n, heads, d]
    scores = torch.einsum("ihd,jhd->hij", q, keys) * scaling
    distance = positions[:, None].long() - positions[None, :].long()  # [n, n], query minus key
    extent = rel.shape[-1]
    index = distance.clamp(0, extent - 1)
    bias = rel.permute(1, 0, 2).gather(-1, index.unsqueeze(0).expand(heads, n, n))
    bias = bias.masked_fill(((distance < 0) | (distance >= extent)).unsqueeze(0), 0.0)
    scores = scores + bias
    masked = distance < 0
    if window is not None:
        masked = masked | (distance >= window)
    scores = scores.masked_fill(masked.unsqueeze(0), float("-inf"))
    sink = sinks.t().unsqueeze(-1)  # [heads, n, 1]
    probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :n]
    return scores, probs


def loop_attn_payload(attn: Any, layer: int, rows: dict[str, torch.Tensor]) -> dict[str, tuple]:
    """``scores``, ``probs`` and ``v`` payloads at visit ``layer``, from one request's tap rows."""
    from interp_engine.vllm_capture._payload import attn_payload_key, encode_tensor_payload

    scores, probs = looped_attention_pattern(
        rows["q"],
        rows["k"],
        rows["sinks"],
        rows["rel"],
        rows["positions"],
        scaling=float(attn.scaling),
        window=int(attn.sliding_window) if attn.is_local else None,
    )
    return {
        attn_payload_key("scores", layer): encode_tensor_payload(scores.cpu()),
        attn_payload_key("probs", layer): encode_tensor_payload(probs.cpu()),
        attn_payload_key("v", layer): encode_tensor_payload(rows["v"].cpu()),
    }
