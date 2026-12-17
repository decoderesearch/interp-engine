"""The folded unembed: what a residual-space direction does to the logits, the final norm included.

A direction's effect on the logits is not ``direction @ W_U^T``. The residual passes through the
final norm before the head, and that norm rescales every dimension by its gain (and, on a
LayerNorm, removes the mean first), so reading a direction through the raw head ranks tokens by
the wrong dimensions. On GPT-2, whose ``ln_f`` gain varies a lot across dimensions, the raw
reading puts ``" the"``, ``","`` and ``" and"`` at the bottom of almost every SAE feature.

The **folded unembed** is the head with the norm's linear part folded in::

    direction_logits(d) = (center(d) * gain) @ W_U^T        center = mean removal, LayerNorm only

``gain`` is the norm's *effective* per-dimension scale: ``weight`` on LayerNorm and plain RMSNorm,
``1 + weight`` on the offset RMSNorms (Gemma, Qwen 3.5), ones on a norm with no weight. This is the
``W_U`` TransformerLens computes when it folds the final norm into the unembed at load (its
``fold_ln``, with the mean removal of ``center_writing_weights`` for a LayerNorm); with
``center_vocab=True`` each row also has its mean over the vocabulary removed (its
``center_unembed``), which shifts a direction's logits by a constant and leaves their order alone.

What it leaves out, deliberately: the norm's ``1 / rms(x)`` factor, which depends on the residual
the direction is added to and is the same for every token; the norm's bias and the head's bias,
which do not depend on the direction at all; and the family's post-unembed arithmetic (softcap,
logit scale), which is not linear. So these are *logit weights*, the right numbers for ranking and
comparing tokens by a direction (an SAE feature's top and bottom logits, a probe's vocabulary
projection), and not the logits of any forward pass. For those, decode a residual with
``decode_residuals``, which runs the real norm and head on a whole residual and applies the
family's own softcap and scale.

The arithmetic here is shared by both backends: eager calls it on ``arch.final_norm`` and the
whole ``lm_head`` weight, and the vLLM worker on its own final norm and its vocab shard of the head,
so the two agree by construction rather than by keeping two copies in step.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

# A probe is the norm's output for a mean-0, rms-1 input, so the bf16 forward of a norm stored in
# bf16 gives the gain to about 3 significant figures. Snap it to the parameter it came from when
# one matches: the parameter, upcast, is exact, and the probe has only to say which formula holds.
_SNAP_RTOL = 2.0e-2

# Rows of the head multiplied at a time, in float32: about 256 MB of upcast weight per chunk.
_CHUNK_ELEMENTS = 1 << 26


def probe_norm_gain(norm: nn.Module | None, d_model: int) -> tuple[torch.Tensor, bool]:
    """The norm's effective per-dimension gain, ``[d_model]`` float32 on the CPU, and whether it centers.

    Read off the norm's *outputs* rather than its class, so the offset RMSNorms (which store
    ``gain - 1``), a weightless norm and a family nobody has seen yet need no case of their own.
    An alternating +1/-1 input has mean 0 and rms 1, so a LayerNorm and an RMSNorm both return
    ``x * gain (+ bias)`` for it; the output for zeros is the bias, and subtracting it leaves the
    gain. A constant input is zeroed by a LayerNorm and not by an RMSNorm, which says which of the
    two removes the mean.

    When the norm has a ``[d_model]`` ``weight`` and the probe matches ``weight`` or ``1 + weight``,
    that float32 value is returned instead of the probe, which carries the forward's rounding and
    its ``eps``. ``None`` (no final norm) is a gain of ones that does not center.
    """
    if norm is None:
        return torch.ones(d_model), False
    param = next(norm.parameters(), None)
    device = param.device if param is not None else torch.device("cpu")
    dtype = param.dtype if param is not None and param.is_floating_point() else torch.float32
    probe = torch.ones(1, d_model, device=device, dtype=dtype)
    probe[:, 1::2] = -1
    if d_model % 2:
        # An odd width cannot balance +1 and -1; zero the last dimension to keep the mean 0, and
        # undo the rms that leaves (sqrt((d-1)/d)) below.
        probe[:, -1] = 0
    rms = float(probe.float().pow(2).mean().sqrt())
    with torch.no_grad():
        zero_out = _first(norm(torch.zeros_like(probe))).float()
        alt_out = _first(norm(probe)).float() - zero_out
        const_out = _first(norm(torch.ones_like(probe))).float() - zero_out
    gain = (alt_out * probe.float() * rms).reshape(d_model).cpu()
    probed = slice(0, d_model - 1) if d_model % 2 else slice(0, d_model)
    if d_model % 2:
        gain[-1] = gain[probed].mean()  # unprobed; replaced by the weight below whenever there is one
    centers = bool(const_out.abs().max() <= 1e-3 * max(float(alt_out.abs().max()), 1e-12))
    weight = getattr(norm, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.dim() == 1 and weight.numel() == d_model:
        w = weight.detach().float().cpu()
        scale = max(float(gain.abs().max()), 1e-12)
        for candidate in (w, 1.0 + w):
            if float((candidate - gain)[probed].abs().max()) <= _SNAP_RTOL * scale:
                return candidate, centers
    return gain, centers


def _first(out: Any) -> torch.Tensor:
    """A fused norm can return ``(normed, residual)``; the normed tensor is the first."""
    return out[0] if isinstance(out, tuple) else out


def checked_directions(directions: torch.Tensor, d_model: int) -> torch.Tensor:
    """``directions`` as ``[k, d_model]``, a single ``[d_model]`` direction accepted, or ``ValueError``."""
    if not isinstance(directions, torch.Tensor):
        raise ValueError(f"directions must be a torch.Tensor, got {type(directions).__name__}")
    if directions.dim() == 1:
        directions = directions[None]
    if directions.dim() != 2 or directions.shape[1] != d_model:
        raise ValueError(f"directions must be [k, {d_model}] (residual space), got {tuple(directions.shape)}")
    return directions.detach()


def fold_directions(directions: torch.Tensor, gain: torch.Tensor, centers: bool) -> torch.Tensor:
    """``center(directions) * gain`` in float32: the directions, ready to multiply by the raw head."""
    x = directions.float()
    if centers:
        x = x - x.mean(dim=-1, keepdim=True)
    return x * gain.to(x.device, torch.float32)


def partial_logits(
    folded: torch.Tensor,
    weight: torch.Tensor,
    slices: Sequence[tuple[int, int, int]],
    top_n: int | None,
) -> dict[str, Any]:
    """Logit weights of ``folded`` over the vocab rows of ``weight`` that ``slices`` names.

    ``slices`` is ``(local_start, local_end, global_start)`` per contiguous run of real vocab rows
    in ``weight``: the whole head on eager, a rank's shard (without its padding rows) on vLLM. The
    result is one rank's part, for :func:`merge_partial_logits`:

    - ``top_n is None``: ``{"slices": [(global_start, [k, n] float32)], "sum", "count"}``
    - otherwise: ``{"top_values", "top_ids", "bottom_values", "bottom_ids", "sum", "count"}``, the
      ``top_n`` largest and smallest of this part, ids global.

    ``sum`` (``[k]``) and ``count`` are what the vocab mean is assembled from when the caller asks
    for ``center_vocab``; a top-k part cannot be centered on its own.
    """
    folded = folded.to(weight.device, torch.float32)
    k = folded.shape[0]
    rows = max(1, _CHUNK_ELEMENTS // max(1, int(weight.shape[1])))
    total = torch.zeros(k, device=weight.device, dtype=torch.float64)
    count = 0
    pieces: list[tuple[int, torch.Tensor]] = []
    top_v: torch.Tensor | None = None
    top_i: torch.Tensor | None = None
    bot_v: torch.Tensor | None = None
    bot_i: torch.Tensor | None = None
    for local_start, local_end, global_start in slices:
        for start in range(local_start, local_end, rows):
            end = min(start + rows, local_end)
            logits = folded @ weight[start:end].float().T  # [k, n]
            total += logits.sum(dim=-1, dtype=torch.float64)
            count += end - start
            ids = torch.arange(end - start, device=weight.device) + (global_start + start - local_start)
            if top_n is None:
                pieces.append((global_start + start - local_start, logits))
                continue
            top_v, top_i = _keep(top_v, top_i, logits, ids, top_n, largest=True)
            bot_v, bot_i = _keep(bot_v, bot_i, logits, ids, top_n, largest=False)
    if top_n is None:
        return {"slices": pieces, "sum": total, "count": count}
    empty_v = folded.new_zeros((k, 0))
    empty_i = torch.zeros((k, 0), dtype=torch.long, device=folded.device)
    return {
        "top_values": empty_v if top_v is None else top_v,
        "top_ids": empty_i if top_i is None else top_i,
        "bottom_values": empty_v if bot_v is None else bot_v,
        "bottom_ids": empty_i if bot_i is None else bot_i,
        "sum": total,
        "count": count,
    }


def _keep(
    held_v: torch.Tensor | None,
    held_i: torch.Tensor | None,
    values: torch.Tensor,
    ids: torch.Tensor,
    n: int,
    *,
    largest: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``n`` most extreme of what is held plus ``values``, sorted, with their ids."""
    ids = ids.expand(values.shape[0], -1)
    if held_v is not None and held_i is not None:
        values = torch.cat([held_v, values], dim=-1)
        ids = torch.cat([held_i, ids], dim=-1)
    got_v, at = values.topk(min(n, values.shape[-1]), dim=-1, largest=largest, sorted=True)
    return got_v, ids.gather(-1, at)


def merge_partial_logits(
    parts: Sequence[Mapping[str, Any]], vocab_size: int, top_n: int | None, center_vocab: bool
) -> dict[str, torch.Tensor]:
    """Join every part :func:`partial_logits` returned into one answer, on the CPU in float32.

    Full logits come back as ``{"logits": [k, vocab_size]}``, and every id in the vocab must be
    covered exactly once; top-k as the four ``top_*`` / ``bottom_*`` tensors, ``[k, top_n]``, the
    top best first and the bottom most negative first.
    """
    count = sum(int(p["count"]) for p in parts)
    if count != vocab_size:
        raise RuntimeError(
            f"the head's parts cover {count} vocab rows, but the vocab is {vocab_size}: a shard is "
            "missing, overlaps another, or counted its padding rows"
        )
    total = sum((p["sum"].double().cpu() for p in parts), torch.zeros(()))
    mean = (total / count).float()[:, None] if center_vocab else None
    if top_n is None:
        pieces = [(int(g), t.float().cpu()) for p in parts for g, t in p["slices"]]
        k = pieces[0][1].shape[0] if pieces else 0
        logits = torch.empty((k, vocab_size), dtype=torch.float32)
        for start, piece in pieces:
            logits[:, start : start + piece.shape[1]] = piece
        if mean is not None:
            logits -= mean
        return {"logits": logits}
    out: dict[str, torch.Tensor] = {}
    for side, largest in (("top", True), ("bottom", False)):
        values = torch.cat([p[f"{side}_values"].float().cpu() for p in parts], dim=-1)
        ids = torch.cat([p[f"{side}_ids"].long().cpu() for p in parts], dim=-1)
        got_v, at = values.topk(min(int(top_n), values.shape[-1]), dim=-1, largest=largest, sorted=True)
        if mean is not None:
            got_v = got_v - mean
        out[f"{side}_values"], out[f"{side}_ids"] = got_v, ids.gather(-1, at)
    return out
