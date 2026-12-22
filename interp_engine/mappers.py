"""Translate TransformerLens and nnsight/nnterp hook names to canonical points, and back.

Two libraries name the same tensors differently from us, and porting code between them is mostly
renaming. This module is the one place that renaming lives, so a caller moving off
``HookedTransformer`` or ``StandardizedTransformer`` does not have to learn our vocabulary.

**The TransformerLens mapper is model-aware, and that is not incidental.** TransformerLens'
block-level ``hook_mlp_out`` fires *after* the post-sublayer norm on a sandwich-norm architecture,
so on Gemma-2/3/4 and OLMo-2/3 it is the residual contribution -- our ``mlp_out_post`` -- while
elsewhere it is the raw module output. Pure string translation would therefore hand a porting user
a tensor TransformerLens never gave them, with a cosine of ~0.2-0.4 against the real thing and no
error. Hence ``tlens_hook_to_point(hook_name, model)``.

TransformerLens also has a *separate* name for the raw output, ``blocks.{i}.mlp.hook_out``, which
maps to ``mlp_out`` on every architecture. Conflating the two is the mistake this module exists to
stop making; see :data:`_TLENS_BLOCK_LEVEL_NOTE`.

There are **two** such axes, not one. The second is the stream count: TransformerLens 3's
``BlockBridge`` aliases ``hook_resid_post`` onto ``hook_out``, but its DeepSeek-V4 bridge clears
that alias and declares ``hook_out_is_single_residual_stream = False``, so the same name is the
``(batch, pos, hc_mult, d_model)`` stack on a hyper-connection trunk -- our ``resid_streams``. Same
failure mode, a real tensor one concept over, and the same remedy: pass the model. The seven mHC
points otherwise map by name, because TransformerLens 3 registers a bridge per hyper-connection
module (``attn_hc``/``mlp_hc``) that hooks each of its three outputs separately.

The nnsight mapper is deliberately **not** model-aware: ``mlps_output`` is
``LayerAccessor(self, "mlp", IOType.OUTPUT)``, the raw module output, and neither nnsight nor nnterp
has any sandwich-norm awareness. Our ``mlp_out`` matches it exactly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

# Imported by name, not as a module: `points` is a common local variable here and in the backends,
# so a module alias would be shadowed by an argument sooner or later -- as one was, before a test
# caught it.
from interp_engine.address import Address
from interp_engine.points import hyper_connection_names, known_names

if TYPE_CHECKING:
    import torch

_TLENS_BLOCK_LEVEL_NOTE = (
    "TransformerLens' block-level `hook_mlp_out`/`hook_attn_out` are the residual contributions "
    "(post-sublayer-norm on a sandwich-norm model); `mlp.hook_out`/`attn.hook_out` are the raw "
    "module outputs. They are different tensors on Gemma-2/3/4 and OLMo-2/3."
)

_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.(.+)$")

# Hook suffixes whose meaning is the same on every architecture.
_TLENS_STABLE: dict[str, str] = {
    "hook_resid_pre": "resid_pre",
    "hook_resid_post": "resid_post",
    "hook_resid_mid": "resid_mid",
    # The sublayer inputs: the norm's output, gain multiply included. Deliberately NOT mapping
    # `ln1.hook_normalized` / `ln2.hook_normalized`, which TransformerLens fires between the divide
    # and that multiply -- a third tensor, wrong by an elementwise factor (cosine 0.89 on gemma-2
    # layer 19) and one that real Gemma Scope transcoders are trained on, so substituting these
    # would read a shipping artifact off the wrong activations. See :func:`tlens_hook_to_point`.
    #
    # Nor the block-level `hook_mlp_in` / `hook_attn_in`, which fire BEFORE the norm runs -- the
    # norm's input, a whole normalization away from these. Refused in `_TLENS_PRENORM_BLOCK_INPUTS`.
    "mlp.hook_in": "mlp_in",
    "attn.hook_in": "attn_in",
    # The RAW module output, as distinct from the block-level hook below.
    "mlp.hook_out": "mlp_out",
    "attn.hook_out": "attn_out",
    # Attention-output SAEs (gpt2 `att-kk`, `gemmascope-att`) live in this space: the concatenated
    # per-head output, pre-W_O, which is the output projection's input.
    "attn.hook_z": "z",
    "hook_z": "z",
    "attn.hook_v": "value",
    "hook_v": "value",
    "attn.hook_pattern": "attn_probs",
    "hook_pattern": "attn_probs",
    # Pre-softmax logits, with the same three terms applied in the same order (scale, softcap, mask)
    # as TL's. The masked entries differ in value -- HF writes the dtype's minimum where TL writes
    # -inf -- so they agree on the visible band and both softmax to zero.
    "attn.hook_attn_scores": "attn_scores",
    "hook_attn_scores": "attn_scores",
    # Inside the MLP. `hook_post` is the post-activation neuron vector, which is the down
    # projection's input. `hook_pre` is what the activation function is applied to on both MLP
    # shapes -- TL's `GatedMLP` fires it on `x @ W_gate`, its plain `MLP` on the single `x @ W_in` --
    # and `hook_pre_linear` is the multiplied branch, which exists on gated MLPs only.
    #
    # NOTE the weight names cross over: TL's gated `W_gate` is HF's `gate_proj` (activated) but TL's
    # `W_in` is HF's `up_proj` (multiplied), so translating by weight name rather than by hook name
    # swaps the two branches. Both are `d_mlp` wide, so the swap is shape-valid. The cross-engine sweep
    # compares all three points against both TL implementations for exactly that reason.
    #
    # These map for a **dense** MLP. On a sparse block the three canonical points do not exist (the
    # projections live on the experts) while TL still answers, because its MoE component aliases
    # `hook_pre`/`hook_post` to the block's own input and output -- `d_model` wide, i.e. our `mlp_in`
    # and `mlp_out`. The translation is not gating-aware and cannot be from the name alone, so a caller
    # porting an MoE hook gets the dense reading; the resolver is what refuses it, on the model.
    "mlp.hook_post": "mlp_act",
    "hook_post": "mlp_act",
    "mlp.hook_pre": "mlp_pre",
    "hook_pre": "mlp_pre",
    "mlp.hook_pre_linear": "mlp_pre_linear",
    "hook_pre_linear": "mlp_pre_linear",
    # MoE: the expert *choice* is the same tensor in both, `[..., experts_per_token]` of indices.
    # `mlp.hook_expert_weights` deliberately does not map -- see :func:`tlens_hook_to_point` -- and
    # `mlp.hook_gate` is not a router hook at all despite the name (it is a single expert's SwiGLU
    # gate, `blocks.N.mlp.experts.J.hook_gate`, which is our `mlp_pre` one level down).
    "mlp.hook_expert_indices": "expert_indices",
    # QK-norm module boundaries, which only TransformerLens 3's bridge registers. Deliberately NOT
    # mapping `q_norm.hook_normalized`: TL fires that between the divide and the weight multiply, so
    # it is a third tensor rather than either of these. `q_norm.hook_scale` has no equivalent for the
    # same reason -- see :func:`tlens_hook_to_point`'s docstring.
    "attn.q_norm.hook_in": "q_norm_in",
    "attn.q_norm.hook_out": "q_norm_out",
    "attn.k_norm.hook_in": "k_norm_in",
    "attn.k_norm.hook_out": "k_norm_out",
    # Manifold-constrained hyper-connections, which only TransformerLens 3's DeepSeek-V4 bridge
    # registers. `DeepseekV4HyperConnectionBridge` hooks all three of the mHC module's outputs
    # rather than collapsing them: `hook_post` and `hook_comb` are its two coefficients (the
    # per-stream write weights and the Sinkhorn-normalized mixing matrix) and `hook_out` is the
    # collapsed `d_model` vector the sublayer reads.
    #
    # `hook_out` is the PRE-norm one, which is what makes it `*_stream_collapse` and not `attn_in`:
    # the block computes `post, comb, collapsed = self.attn_hc(streams)` and only then calls
    # `self.self_attn(self.input_layernorm(collapsed))`, so the norm is downstream of the hook.
    # These are stable in the sense this table requires -- they exist only on a hyper-connection
    # trunk, and there they always name the same tensor -- so unlike `hook_out` below they need no
    # model. NOTE that TransformerLens' `mlp_hc` is bound to HF's `ffn_hc`; the key here is TL's.
    "attn_hc.hook_post": "attn_stream_write",
    "attn_hc.hook_comb": "attn_stream_mix",
    "attn_hc.hook_out": "attn_stream_collapse",
    "mlp_hc.hook_post": "mlp_stream_write",
    "mlp_hc.hook_comb": "mlp_stream_mix",
    "mlp_hc.hook_out": "mlp_stream_collapse",
}

# The query and key projections, pre-RoPE, which TransformerLens fires as `hook_q`/`hook_k` BEFORE any
# QK-norm runs (both `HookedTransformer`, whose attention applies `q_norm` to the hooked tensor, and
# TransformerLens 3's bridge, which hooks the projection's output). Model-aware, on a third axis:
#
# * on a family with a QK-norm the tensor is that norm's INPUT -- `q_norm_in`/`k_norm_in`, a
#   canonical point both backends serve. Not `*_norm_out`, which is a whole normalization later, and
#   on Qwen3.5/Qwen3-Next the norm's input is the query half of a double-width `q_proj`, which is the
#   tensor TL means where the raw projection output is not;
# * on a family without one, no canonical point holds it, and it is the projection module's output,
#   reachable by dotted path on the eager backend;
# * on a fused-qkv family (gpt2, GPT-NeoX, phi-3) no module outputs the query alone.
#
# So unlike `hook_mlp_out` there is no reading that is right "almost everywhere", and without a model
# the name is refused rather than guessed. Key side: TL fires `hook_k` before any GQA repeat, so it is
# `n_kv_heads` wide -- what `k_proj` and `k_norm_in` are too.
_TLENS_QK: dict[str, str] = {"attn.hook_q": "q", "hook_q": "q", "attn.hook_k": "k", "hook_k": "k"}

# Block-level hooks: the residual contribution, hence post-norm where one exists.
_TLENS_CONTRIBUTION: dict[str, tuple[str, str]] = {
    "hook_mlp_out": ("mlp_out", "mlp_out_post"),
    "hook_attn_out": ("attn_out", "attn_out_post"),
}

# The other model-aware axis: (conventional trunk, hyper-connection trunk). TransformerLens'
# `BlockBridge` aliases `hook_resid_post` onto `hook_out`, so on almost every architecture the two
# names are the same tensor -- but the DeepSeek-V4 bridge sets `hook_aliases = {}` and
# `hook_out_is_single_residual_stream = False`, which makes `hook_out` the block's whole stream
# stack there and deletes `hook_resid_post` entirely. Both readings are `d_model` in their last
# axis, so a string-only translation would resolve and be wrong by a rank.
_TLENS_STREAM_DEPENDENT: dict[str, tuple[str, str]] = {
    "hook_out": ("resid_post", "resid_streams"),
}

# The block's own input, `hook_in`, is `resid_pre` on a single-stream trunk -- the mirror of
# `hook_out` above, and a forward pre-hook on the block is where a bridge puts it. On a
# hyper-connection trunk it is the stack ENTERING the block, which is the previous block's
# `resid_streams` and at layer 0 the embedding stack, so it is refused there with the same reason
# as `attn_hc.hook_in` rather than resolved to this layer's stack under a wrong index.
_TLENS_BLOCK_INPUT = "hook_in"

# The block-level sublayer inputs. TransformerLens fires `hook_mlp_in` on `resid_mid` and
# `hook_attn_in` on `resid_pre` (per head, `[batch, pos, n_heads, d_model]`), BEFORE the block norm
# runs. They look like `mlp_in`/`attn_in` and are not: those are the norm's OUTPUT, gain included,
# per the criterion in `_TLENS_STABLE`. The two differ by a whole normalization -- cosine 0.175 and
# a norm ratio of 231x at gemma-3-1b-it layer 5, past 3000x deeper in the stack; 27-86x on gpt2.
#
# Refused rather than resolved, for the reason `ln1/ln2.hook_normalized` are: substituting one for
# the other reads a shipping artifact off the wrong activations, silently, because the result is a
# plausible tensor of the right shape. Not remapped to the residual either -- a caller porting
# TransformerLens code may mean either side of the norm, and only they can say which.
_TLENS_PRENORM_BLOCK_INPUTS: dict[str, str] = {
    "hook_mlp_in": (
        "TransformerLens' block-level MLP input, fired on `resid_mid` BEFORE the block norm runs, so "
        "it is the norm's input. The engine's `mlp_in` is the norm's output -- the tensor the MLP "
        "receives. Ask for `mlp.hook_in` for the sublayer's argument, or `hook_resid_mid` for the "
        "pre-norm residual this hook carries"
    ),
    "hook_attn_in": (
        "TransformerLens' block-level attention input, fired on `resid_pre` BEFORE the block norm "
        "runs (and broadcast per head), so it is the norm's input. The engine's `attn_in` is the "
        "norm's output. Ask for `attn.hook_in` for the sublayer's argument, or `hook_resid_pre` for "
        "the pre-norm residual this hook carries"
    ),
}

# Hooks outside the `blocks.{i}.` namespace. `unembed.hook_in` is the unembedding's input, which is
# the final norm's output, gain included -- a forward pre-hook on `lm_head` reads the same tensor.
# TransformerLens 3 registers it on the bridge and on `HookedTransformer` alike.
_TLENS_GLOBAL: dict[str, str] = {"unembed.hook_in": "final_norm"}
_POINT_TO_TLENS_GLOBAL: dict[str, str] = {point: hook for hook, point in _TLENS_GLOBAL.items()}

# `ln_final.hook_normalized` is the nearest legacy name for the same tensor and is not it, twice
# over: the hook fires on `x / scale` before the gain, and `HookedTransformer` folds that gain into
# `W_U` by default (`fold_ln`), so on a folded model the hook IS the unembedding's input while the
# gain has moved into the weights. Neither reading is `final_norm`.
_TLENS_GLOBAL_REFUSED: dict[str, str] = {
    "ln_final.hook_normalized": (
        "a tensor inside the final norm -- `x / scale`, before the gain (which a `fold_ln` "
        "HookedTransformer has folded into `W_U`). It is neither the norm's input nor `final_norm`, "
        "the norm's output; `unembed.hook_in` is the output's name on TransformerLens 3's bridge"
    ),
}

# The two mHC hooks that are real tensors with no canonical point, refused by name so the reason
# arrives instead of a list of near misses. Both are stream stacks, which is exactly why they are
# dangerous: `resid_streams` has their shape, so a caller mapping by eye would take either.
_TLENS_STREAM_STACK_INPUTS: dict[str, str] = {
    "attn_hc.hook_in": (
        "the stack entering the block, which is the PREVIOUS block's `resid_streams` -- the same "
        "tensor under a layer index one lower, and at layer 0 the embedding stack, which is no "
        "block's output at all. Capture `resid_streams` at layer-1 rather than at this layer"
    ),
    "mlp_hc.hook_in": (
        "the stack between the sublayers: attention has written back and the MLP has not, so it is "
        "`resid_mid` in stream form. It is NOT `resid_streams`, which is the block's output stack "
        "one sublayer later, and it has the same shape -- the single most expensive confusion on a "
        "hyper-connection trunk. This engine refuses `resid_mid` on such a trunk rather than "
        "naming this, so there is nothing to map it to"
    ),
}

# Points with no name in the other framework, declared rather than left implicit. Every canonical
# point must appear either here or as a key below -- a test over `points.known_names()` *and*
# `points.hyper_connection_names()` enforces that, so adding a point without deciding its
# translation fails instead of silently becoming unmappable. The conditional rows are in that test
# deliberately: they were outside it while `known_names()` was the whole of it, which is how all
# seven mHC points sat unmapped and unrefused after TransformerLens 3 grew names for them. The
# dependency runs one way on purpose: this module imports the point set, and the point table
# carries no foreign names (see AGENTS.md).
UNMAPPED_TLENS: frozenset[str] = frozenset(
    {
        "attn_gate",  # gated attention output; TL models no family that has one
        "embeddings",  # TL's `hook_embed` is pre-positional/pre-scaling, a different tensor
        "lm_head",  # TL returns logits rather than hooking the unembed
        "router_logits",  # TL hooks the softmax over all experts, not the logits
        "expert_weights",  # TL's `hook_expert_weights` is pre-top-k, so it is a different tensor
        "expert_act",  # TL hooks each expert's own MLP over only the tokens routed to it, not a [tokens, top_k] basis
        "expert_gate",  # see expert_act
        "expert_up",  # see expert_act
        # A looped trunk's split attention inputs and loop messages: TL models no looped family.
        "q_in",
        "k_in",
        "v_in",
        "q_message",
        "k_message",
        "v_message",
        "mlp_message",
    }
)

# Canonical point -> the TransformerLens name to emit, for the rest. `mlp_out_post`/`attn_out_post`
# are ours alone as *names*, but TL reaches those tensors through its aliased block-level hook, which
# is what this emits. Per-layer points only; the global ones are in `_POINT_TO_TLENS_GLOBAL`.
_POINT_TO_TLENS: dict[str, str] = {
    "resid_pre": "hook_resid_pre",
    "resid_post": "hook_resid_post",
    "resid_mid": "hook_resid_mid",
    "mlp_in": "mlp.hook_in",
    "mlp_out": "mlp.hook_out",
    "attn_in": "attn.hook_in",
    "attn_out": "attn.hook_out",
    "mlp_out_post": "hook_mlp_out",
    "attn_out_post": "hook_attn_out",
    "z": "attn.hook_z",
    "value": "attn.hook_v",
    "attn_probs": "attn.hook_pattern",
    "attn_scores": "attn.hook_attn_scores",
    "mlp_act": "mlp.hook_post",
    "mlp_pre": "mlp.hook_pre",
    "mlp_pre_linear": "mlp.hook_pre_linear",
    "expert_indices": "mlp.hook_expert_indices",
    "q_norm_in": "attn.q_norm.hook_in",
    "q_norm_out": "attn.q_norm.hook_out",
    "k_norm_in": "attn.k_norm.hook_in",
    "k_norm_out": "attn.k_norm.hook_out",
    # The hyper-connection rows. `resid_streams` emits the block-level hook, which is what that
    # tensor is called on the only trunk that has one -- so a round trip through
    # `tlens_hook_to_point` with a hyper-connection `model` returns what it started with, exactly as
    # the sandwich-norm pair does.
    "resid_streams": "hook_out",
    "attn_stream_collapse": "attn_hc.hook_out",
    "mlp_stream_collapse": "mlp_hc.hook_out",
    "attn_stream_write": "attn_hc.hook_post",
    "mlp_stream_write": "mlp_hc.hook_post",
    "attn_stream_mix": "attn_hc.hook_comb",
    "mlp_stream_mix": "mlp_hc.hook_comb",
}

# nnterp `StandardizedTransformer` accessors, which are model-independent.
_NNSIGHT_TO_POINT: dict[str, str] = {
    "layers_input": "resid_pre",
    "layers_output": "resid_post",
    "mlps_input": "mlp_in",
    "mlps_output": "mlp_out",
    "attentions_output": "attn_out",
    "attentions_input": "attn_in",
}
_POINT_TO_NNSIGHT: dict[str, str] = {point: accessor for accessor, point in _NNSIGHT_TO_POINT.items()}

_NNSIGHT_RE = re.compile(r"^([a-z_]+)\[(\d+)\]$")


class UnmappedHook(ValueError):
    """A hook name (or point) the target framework has no equivalent for."""


def has_sandwich_norms(model: object) -> bool:
    """Read the ``sandwich_norms`` flag off an ``EagerModel``, an ``ArchSpec`` or a ``Quirks``.

    Duck-typed because the flag is deliberately *not* on ``ModelFacts``: post-sublayer norms are
    detected on a real module tree, and ``ModelFacts`` is config-only by construction. A caller
    porting TransformerLens code has a loaded model in hand, so accepting any of the three shapes is
    the ergonomic choice.
    """
    for path in (("arch", "quirks", "sandwich_norms"), ("quirks", "sandwich_norms"), ("sandwich_norms",)):
        current: object | None = model
        for attribute in path:
            current = getattr(current, attribute, None)
            if current is None:
                break
        else:
            return bool(current)
    raise UnmappedHook(
        f"{type(model).__name__} exposes no `sandwich_norms` flag; pass an EagerModel, its `.arch`, "
        "or `.arch.quirks` so that `hook_mlp_out` resolves the way TransformerLens fires it"
    )


def has_hyper_connections(model: object) -> bool:
    """Whether ``model``'s trunk carries more than one residual stream.

    The stream-count sibling of :func:`has_sandwich_norms`, duck-typed over the same three shapes
    plus ``residual_basis``, which is the accessor a caller holding a loaded model already has and
    the one that answers on either backend. A count rather than a flag, because that is what the
    engine gates the hyper-connection rows on -- an architecture name does not answer the question
    (see :data:`interp_engine.points.HYPER_CONNECTION_POINTS`).
    """
    for path in (
        ("residual_basis", "n_streams"),
        ("arch", "quirks", "n_residual_streams"),
        ("quirks", "n_residual_streams"),
        ("n_residual_streams",),
    ):
        current: object | None = model
        for attribute in path:
            current = getattr(current, attribute, None)
            if current is None:
                break
        else:
            return int(current) > 1  # type: ignore[arg-type]
    raise UnmappedHook(
        f"{type(model).__name__} exposes no residual stream count; pass an EagerModel, its `.arch`, "
        "or `.arch.quirks` so that `hook_out` resolves to the stack rather than to `resid_post`"
    )


def _refuse_unmappable_coordinates(address: Address, framework: str, form: str) -> None:
    """Refuse to emit a foreign name for an address carrying a coordinate that name cannot hold.

    TransformerLens' ``blocks.{i}.{hook}`` and nnterp's ``accessor[i]`` both have exactly one slot,
    for a layer. An address with a ``stream`` set therefore has no faithful spelling in either, and
    dropping the coordinate would emit a name that resolves -- to a different tensor of the same
    shape. That is precisely the substitution this module's docstring exists to prevent, so it raises
    instead.

    A flattened layer index needs no such guard: it is an ordinary integer and ``blocks.11.`` means
    what it says. That asymmetry is a further argument for flattening execution order into ``layer``
    rather than giving it a coordinate of its own.
    """
    carried = [
        f"{coord}={value}"
        for coord in address.__dataclass_fields__
        if coord not in ("name", "layer") and (value := getattr(address, coord)) is not None
    ]
    if carried:
        raise UnmappedHook(
            f"{address} carries {', '.join(carried)}, and a {framework} name is '{form}' -- one slot, "
            f"for the layer. There is nowhere to put the coordinate, and dropping it would name a "
            f"real tensor that is not the one asked for. Capture it through this engine instead."
        )


def tlens_hook_to_point(hook_name: str, model: object | None = None) -> Address:
    """Map a TransformerLens hook name to a canonical :class:`~interp_engine.address.Address`.

    Pass ``model`` (an ``EagerModel``, its ``.arch``, or ``.arch.quirks``) to get the tensor
    TransformerLens would actually have returned: its block-level ``hook_mlp_out``/``hook_attn_out``
    resolve to ``mlp_out_post``/``attn_out_post`` on a sandwich-norm architecture, because that is
    where TL fires them. Without ``model`` they resolve to the raw points, which is pure string
    translation and differs on Gemma-2/3/4 and OLMo-2/3.

    ``mlp.hook_out``/``attn.hook_out`` always give the raw points, on any architecture.

    ``model`` decides a second question: the block-level ``hook_out`` is ``resid_post`` on a
    conventional trunk and ``resid_streams`` on a hyper-connection one, because TransformerLens 3's
    DeepSeek-V4 bridge drops the ``hook_resid_post`` alias and returns the stream stack from that
    hook instead. Without ``model`` it resolves to ``resid_post``, the reading that is right almost
    everywhere -- and wrong by a rank on DeepSeek-V4 and Motif 3. Its mirror ``hook_in`` is
    ``resid_pre`` on a conventional trunk and is *refused* on a hyper-connection one: the stack
    entering block ``i`` is block ``i-1``'s ``resid_streams``, and resolving it under index ``i``
    would name a real tensor one layer off.

    ``model`` also decides ``attn.hook_q``/``attn.hook_k`` (and the bare ``hook_q``/``hook_k``), and
    is *required* for them. TransformerLens fires both on the projection's output, before any QK-norm
    and before RoPE. On a QK-norm family that is ``q_norm_in``/``k_norm_in``; on a family without one
    it is the ``q_proj``/``k_proj`` module's output, returned as a dotted-path address (which needs
    the loaded ``EagerModel``, and is eager-only); on a fused-qkv family it is refused, with the
    recipe. See :data:`_TLENS_QK`. The shape differs from TransformerLens' ``[batch, pos, head,
    d_head]`` wherever ours is flattened; :func:`tlens_read` splits heads when one is wanted.

    The two mHC hooks that carry a stream stack *in* are refused rather than mapped, with the reason:
    ``attn_hc.hook_in`` is the previous block's ``resid_streams`` and ``mlp_hc.hook_in`` is the
    mid-block stack, which is ``resid_mid`` in stream form and not ``resid_streams`` despite sharing
    its shape. The mHC hooks that come *out* -- ``hook_post``, ``hook_comb``, ``hook_out`` at both
    the ``attn_hc`` and ``mlp_hc`` sites -- all map, and need no ``model``.

    The block-level ``hook_mlp_in``/``hook_attn_in`` are refused, because they are not the sublayer
    inputs their names suggest: TransformerLens fires them on ``resid_mid``/``resid_pre`` *before*
    the block norm, so they are the norm's input where ``mlp_in``/``attn_in`` are its output. The
    sublayer-scoped ``mlp.hook_in``/``attn.hook_in`` are the output and map. The refusal names both,
    since a caller may mean either side of the norm.

    ``ln1.hook_normalized``/``ln2.hook_normalized`` are unmapped for a reason worth stating, because
    they look like the sublayer inputs: TransformerLens fires them on ``x / scale``, before the norm's
    gain, so they are neither the norm's input (``resid_pre``/``resid_mid``) nor its output
    (``attn_in``/``mlp_in``). Recompute rather than substitute -- dividing the captured input by
    ``scale`` from :func:`interp_engine.capture.rms_norm_parts` is TransformerLens' own arithmetic,
    and agrees with its hook to 2e-3 relative on gemma-2 (the residue is the converted weights'
    own drift, not the formula). Gemma Scope's transcoders are trained there, so this is a live
    distinction, not a pedantic one.

    One name outside the ``blocks.{i}.`` namespace maps: ``unembed.hook_in`` is ``final_norm``,
    the unembedding's input. ``ln_final.hook_normalized`` is refused for the ``hook_normalized``
    reason above, plus one more -- a ``fold_ln`` HookedTransformer has moved the gain into ``W_U``.

    Two QK-norm hooks are intentionally unmapped rather than approximated. ``q_norm.hook_scale`` is
    the norm's own denominator, an intermediate of its arithmetic that no hook on the module can
    return -- recompute it from ``q_norm_in`` and ``facts.rms_norm_eps``, which reproduces TL's
    definition exactly.     ``q_norm.hook_normalized`` fires between the divide and the weight multiply,
    so it is neither ``q_norm_in`` nor ``q_norm_out``; the bridge's ``q_norm.hook_out`` is the one
    that matches. Same for ``k_norm``.

    ``mlp.hook_expert_weights`` is unmapped for the same reason. TransformerLens fires it on the
    softmax over *all* experts, before the top-k -- so it is ``[..., n_experts]`` of probabilities,
    while our ``expert_weights`` is the ``[..., experts_per_token]`` the router actually applied,
    renormalized where the family renormalizes. Recover TL's tensor as
    ``softmax(cache["router_logits", layer])``, which is exact for the softmax-routed families and
    is *not* what gpt-oss or DeepSeek-V3 compute.
    """
    if hook_name in _TLENS_GLOBAL:
        return Address(_TLENS_GLOBAL[hook_name])
    if hook_name in _TLENS_GLOBAL_REFUSED:
        raise UnmappedHook(f"TransformerLens hook {hook_name!r} is {_TLENS_GLOBAL_REFUSED[hook_name]}.")

    match = _BLOCK_RE.match(hook_name)
    if not match:
        raise UnmappedHook(
            f"Cannot parse a layer out of TransformerLens hook name {hook_name!r} (expected "
            f"'blocks.<layer>.<hook>', or one of {', '.join(sorted(_TLENS_GLOBAL))})"
        )
    layer, suffix = int(match.group(1)), match.group(2)

    if suffix in _TLENS_STABLE:
        return Address(_TLENS_STABLE[suffix], layer)
    if suffix in _TLENS_CONTRIBUTION:
        raw, post = _TLENS_CONTRIBUTION[suffix]
        return Address(post if model is not None and has_sandwich_norms(model) else raw, layer)
    if suffix in _TLENS_STREAM_DEPENDENT:
        single, stacked = _TLENS_STREAM_DEPENDENT[suffix]
        return Address(stacked if model is not None and has_hyper_connections(model) else single, layer)
    if suffix in _TLENS_QK:
        return _tlens_qk_address(hook_name, _TLENS_QK[suffix], layer, model)
    if suffix == _TLENS_BLOCK_INPUT:
        if model is not None and has_hyper_connections(model):
            raise UnmappedHook(
                f"TransformerLens hook {hook_name!r} is {_TLENS_STREAM_STACK_INPUTS['attn_hc.hook_in']}."
            )
        return Address("resid_pre", layer)

    if suffix in _TLENS_PRENORM_BLOCK_INPUTS:
        raise UnmappedHook(f"TransformerLens hook {hook_name!r} is {_TLENS_PRENORM_BLOCK_INPUTS[suffix]}.")

    if suffix in _TLENS_STREAM_STACK_INPUTS:
        raise UnmappedHook(f"TransformerLens hook {hook_name!r} is {_TLENS_STREAM_STACK_INPUTS[suffix]}.")

    if _NORMALIZED_RE.match(hook_name):
        raise UnmappedHook(
            f"TransformerLens hook {hook_name!r} is a tensor inside a norm -- ``x / scale``, before the "
            f"norm's gain -- so it is neither the norm's input nor its output and has no canonical "
            f"point. It is reproducible: see `mappers.tlens_normalized_hook` for the point to capture "
            f"and `capture.pre_gain_normalized` for the arithmetic."
        )

    known = sorted({*_TLENS_STABLE, *_TLENS_CONTRIBUTION, *_TLENS_STREAM_DEPENDENT, *_TLENS_QK, _TLENS_BLOCK_INPUT})
    raise UnmappedHook(f"TransformerLens hook {hook_name!r} has no canonical point (known: {', '.join(known)})")


#: The norm each pre-sublayer ``hook_normalized`` sits inside, and the point that norm's INPUT is.
#: Only the two pre-sublayer norms: a post-sublayer norm's input is the sublayer's output rather than
#: the residual, no published artifact reads one, and guessing at the rest of a block's norms from
#: this table is how a wrong tensor would get a right-looking name.
_PRE_SUBLAYER_NORM_INPUT: dict[str, str] = {"ln1": "resid_pre", "ln2": "resid_mid"}


def sae_hook_to_point(hook_name: str, model: object | None = None) -> Address:
    """The engine point an SAE trained at ``hook_name`` reads, as SAELens names the hook.

    SAELens's ``hook_name`` is a TransformerLens hook string, so this is
    :func:`tlens_hook_to_point` under the name a caller loading an SAE looks for, and the reason
    :mod:`interp_engine.probes` never handles the string itself. An ``attn.hook_z`` SAE reads the
    flattened ``[n_heads * d_head]`` row, which is the engine's ``z``.
    """
    return tlens_hook_to_point(hook_name, model)


_NORMALIZED_RE = re.compile(rf"^blocks\.(\d+)\.({'|'.join(_PRE_SUBLAYER_NORM_INPUT)})\.hook_normalized$")


def tlens_normalized_hook(hook_name: str) -> Address | None:
    """The point to capture in order to reproduce a ``ln{1,2}.hook_normalized``, or None.

    Deliberately separate from :func:`tlens_hook_to_point`, which answers "what point IS this hook"
    and must keep refusing these names: what comes back here is the norm's **input**
    (``resid_pre`` for ``ln1``, ``resid_mid`` for ``ln2``), not the tensor asked for. Capture it,
    then divide it through with :func:`interp_engine.capture.pre_gain_normalized`::

        address = tlens_normalized_hook("blocks.19.ln2.hook_normalized")
        if address is not None:
            cache = capture(model, tokens, [address])
            normalized = pre_gain_normalized(cache[address], eps)

    Returns None for every other hook name, including a post-sublayer norm's ``hook_normalized``, so
    a caller can route on it in one branch without pre-matching the shape itself.

    This exists because real artifacts are trained on that tensor and every consumer was otherwise
    hand-rolling the same regex: Gemma Scope's transcoders declare ``blocks.{i}.ln2.hook_normalized``
    as their SAELens ``hook_name``, circuit-tracer's as their ``feature_input_hook``, and OpenMOSS'
    Llama-Scope-2 Lorsa reads ``ln1`` where its transcoders read ``ln2``.
    """
    match = _NORMALIZED_RE.match(hook_name)
    if match is None:
        return None
    return Address(_PRE_SUBLAYER_NORM_INPUT[match.group(2)], int(match.group(1)))


def _qk_norm_shape(model: object) -> tuple[bool, object]:
    """``(found, shape)`` for the ``qk_norm`` quirk, over the shapes :func:`has_sandwich_norms` takes.

    Separate from that function's loop because here ``None`` is an *answer* -- no QK-norm -- rather
    than a missing attribute, so presence is tested with ``hasattr`` and not by the value.
    """
    for path in (("arch", "quirks"), ("quirks",), ()):
        current: Any = model
        for attribute in path:
            current = getattr(current, attribute, None)
        if current is not None and hasattr(current, "qk_norm"):
            return True, current.qk_norm
    return False, None


def _module_path(root: Any, module: object) -> str | None:
    """The dotted name ``module`` is registered under in ``root``, or None."""
    return next((name for name, candidate in root.named_modules() if candidate is module), None)


def _tlens_qk_address(hook_name: str, which: str, layer: int, model: object | None) -> Address:
    """Resolve ``hook_q``/``hook_k``. See :data:`_TLENS_QK` for the three cases and why."""
    role = "query" if which == "q" else "key"
    if model is None:
        raise UnmappedHook(
            f"TransformerLens hook {hook_name!r} is the {role} projection's output, before QK-norm and RoPE, "
            f"and which point that is depends on the model: `{which}_norm_in` on a family with a QK-norm, "
            f"the `{which}_proj` module's output (by dotted path) on one without, and nothing at all on a "
            f"fused-qkv family. Pass the loaded model."
        )
    found, shape = _qk_norm_shape(model)
    if not found:
        raise UnmappedHook(
            f"{type(model).__name__} exposes no `qk_norm` quirk; pass an EagerModel, its `.arch`, or "
            f"`.arch.quirks` so that {hook_name!r} can tell a QK-norm family from one without"
        )
    if shape is not None:
        return Address(f"{which}_norm_in", layer)

    arch: Any = getattr(model, "arch", None)
    quirks = getattr(arch, "quirks", None) or getattr(model, "quirks", None) or model
    if getattr(quirks, "fused_qkv", False):
        raise UnmappedHook(
            f"TransformerLens hook {hook_name!r} is the {role} slice of a fused qkv projection on this "
            f"model, and no module outputs it alone. Capture the fused module by dotted path and split it "
            f"with `capture.split_fused_qkv`, which honors the family's packing order -- slicing by eye "
            f"returns a right-shaped mixture on GPT-NeoX and Falcon."
        )
    hf_model = getattr(model, "hf_model", None)
    accessor = getattr(arch, f"{which}_proj", None)
    if hf_model is None or accessor is None:
        raise UnmappedHook(
            f"TransformerLens hook {hook_name!r} is the `{which}_proj` module's output on a family with no "
            f"QK-norm, which no canonical point holds; it is addressable only by dotted module path, and "
            f"that needs the module tree. Pass the loaded EagerModel (the vLLM backend cannot serve it)."
        )
    try:
        module = accessor(layer)
    except Exception as exc:  # ModuleNotFound, or a block with no attention at this layer
        raise UnmappedHook(
            f"TransformerLens hook {hook_name!r}: layer {layer} has no standalone {role} projection to "
            f"read ({exc}). A low-rank or fused projection has no module that outputs the {role} alone."
        ) from exc
    weight = getattr(module, "weight", None)
    width = int(getattr(module, "out_features", 0) or (weight.shape[0] if weight is not None else 0))
    heads = arch.n_heads if which == "q" else arch.kv_heads_for_layer(layer)
    head_dim = arch.head_dim_for_layer(layer)
    if width != heads * head_dim:
        raise UnmappedHook(
            f"TransformerLens hook {hook_name!r}: layer {layer}'s `{which}_proj` is {width} wide where "
            f"{heads} heads x {head_dim} would be {heads * head_dim}. The usual cause is a double-width "
            f"query that also carries an output gate, or a per-layer attention shape the config does not "
            f"state; either way its output is not the {role} alone, so it is not named as one."
        )
    path = _module_path(hf_model, module)
    if path is None:  # pragma: no cover - the accessor found it under hf_model
        raise UnmappedHook(f"{hook_name!r}: the {role} projection is not registered under the model's module tree")
    return Address(path)


#: The hooks with a head axis TransformerLens indexes as ``act[:, :, head]`` -- the axis SAELens'
#: ``hook_head_index`` selects -- and which (count, width) pair splits ours. Keyed by the TL suffix
#: rather than our point, because ``hook_q`` can arrive as a dotted path with no point name at all.
#: ``hook_pattern``/``hook_attn_scores`` are absent on purpose: their head is axis 1, so the same
#: index there selects a query position.
_TLENS_HEAD_AXIS: dict[str, str] = {
    "attn.hook_z": "z",
    "hook_z": "z",
    "attn.hook_v": "value",
    "hook_v": "value",
    "attn.hook_q": "query",
    "hook_q": "query",
    "attn.hook_k": "key",
    "hook_k": "key",
    "attn.q_norm.hook_in": "query",
    "attn.q_norm.hook_out": "query",
    "attn.k_norm.hook_in": "key",
    "attn.k_norm.hook_out": "key",
}


@dataclass(frozen=True)
class TlensRead:
    """How to reproduce one TransformerLens hook -- or one head of it -- from an interp-engine capture.

    :func:`tlens_hook_to_point` answers "which point IS this hook" and refuses wherever the answer is
    "none, but here is the arithmetic". This is the arithmetic, packaged, for the caller that holds a
    SAELens config and just wants the activations its SAE was trained on::

        read = tlens_read(sae.cfg.hook_name, model, head_index=sae.cfg.hook_head_index)
        cache = capture(model, tokens, [read.address])
        acts = read.apply(cache[read.address])

    ``address`` is what to capture. ``apply`` then

    * divides by the tensor's own RMS, gain excluded, when ``pre_gain_eps`` is set -- the
      ``ln1``/``ln2.hook_normalized`` case, which is reproduced from the norm's input rather than
      mapped (see :func:`tlens_normalized_hook`);
    * splits the last axis into ``head_count x head_dim`` and returns head ``head_index`` when one is
      set, giving TransformerLens' ``act[:, :, head_index]``, ``[..., d_head]``. Without one it
      returns the capture in our layout, which is flattened where TransformerLens' is per head.

    Everything ``apply`` needs is resolved when the read is built, against the model, so applying it
    takes no model and is the same on either backend.
    """

    hook_name: str
    address: Address
    layer: int | None = None
    head_index: int | None = None
    head_count: int | None = None
    head_dim: int | None = None
    #: Whether the capture already carries a head axis (a per-head QK-norm), so no split is needed.
    per_head_capture: bool = False
    pre_gain_eps: float | None = None

    def apply(self, captured: torch.Tensor) -> torch.Tensor:
        """Turn the tensor captured at :attr:`address` into what TransformerLens' hook returned."""
        out = captured
        if self.pre_gain_eps is not None:
            from interp_engine.capture import pre_gain_normalized

            out = pre_gain_normalized(out, self.pre_gain_eps)
        if self.head_index is None:
            return out
        assert self.head_count is not None and self.head_dim is not None
        if self.per_head_capture:
            if tuple(out.shape[-2:]) != (self.head_count, self.head_dim):
                raise ValueError(
                    f"{self.hook_name!r}: expected a per-head capture ending in "
                    f"({self.head_count}, {self.head_dim}), got {tuple(out.shape)}"
                )
            return out[..., self.head_index, :]
        if out.shape[-1] != self.head_count * self.head_dim:
            raise ValueError(
                f"{self.hook_name!r}: the capture is {out.shape[-1]} wide, but {self.head_count} heads x "
                f"{self.head_dim} account for {self.head_count * self.head_dim}. Splitting anyway would "
                f"return a plausible mixture of heads, so this refuses."
            )
        return out.reshape(*out.shape[:-1], self.head_count, self.head_dim)[..., self.head_index, :]


def _head_shape(kind: str, layer: int, model: object) -> tuple[int, int]:
    """``(count, width)`` of ``kind``'s heads on ``layer``, read per layer off an ``EagerModel``/``ArchSpec``."""
    arch: Any = getattr(model, "arch", model)
    try:
        if kind == "query":
            return int(arch.n_heads), int(arch.head_dim_for_layer(layer))
        if kind == "key":
            return int(arch.kv_heads_for_layer(layer)), int(arch.head_dim_for_layer(layer))
        if kind == "value":
            return int(arch.kv_heads_for_layer(layer)), int(arch.value_head_dim_for_layer(layer))
        return int(arch.n_heads), int(arch.value_head_dim_for_layer(layer))  # z
    except AttributeError as exc:
        raise UnmappedHook(
            f"{type(model).__name__} cannot say how many heads layer {layer} has or how wide they are; "
            f"pass the loaded EagerModel or its `.arch` to select a head"
        ) from exc


def _require_pre_sublayer_norms(hook_name: str, normalized: Address, model: object) -> None:
    """Refuse ``ln{1,2}.hook_normalized`` on a block that has no pre-sublayer norms to sit inside.

    OLMo-2/3 normalize only each sublayer's *output*, so there is no norm whose input is
    ``resid_pre``/``resid_mid``; TransformerLens' ``ln1``/``ln2`` there are the post-sublayer norms,
    and dividing the residual by its own RMS gives a right-shaped tensor with a cosine near zero
    against TransformerLens' (measured: 0.008 and -0.17 at OLMo-2-0425-1B layer 5). The pre-MLP norm
    is what the engine can locate, and a block without one has no pre-attention norm either on every
    family this engine knows, so its absence refuses both. Checked only where the module tree is at
    hand: a vLLM client carries none, and gets the arithmetic unchecked.
    """
    arch = getattr(model, "arch", None)
    pre_mlp_norm = getattr(arch, "pre_mlp_norm", None)
    if pre_mlp_norm is None or normalized.layer is None:
        return
    if pre_mlp_norm(normalized.layer) is None:
        raise UnmappedHook(
            f"{hook_name!r}: layer {normalized.layer} of {getattr(arch, 'architecture', 'this model')} has no "
            f"pre-sublayer norms (it normalizes each sublayer's output instead, as OLMo-2/3 do), so "
            f"TransformerLens' `ln1`/`ln2` there are post-sublayer norms whose input is the sublayer's "
            f"output, not the residual. Reproducing it from {normalized} would be wrong by a whole sublayer."
        )


def tlens_read(hook_name: str, model: object | None = None, head_index: int | None = None) -> TlensRead:
    """Plan the capture that reproduces TransformerLens hook ``hook_name``, optionally one head of it.

    The superset of :func:`tlens_hook_to_point` a SAELens-config consumer needs: everything that maps
    maps the same way (so pass ``model`` for the same reasons), and on top of it

    * ``blocks.{i}.ln1.hook_normalized`` / ``ln2.hook_normalized`` -- refused by
      :func:`tlens_hook_to_point` because no point IS that tensor -- become a capture of the norm's
      input plus the pre-gain division, with the epsilon read off the model's config. RMS-norm
      families only: on a LayerNorm family TransformerLens' hook also subtracts the mean, which this
      does not reproduce, so it refuses there, and on OLMo-2/3, which have no pre-sublayer norms
      for ``ln1``/``ln2`` to name. ``ln_final.hook_normalized`` stays refused (the final norm's input
      is not a per-layer point on every trunk);
    * ``head_index`` -- SAELens' ``hook_head_index`` -- selects one head of ``hook_z``, ``hook_v``,
      ``hook_q``, ``hook_k`` or a QK-norm boundary, which is TransformerLens' ``act[:, :, head]``.
      Head counts and widths are read *per layer* (Gemma-4's full-attention layers are wider), and
      ``value``/``key`` index KV heads, as TransformerLens' unrepeated ``hook_v``/``hook_k`` do. A
      head of ``hook_pattern`` is refused: its head is axis 1, so SAELens' index would select a
      query position there.

    Raises :class:`UnmappedHook` with the reason for anything it cannot reproduce faithfully.
    """
    if head_index is not None and head_index < 0:
        raise UnmappedHook(f"head_index must be non-negative, got {head_index}")

    normalized = tlens_normalized_hook(hook_name)
    if normalized is not None:
        if head_index is not None:
            raise UnmappedHook(f"{hook_name!r} is a d_model-wide norm tensor; it has no head axis to index")
        if model is None:
            raise UnmappedHook(
                f"{hook_name!r} is reproduced from the norm's input with the model's own epsilon; pass the model"
            )
        _require_pre_sublayer_norms(hook_name, normalized, model)
        from interp_engine.facts import rms_norm_eps_for_model

        eps = rms_norm_eps_for_model(model)
        if eps is None:
            raise UnmappedHook(
                f"{hook_name!r}: this model's norms are not RMS norms, and on a LayerNorm family "
                f"TransformerLens' `hook_normalized` also subtracts the mean, which `pre_gain_normalized` "
                f"does not. Capture {normalized} and center it yourself if that is the tensor you need."
            )
        return TlensRead(hook_name, normalized, layer=normalized.layer, pre_gain_eps=eps)

    address = tlens_hook_to_point(hook_name, model)
    match = _BLOCK_RE.match(hook_name)
    layer = int(match.group(1)) if match else None
    if head_index is None:
        return TlensRead(hook_name, address, layer=layer)

    suffix = match.group(2) if match else hook_name
    kind = _TLENS_HEAD_AXIS.get(suffix)
    if kind is None or layer is None:
        reason = (
            "its head is axis 1 ([batch, head, query, key]), so SAELens' `hook_head_index` would select a "
            "query position, not a head"
            if suffix in ("attn.hook_pattern", "hook_pattern", "attn.hook_attn_scores", "hook_attn_scores")
            else "it has no head axis"
        )
        raise UnmappedHook(f"Cannot select head {head_index} of TransformerLens hook {hook_name!r}: {reason}.")
    if model is None:
        raise UnmappedHook(
            f"Selecting a head of {hook_name!r} needs the head count and width of layer {layer}, which "
            "vary per layer on some families; pass the loaded model"
        )
    count, width = _head_shape(kind, layer, model)
    if head_index >= count:
        raise UnmappedHook(f"{hook_name!r} has {count} heads on layer {layer}; head_index {head_index} is out of range")
    per_head = False
    if address.name in ("q_norm_in", "q_norm_out", "k_norm_in", "k_norm_out"):
        shape = _qk_norm_shape(model)[1]
        per_head = str(getattr(shape, "value", shape)) == "per_head"
    return TlensRead(
        hook_name,
        address,
        layer=layer,
        head_index=head_index,
        head_count=count,
        head_dim=width,
        per_head_capture=per_head,
    )


def _split(point: str | Address, layer: int | None) -> tuple[str, int, Address]:
    """Read ``(name, layer, address)`` out of either calling convention.

    Both are supported because the tuple-shaped one is what every existing call site uses and the
    address-shaped one is what carries the coordinates worth refusing over.
    """
    address = point if isinstance(point, Address) else Address(point, layer)
    if address.layer is None:
        raise UnmappedHook(f"{address} has no layer, and a foreign name needs one to index a block")
    return address.name, address.layer, address


def point_to_tlens_hook(point: str | Address, layer: int | None = None) -> str:
    """Map a canonical point to its TransformerLens hook name.

    ``mlp_out_post``/``attn_out_post`` emit the block-level hooks, which is where TransformerLens
    puts the residual contribution; ``mlp_out``/``attn_out`` emit the submodule hooks. So a
    round-trip through :func:`tlens_hook_to_point` with a sandwich-norm ``model`` returns what it
    started with. ``resid_streams`` behaves the same way against a hyper-connection ``model``.

    Model-blind in a way the forward direction is not, because there is no model to consult: a point
    is spelled the same whatever it is asked about. That shows on a hyper-connection trunk, where
    ``resid_post`` still emits ``blocks.{i}.hook_resid_post`` -- a name TransformerLens 3's
    DeepSeek-V4 bridge does not register, having cleared the alias. Nothing here can tell, and the
    engine refuses the bare point on such a trunk well before a caller reaches this function.

    Takes an :class:`~interp_engine.address.Address` or the ``(point, layer)`` pair. An address
    carrying a coordinate TransformerLens cannot express raises rather than losing it -- see
    :func:`_refuse_unmappable_coordinates`. The one global point with a name, ``final_norm``, takes
    no layer and emits ``unembed.hook_in``.
    """
    name = point.name if isinstance(point, Address) else point
    if name in _POINT_TO_TLENS_GLOBAL:
        if (point.layer if isinstance(point, Address) else layer) is not None:
            raise UnmappedHook(f"{name!r} is a global point and takes no layer")
        return _POINT_TO_TLENS_GLOBAL[name]
    point, layer, address = _split(point, layer)
    _refuse_unmappable_coordinates(address, "TransformerLens", "blocks.{i}.{hook}")
    if point not in _POINT_TO_TLENS:
        # Two different failures, and the caller's next move differs: a point that is ours alone
        # needs a different approach, a misspelled one needs a correction.
        known = point in known_names() | hyper_connection_names()
        reason = (
            "is a canonical point that TransformerLens has no equivalent for" if known else "is not a canonical point"
        )
        raise UnmappedHook(
            f"{point!r} {reason} (mappable: {', '.join(sorted({*_POINT_TO_TLENS, *_POINT_TO_TLENS_GLOBAL}))})"
            + (f"; ours alone: {', '.join(sorted(UNMAPPED_TLENS))}" if known else "")
        )
    return f"blocks.{layer}.{_POINT_TO_TLENS[point]}"


def nnsight_accessor_to_point(accessor: str) -> Address:
    """Map an nnterp ``StandardizedTransformer`` accessor like ``mlps_output[7]`` to an address.

    Model-independent by construction: nnterp's accessors are plain module I/O, so ``mlps_output``
    is the raw MLP output on every architecture -- which is what our ``mlp_out`` is too.
    """
    match = _NNSIGHT_RE.match(accessor.strip())
    if not match:
        raise UnmappedHook(f"Cannot parse an nnsight accessor out of {accessor!r} (expected 'mlps_output[7]')")
    name, layer = match.group(1), int(match.group(2))
    if name not in _NNSIGHT_TO_POINT:
        raise UnmappedHook(
            f"nnsight accessor {name!r} has no canonical point (known: {', '.join(sorted(_NNSIGHT_TO_POINT))})"
        )
    return Address(_NNSIGHT_TO_POINT[name], layer)


def point_to_nnsight_accessor(point: str | Address, layer: int | None = None) -> str:
    """Map a canonical point to an nnterp accessor.

    Raises for points nnterp has no accessor for -- ``z``, ``value`` and ``attn_probs`` live inside
    the attention module, which nnterp does not standardize, and the ``*_post`` points have no
    nnsight equivalent at all since nnsight is unaware of post-sublayer norms. Also raises for an
    address carrying a coordinate the accessor's single subscript cannot hold.
    """
    point, layer, address = _split(point, layer)
    _refuse_unmappable_coordinates(address, "nnterp", "accessor[i]")
    if point not in _POINT_TO_NNSIGHT:
        raise UnmappedHook(
            f"Canonical point {point!r} has no nnterp accessor (mappable: {', '.join(sorted(_POINT_TO_NNSIGHT))})"
        )
    return f"{_POINT_TO_NNSIGHT[point]}[{layer}]"
