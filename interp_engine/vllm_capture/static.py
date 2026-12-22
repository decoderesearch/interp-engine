"""Static taps under CUDA graphs: preallocated ``copy_`` reads and live-read writes.

Installed at the end of ``Worker.load_model``, before vLLM captures graphs. A non-empty static
set forces vLLM's breakable path (``VLLM_USE_BREAKABLE_CUDAGRAPH=1``): graph replay stays,
torch.compile does not. Dynamo traces a parent ``add_`` onto the wrong inner width (GPT-2
``c_fc`` is 4d); ``add_eager`` keeps the wrap as ordinary PyTorch. ``static_points=[]`` has no
wrap and keeps inductor.

The static set is chosen at engine build and carried into the worker process via
:data:`STATIC_ENV`. Request ``points=`` only filter that set; a miss is refused on the client.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from interp_engine.address import Address, format_address, parse_address, to_address
from interp_engine.facts import is_linear_attention_layer, unclassified_layer_kinds
from interp_engine.hooks import hidden_arg_index, hidden_from_call
from interp_engine.points import steer_refusal_reason
from interp_engine.steer_specs import SteerMethod
from interp_engine.vllm_capture._demux import _ensure_patched, _get_demux, _resolve_rid
from interp_engine.vllm_capture._hooks import (
    flat_value,
    layer_return_tensor,
    position_mask,
    returns_full_residual,
    value_columns,
)
from interp_engine.vllm_capture._payload import attn_payload_key, decode_capture_payload, encode_payload_dict
from interp_engine.vllm_capture._tp import gather_attn_role, gather_capture, raise_if_any_rank_failed
from interp_engine.vllm_capture._tree import (
    _INPUT_POINTS,
    _KWARG_INPUT_POINTS,
    _SINGLE_STREAM_POINTS,
    LAYER_RETURN_INDEX,
    MHC_KERNEL_POINTS,
    _absent_mhc_reason,
    _get_layers,
    _worker_model,
    fused_qk_norm_derivation,
    fused_qk_norm_write_reason,
    resolve_capture_module,
    scale_capture,
)
from interp_engine.vllm_capture.loop import (
    current_visit,
    layer_at,
    loop_final_tap,
    looped_resid_write_reason,
    visit_of,
)
from interp_engine.vllm_capture.moe_experts import (
    ExpertDecomposition,
    ExpertWrite,
    adapter_for,
    block_inputs,
    find_moe_block,
    require,
)
from interp_engine.vllm_capture.static_program import StaticWriteProgram

#: Post-RoPE q/k/v at ``self_attn.attn``. Not a public capture point; ``capture_attention``
#: harvests the three roles and recomputes scores/probs.
ATTN_STATIC_POINT = "attn"
ATTN_STATIC_ROLES = ("q", "k", "v")

#: Points whose activation is one row per attention head rather than one ``d_model`` row, so their
#: static buffer is sized by :func:`_qk_norm_buffer_shape` rather than by ``d_model``.
QK_NORM_POINTS = frozenset({"q_norm_in", "q_norm_out", "k_norm_in", "k_norm_out"})

logger = logging.getLogger(__name__)

STATIC_ENV = "INTERP_ENGINE_STATIC"

#: vLLM env that keeps CUDA-graph replay and turns Dynamo off. Process-global; one process
#: cannot host a static engine and a compiled engine together.
BREAKABLE_ENV = "VLLM_USE_BREAKABLE_CUDAGRAPH"

#: vLLM env that keeps a shared-expert MoE's shared half on the main stream. Set beside
#: :data:`BREAKABLE_ENV` because a breakable graph captures one stream: vLLM overlaps the shared
#: experts on an auxiliary stream, and DeepSeek-V4's FP8 path allocates its quantized-input buffer
#: there (``per_token_group_quant_fp8_packed_for_deepgemm`` -> ``torch.empty_strided``), which during
#: capture is ``cudaErrorStreamCaptureUnsupported`` and takes the engine core down mid-capture. The
#: compiled path plans that allocation instead of making it, which is why only static needs this.
#: Costs the shared/routed overlap on such a trunk, and means nothing on a model without shared
#: experts. ``setdefault``, so an explicit setting is left alone.
SHARED_EXPERTS_STREAM_ENV = "VLLM_DISABLE_SHARED_EXPERTS_STREAM"

#: Set to ``1`` to make :func:`worker_install_static` drop a site this checkpoint does not carry
#: instead of raising. Off by default: a caller naming one point wants to hear that it is not there.
#: On for a caller holding a *set* built from a point list rather than from this architecture -- the
#: validator's static column -- where refusing at install costs every other point in the set too,
#: because static installs all of its wraps in ``Worker.load_model``. Each drop is logged, and the
#: client already reports the difference between what it asked for and what came back.
STATIC_SKIP_ABSENT_ENV = "INTERP_ENGINE_STATIC_SKIP_ABSENT"

#: Capture sizes we will step ``max_num_batched_tokens`` down through when static buffers would not
#: fit. 1024 is the floor; below that we refuse rather than OOM in graph capture.
_CAPTURE_SIZES = (16384, 8192, 4096, 2048, 1024)

#: The ``cudagraph_mode`` a linear-attention trunk has to run under. See
#: :func:`decode_only_graphs_reason`.
DECODE_ONLY_GRAPHS = "FULL_DECODE_ONLY"


#: Block kinds outside the canonical vocabulary whose family breaks the graph inside its own vLLM model
#: file, measured correct under static's breakable graphs: Inkling 2's ``hybrid_sliding`` (see
#: :func:`decode_only_graphs_reason`). They are not pinned to decode-only graphs.
MODEL_BREAKS_LAYER_KINDS = frozenset({"hybrid_sliding"})

#: Recurrent block kinds whose vLLM ops break the graph during capture, measured correct under static's
#: breakable graphs, so they are not pinned to decode-only graphs (see :func:`decode_only_graphs_reason`):
#: ``linear_attention`` (transformers' name for GatedDeltaNet on Qwen3.5 and OLMo-hybrid, and for the
#: Mamba2 mixer on Granite-4.0-H, Nemotron-H and Zamba2), ``mamba2`` (the legacy spelling of that
#: mixer), and ``conv`` / ``short_conv`` (LFM2's short convolution). The historical name is kept for
#: callers; read it as "recurrent kinds exempt from the pin".
BROKEN_RECURRENT_LAYER_KINDS = frozenset({"linear_attention", "mamba2", "conv", "short_conv"})

#: ``layer_types`` values that name a block with no sequence mixer at all -- Nemotron-H's MLP-only and
#: MoE-only blocks -- so no recurrent state to capture wrong. :func:`is_linear_attention_layer` counts
#: them as "no softmax attention", which is right for ``attn_probs`` and says nothing about graphs.
NO_MIXER_LAYER_KINDS = frozenset({"mlp", "moe"})

#: Architectures whose recurrent mixer is vLLM's Mamba v1 ``mamba_mixer``, which has no eager break
#: inside breakable graphs. transformers 5 writes their Mamba blocks as ``linear_attention``, the same
#: kind as the measured mixers above, so the kind alone cannot keep them pinned: these are pinned by
#: name. vLLM 0.35 no longer serves any of them (removed in 0.34), so this is the guard for a vLLM that
#: brings one back.
MAMBA_V1_ARCHITECTURES = frozenset({"JambaForCausalLM", "MambaForCausalLM", "FalconMambaForCausalLM"})


def decode_only_graphs_reason(
    layer_types: Sequence[str] | None, n_layers: int, architecture: str | None = None
) -> str | None:
    """Why this trunk must capture graphs for decode only under static, or None.

    Static needs graph replay with torch.compile off (:func:`apply_breakable_env`). A recurrent op that
    reads per-request state from the forward context has to run as an eager break inside such a graph
    (``eager_break_during_capture``); captured whole, its capture-time branches and state addressing
    are frozen into the graph and replayed for every later step. Where vLLM gives an op that break,
    static keeps vLLM's graphs; where it does not, or where the kind is one this engine cannot
    classify, prefill runs eagerly and only decode replays graphs (``FULL_DECODE_ONLY``). The cost of
    pinning is a slower prefill; the cost of not pinning is a wrong answer nothing warns about.

    **GatedDeltaNet (``linear_attention``) is not pinned.** Before vLLM 0.35 its Qwen ops carried no
    break, and ``Qwen/Qwen3.5-0.8B`` (24 layers, 18 GatedDeltaNet to 6 softmax) came back as a whole
    wrong forward under breakable ``PIECEWISE`` graphs: unrelated greedy text, and every captured point
    uncorrelated with the hooked column at every layer, layer 0 included -- reproduced on plain
    ``vllm.LLM`` with nothing of this package in the process (vllm-project/vllm#54361 is the fix).
    vLLM 0.35, which this package pins, wraps every Qwen GDN op (and the Kimi, OLMo-hybrid and Bailing
    ones) in that break and turns breakable graphs on for Qwen3.5 itself. Measured there on
    Qwen3.5-0.8B (RTX PRO 6000): breakable ``PIECEWISE`` and ``FULL_AND_PIECEWISE`` give vLLM's own
    default prompt logprobs bit for bit at all 69 prompt lengths from 1 to 1000; static with graphs
    reads ``resid_post`` on GatedDeltaNet and softmax layers bit for bit against a hooked step padded
    to the same rows, at 1-300 tokens (``tests/test_linear_attention_static_gpu.py``, which fails if
    a later vLLM brings the bug back).

    **Mamba2 and short-conv hybrids are not pinned either.** vLLM 0.35 breaks ``mamba_mixer2`` and
    ``short_conv``, and with the pin forced off static's ``resid_post`` on recurrent and softmax layers
    is the hooked step padded to the same rows bit for bit at every prompt length 1-300, on an RTX 5090
    (``tests/test_hybrid_static_gpu.py``): ``LiquidAI/LFM2-350M`` (``conv``),
    ``tiiuae/Falcon-H1-0.5B-Base`` (a Mamba2 mixer beside attention in every ``hybrid`` layer),
    ``ibm-granite/granite-4.0-h-350m`` and ``nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`` (Mamba2, written
    ``linear_attention``), and ``allenai/Olmo-Hybrid-7B`` (OLMo's GatedDeltaNet). Nemotron-H's MLP-only
    blocks (``mlp``, :data:`NO_MIXER_LAYER_KINDS`) have no mixer to pin for. The exemption is by kind,
    so it also covers families on these kinds that were not measured here (Qwen3-Next, Zamba2,
    Kimi-Linear, Bailing-linear); every recurrent mixer vLLM 0.35 still serves -- the GatedDeltaNet and
    KDA variants, ``mamba_mixer2``, ``short_conv`` and Bailing's linear attention -- carries the break.

    **Still pinned:** Mamba v1 (``mamba_mixer``, which vLLM does not break) -- by architecture,
    :data:`MAMBA_V1_ARCHITECTURES`, because transformers names its blocks ``linear_attention`` too --
    and by kind ``mamba`` and ``recurrent`` (RecurrentGemma), which are unmeasured; and any kind this
    engine cannot classify, since ``is_linear_attention_layer`` reports an unknown kind as attention so
    that its family still loads.

    Inkling 2 is not pinned. Its ``hybrid_sliding`` blocks carry short convolutions, but vLLM marks
    Inkling breakable and breaks inside its own model file, and PIECEWISE static on Inkling-2-Mini
    (vLLM 0.35, RTX PRO 6000) gives the same numbers as plain ``vllm.LLM`` with its default graphs,
    digit for digit, at every prompt length 1-64 (:data:`MODEL_BREAKS_LAYER_KINDS`). Neither matches a
    single-request ``enforce_eager=True`` run at about half those lengths, by 3.5-8.5% on
    ``resid_post`` at the last visit: Inkling's prefill is not batch-invariant. A graph pads the step to
    its captured row count, some of Inkling's GEMMs round differently with the row count (on H100,
    cuBLAS in the attention output projection; SM120 switches from a small-M kernel to cuBLAS above 16
    rows), and the looped trunk runs every layer twice, which amplifies it. Eager with a second prompt
    filling the step to the same row count gives the graphed numbers bit for bit
    (vllm-project/vllm#75497). That is ordinary vLLM behaviour on any batch, so static keeps vLLM's
    graphs on Inkling, as on every other softmax trunk; results independent of the batch need
    batch-invariant kernels (``VLLM_BATCH_INVARIANT=1``; the SM120 support is vllm-project/vllm#70529
    and #70471, open).

    Running a pinned prefill eagerly costs little: the static wraps are ordinary PyTorch
    (``add_eager``), so they still fire, capture reads a prefill anyway, and decode -- where replay is
    the throughput win -- keeps its graphs.
    """
    tail = (
        "vLLM gives such a block no eager break inside breakable CUDA graphs (static runs graphs with "
        "torch.compile off), and a recurrent op captured whole replays its capture-time state; its "
        f"static prefill is unmeasured, so graphs are captured for decode only ({DECODE_ONLY_GRAPHS})."
    )
    if architecture in MAMBA_V1_ARCHITECTURES:
        return f"{architecture} runs vLLM's Mamba v1 mixer (mamba_mixer), and {tail}"
    kinds = tuple(layer_types or ())
    if not kinds:
        return None
    exempt = BROKEN_RECURRENT_LAYER_KINDS | NO_MIXER_LAYER_KINDS
    linear = [
        layer
        for layer in range(min(n_layers, len(kinds)))
        if is_linear_attention_layer(kinds, layer) and str(kinds[layer]).lower() not in exempt
    ]
    unknown = tuple(kind for kind in unclassified_layer_kinds(kinds) if kind not in MODEL_BREAKS_LAYER_KINDS)
    if not linear and not unknown:
        return None
    if linear:
        return f"{len(linear)} of {n_layers} layers are recurrent ({kinds[linear[0]]}), and {tail}"
    return (
        f"layer_types names {len(unknown)} block kind(s) this engine cannot classify "
        f"({', '.join(unknown)}), so whether they are recurrent is unknown here, and {tail}"
    )


#: The upstream issue behind :func:`sm100_cudagraph_refusal_reason`.
SM100_CUDAGRAPH_ISSUE = "https://github.com/vllm-project/vllm/issues/55238"

#: The one setting measured to make that capture correct again.
SM100_CUDAGRAPH_WORKAROUND = "VLLM_BATCH_INVARIANT=1"

#: Checkpoints measured wrong under a static set on compute capability 10.x. Exact ids rather than a
#: glob over MoE Gemma 4: this is the one that was measured, and refusing a checkpoint nobody has
#: tested trades a silent wrong answer for a wrong refusal.
SM100_CUDAGRAPH_MODELS = ("google/gemma-4-26B-A4B-it",)


def sm100_cudagraph_refusal_reason(
    hf_id: str | None,
    capability: tuple[int, int] | None,
    *,
    cudagraph_mode: str = "",
    batch_invariant: bool = False,
) -> str | None:
    """Why this checkpoint cannot be captured under a static set on this GPU, or None.

    A static set needs graph replay with torch.compile off, and on compute capability 10.x (B200,
    B300) vLLM's own greedy output moves under exactly that: up to 6.8 nats of logprob and a different
    token, deterministic, and bit-identical on 9.x and 12.x. It follows CUDA-graph padding rather than
    the prompt, so no choice of prompt avoids it, and the taps sit downstream -- they would report a
    forward pass vLLM itself gets wrong, at every point of the affected layers.

    Refused rather than worked around quietly. ``VLLM_BATCH_INVARIANT=1`` fixes it but changes kernel
    selection for the whole run, which is a decision about what the captured numbers mean, and that
    belongs to the caller. See :data:`SM100_CUDAGRAPH_ISSUE` and validator/comparison/engine_bugs.py.
    """
    if not hf_id or hf_id not in SM100_CUDAGRAPH_MODELS:
        return None
    if capability is None or capability[0] != 10:
        return None
    # Either of these removes the defect: the flag was measured bit-identical at every prompt length,
    # and without replay there is no padding to be wrong about.
    if batch_invariant or str(cudagraph_mode).upper() == "NONE":
        return None
    return (
        f"{hf_id} on compute capability {capability[0]}.{capability[1]}: vLLM's own output moves under "
        "CUDA-graph replay with torch.compile off, which is what a static set requires -- up to 6.8 nats "
        "of logprob and a different greedy token -- so these taps would read a forward pass vLLM itself "
        f"gets wrong ({SM100_CUDAGRAPH_ISSUE}). Set {SM100_CUDAGRAPH_WORKAROUND} to capture anyway, or "
        "use the hooked `vllm` backend, or capture on capability 9.x/12.x."
    )


def multi_stream_refusal_reason(name: str, n_streams: int) -> str | None:
    """Why ``name`` cannot be declared as a static tap on a trunk carrying ``n_streams`` residual streams, or None.

    The client-side twin of ``_tree._multi_stream_residual_reason``, which answers the same question
    from a live module inside the worker. Static installs every wrap in ``Worker.load_model``, so a
    refusal there arrives as ``EngineCore failed to start`` with the reason buried in a worker
    traceback, and one unaskable point costs the whole engine rather than one row. ``n_streams`` comes
    off the config, so this can answer before any weights load.
    """
    if int(n_streams) <= 1 or name not in _SINGLE_STREAM_POINTS:
        return None
    return (
        f"{name} names one residual stream, and this trunk carries {n_streams} (hyper-connections). "
        "Declare 'resid_streams' for the stack, 'attn_stream_collapse' / 'mlp_stream_collapse' for "
        "the d_model vector a sublayer reads, or 'attn_out' / 'mlp_out' for a sublayer's own output."
    )


def static_unsupported_reason(name: str, *, looped: bool = False) -> str | None:
    """Why ``name`` cannot be declared as a static tap, or None when a wrap can serve it.

    ``final_norm`` can be read on a looped trunk, where it is the visit loop's final tap rather than
    a module hanging off the trunk (:func:`~interp_engine.vllm_capture.loop.loop_final_tap`).
    """
    if looped and name == "final_norm":
        return None
    if name in {"attn_scores", "attn_probs"}:
        return (
            f"{name} is rebuilt off-kernel from post-RoPE q/k. Declare "
            f"Address({ATTN_STATIC_POINT!r}, layer) to copy_ those tensors instead; "
            "capture_attention recomputes the matrix from them."
        )
    if name in {"embeddings", "final_norm"}:
        return f"{name} hangs off the trunk rather than a decoder layer; a static tap wraps a layer module."
    return None


#: The MoE expert points. A static read of one is an eager break at the MoE block that rebuilds it from
#: the block's input into a ``[max_n, top_k(, d_expert)]`` buffer (:func:`_install_expert_static`).
EXPERT_STATIC_POINTS = frozenset({"expert_act", "expert_indices", "expert_weights", "expert_gate", "expert_up"})


def static_write_refusal_reason(name: str) -> str | None:
    """Why ``name`` cannot be declared as a static write, beyond :func:`static_unsupported_reason`."""
    if name in EXPERT_STATIC_POINTS and name != "expert_act":
        return (
            f"{name} is rebuilt from the MoE block's input rather than read off a tensor the model goes on "
            "to use, so there is nothing to write. Steer one expert's neurons at 'expert_act', which static "
            "writes as a correction to the MoE block's output (see _install_expert_static)."
        )
    return None


def apply_breakable_env(reads: Sequence[Address], writes: Sequence[Address]) -> None:
    """Force breakable graphs when static has taps. No-op for generation-only (``[]``).

    Call next to setting :data:`STATIC_ENV`, before ``AsyncLLM.from_engine_args``. vLLM reads
    this flag while building ``VllmConfig`` and disables inductor (``compilation_config.mode``
    NONE). An explicit ``VLLM_USE_BREAKABLE_CUDAGRAPH=0`` is refused rather than overwritten.
    """
    if not reads and not writes:
        return
    current = os.environ.get(BREAKABLE_ENV)
    if current == "0":
        raise ValueError(
            "backend='vllm-static' needs VLLM_USE_BREAKABLE_CUDAGRAPH=1 (CUDA-graph replay "
            "without torch.compile), and this process has it set to 0. Unset it, or use "
            "backend='vllm' (hooked) or backend='vllm-generate' (graphs, no taps), neither of "
            "which reads that flag."
        )
    os.environ[BREAKABLE_ENV] = "1"
    os.environ.setdefault(SHARED_EXPERTS_STREAM_ENV, "1")


def resid_stream_aliases(address: Address) -> tuple[Address, ...]:
    """Same residual add: ``resid_pre[L]`` is the output of layer ``L-1`` (``resid_post[L-1]``)."""
    if address.layer is None:
        return (address,)
    layer = int(address.layer)
    if address.name == "resid_pre" and layer > 0:
        return (address, Address("resid_post", layer - 1))
    if address.name == "resid_post":
        return (address, Address("resid_pre", layer + 1))
    return (address,)


def steer_write_for_sae_point(address: Address) -> Address | None:
    """Static write that ``/steer/completion`` will ask for, given an SAE capture point.

    Encode stays on ``address``. Steer remaps ``resid_pre[L]`` to ``resid_post[L-1]``. Layer 0
    would be embeddings, which static cannot wrap.
    """
    if address.name == "resid_pre":
        if address.layer is None or int(address.layer) <= 0:
            return None
        mapped = Address("resid_post", int(address.layer) - 1)
    else:
        mapped = address
    if static_unsupported_reason(mapped.name) is not None:
        return None
    return mapped


def encode_static_env(reads: Sequence[Address], writes: Sequence[Address]) -> str:
    """JSON for :data:`STATIC_ENV`: ``{"reads": [[name, layer], ...], "writes": [...]}``."""

    def _rows(addrs: Sequence[Address]) -> list[list[object]]:
        return [[a.name, a.layer] for a in addrs]

    return json.dumps({"reads": _rows(reads), "writes": _rows(writes)})


def decode_static_env(raw: str | None) -> tuple[list[Address], list[Address]] | None:
    """Parse :data:`STATIC_ENV`. None means hooked vLLM (no static). Empty lists are generation-only."""
    if not raw:
        return None
    payload = json.loads(raw)

    def _addrs(rows: object) -> list[Address]:
        out: list[Address] = []
        for name, layer in rows:  # type: ignore[misc]
            out.append(Address(str(name), None if layer is None else int(layer)))
        return out

    return _addrs(payload.get("reads") or []), _addrs(payload.get("writes") or [])


def resolve_static_points(
    static_points: Sequence[Address | str | tuple[str, int]] | str | None,
    *,
    n_layers: int,
    n_streams: int,
    static_writes: Sequence[Address | str | tuple[str, int]] | None = None,
    enforce_eager: bool | None = None,
    looped: bool = False,
) -> tuple[list[Address], list[Address], bool]:
    """Resolve caller static kwargs into ``(reads, writes, graph_replay)``.

    ``graph_replay`` is False only when static is omitted and ``enforce_eager`` is not False
    (today's hooked vLLM). ``static_points="auto"`` or ``enforce_eager=False`` with no list
    declares ``resid_post`` at every layer on a conventional trunk, and ``resid_streams`` at
    every layer on a hyper-connection trunk -- to read AND to write.

    Auto covers the write because the two are one decision for the caller who asks for it. ``auto``
    says "serve the residual endpoints on this engine", and read taps alone serve half of them: a
    lens read-out works, and every steer, ablation and swap derived from that read-out is refused
    for want of a site at the very address already being tapped. Nothing in the caller's vocabulary
    distinguished the two halves, either -- ``static_writes`` is a list of addresses, so asking for
    the write meant restating every layer of a set ``auto`` had just built.

    An explicit list is left alone, since a caller who named the points named what they wanted. So
    is ``static_writes=[]``, which is how to ask for the reads without the write sites. That is a
    capability switch and no longer a memory one: a write delta is one row whatever the batch size
    (:func:`_alloc_site`), so it costs kilobytes and never steps ``max_num_batched_tokens`` down.
    """
    # `None` and `[]` mean different things here and nowhere else in this signature: the first is
    # "say nothing about writes", which auto fills in, and the second is "no writes", which it must
    # not. Read before the comprehension below, which cannot tell them apart.
    writes_declared = static_writes is not None
    writes = [to_address(a) for a in (static_writes or ())]
    graph = static_points is not None or bool(writes) or enforce_eager is False
    if not graph:
        return [], [], False
    if enforce_eager is True and (static_points is not None or writes):
        raise ValueError(
            "a static tap set is recorded into CUDA graphs, which is enforce_eager=False, so "
            "enforce_eager=True contradicts it. Drop enforce_eager, or use backend='vllm' for "
            "the hooked engine that needs it."
        )

    auto = False
    if static_points is None:
        # Writes without a read list stay writes-only: naming a write site is already explicit
        # about what this engine is for, and auto-reading every layer beside it is not implied.
        auto = not writes
        reads: list[Address] = _auto_reads(n_layers, n_streams, looped=looped) if auto else []
    elif isinstance(static_points, str):
        if static_points != "auto":
            raise ValueError(f"static_points must be 'auto', a list of addresses, or []; got {static_points!r}")
        reads = _auto_reads(n_layers, n_streams, looped=looped)
        auto = True
    else:
        reads = [to_address(a) for a in static_points]
    if auto and not writes_declared:
        writes = [a for a in reads if a.layer is not None]

    for address in (*reads, *writes):
        reason = static_unsupported_reason(address.name, looped=looped) or multi_stream_refusal_reason(
            address.name, n_streams
        )
        if reason is not None:
            raise ValueError(f"cannot static {address}: {reason}")
        if looped and address.name == "final_norm":
            if address in writes:
                raise ValueError(f"cannot static-write {address}: it is what the model decodes, read-only")
            continue
        if address.layer is None:
            raise ValueError(f"static sites need a layer index; got {address}")
        if not 0 <= int(address.layer) < n_layers:
            raise ValueError(f"static site {address} is out of range for n_layers={n_layers}")
    for address in writes:
        reason = static_write_refusal_reason(address.name) or steer_refusal_reason(address.name)
        if reason is not None:
            raise ValueError(f"cannot static-write {address}: {reason}")
    return reads, writes, True


def _auto_reads(n_layers: int, n_streams: int, *, looped: bool = False) -> list[Address]:
    if n_streams > 1:
        return [Address("resid_streams", i) for i in range(n_layers)]
    reads = [Address("resid_post", i) for i in range(n_layers)]
    # A looped trunk decodes a mix of every block, not its last visit's partial: the lens's last
    # layer reads this instead (`lens_reads_final_output`).
    return [*reads, Address("final_norm")] if looped else reads


def _dtype_bytes_from_name(name: Any) -> float | None:
    """Bytes per parameter for a dtype named as a string, or None when the name is unrecognized.

    Delegates to :func:`interp_engine.memory.dtype_bytes_or_none`, which is the canonical table. Two
    copies of this are a silent 2x waiting to happen: the widths decide whether a checkpoint is
    priced at 4-bit or 8-bit, and a table that disagreed with itself across two modules would be
    wrong in the direction that OOMs, in one module only, with nothing to point at it.

    Imported inside the function rather than at module scope purely to keep this module's import
    graph flat; ``memory`` imports nothing heavy, so the cost is one ``sys.modules`` hit.
    """
    from interp_engine.memory import dtype_bytes_or_none

    return dtype_bytes_or_none(name)


def _storage_dtype_bytes(config: Any) -> float:
    """Bytes per parameter as stored, not the compute dtype. FP8 checkpoints are ~1."""
    q = getattr(config, "quantization_config", None)
    if q is None:
        from interp_engine.facts import text_config

        q = getattr(text_config(config), "quantization_config", None)
    method = ""
    if isinstance(q, dict):
        method = str(q.get("quant_method") or q.get("quantization") or "").lower()
    elif q is not None:
        method = str(getattr(q, "quant_method", "") or getattr(q, "quantization", "") or "").lower()
    if any(tag in method for tag in ("fp4", "nvfp4", "mxfp4")):
        return 0.5
    if any(tag in method for tag in ("fp8", "compressed-tensors", "finegrained_fp8", "modelopt_fp8")):
        return 1
    dt = getattr(config, "torch_dtype", None)
    name = str(dt).lower() if dt is not None else ""
    if "float32" in name or name in {"float", "fp32"}:
        return 4
    return 2


def _expert_dtype_bytes(config: Any, default: float) -> float:
    """Bytes per parameter for the ROUTED EXPERT weights, which need not be the model's dtype.

    An MoE family may store its experts narrower than everything around them and say so in a field
    of its own rather than in ``quantization_config``, because the mixed precision is a property of
    the checkpoint and not of one quantization method. DeepSeek-V4-Flash is the case that matters:
    ``quant_method: fp8`` with ``expert_dtype: fp4``, and the routed experts are ~85% of its
    parameters, so pricing them at the model's byte overstates the checkpoint 271 GiB against a
    true 149 -- enough to refuse a static that fits with room to spare.
    """
    from interp_engine.facts import text_config

    for holder in (config, text_config(config)):
        size = _dtype_bytes_from_name(getattr(holder, "expert_dtype", None))
        if size is not None:
            return size
    return default


def _safetensors_index_bytes(hf_model_id: str) -> int | None:
    """``metadata.total_size`` from the shard index: the checkpoint's own byte count.

    Tried from the cache first and then FETCHED, because the alternative is
    :func:`_config_weight_bytes`, which is a lower bound by construction -- it counts attention, MLP
    and embeddings, so it misses norms, quantization scales, MTP heads and attention sinks, and lands
    anywhere from 0.48x to 1.0x of the truth across the families on this box. Under-counting weights
    is the direction that OOMs during graph capture, and a margin big enough to cover 0.48x would
    make the ladder useless on the families it is already right about.

    A few hundred KB of JSON against a model whose weights are about to be pulled anyway, so the
    fetch is worth a startup round-trip. It is also skipped entirely on a pod that pre-downloaded its
    weights, since the index ships beside them. Any failure -- offline, gated, single-file checkpoint
    with no index at all -- falls through to the config count.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None
    path = None
    for local_only in (True, False):
        try:
            path = hf_hub_download(hf_model_id, "model.safetensors.index.json", local_files_only=local_only)
            break
        except Exception:
            continue
    if path is None:
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.loads(handle.read())
    except OSError:
        return None
    total = (data.get("metadata") or {}).get("total_size")
    return int(total) if total else None


def _config_weight_bytes(config: Any) -> int:
    """Parameter bytes from config dims. Counts routed experts; the dense fallback does not.

    Routed experts are priced separately from everything else, at their own dtype -- see
    :func:`_expert_dtype_bytes`. Shared experts stay at the model's dtype: they are a single
    always-on MLP per layer, not part of the quantized routed bank.
    """
    from interp_engine import facts

    f = facts.resolve_facts(config)
    if not f.n_layers or not f.d_model:
        return 0
    cfg = facts.text_config(config)
    inter = int(getattr(cfg, "intermediate_size", 0) or 0) or 4 * f.d_model
    moe_inter = int(getattr(cfg, "moe_intermediate_size", 0) or 0) or inter
    q_dim, kv_dim = f.n_heads * f.head_dim, f.n_kv_heads * f.head_dim
    attn = f.d_model * (q_dim + 2 * kv_dim) + q_dim * f.d_model
    dense_mlp = 3 * f.d_model * inter
    routed_mlp = f.n_experts * 3 * f.d_model * moe_inter
    shared_mlp = f.n_shared_experts * 3 * f.d_model * moe_inter
    n_sparse = len(f.moe_layers) if f.n_experts else 0
    # Gemma-4's sparse layers keep their dense MLP beside the experts, so it is paid on every layer.
    # It stays at the model dtype either way -- it is not part of the quantized routed bank.
    n_dense = f.n_layers if f.dense_mlp_beside_experts else f.n_layers - n_sparse
    embeddings = f.vocab_size * f.d_model * (1 if f.tied_embeddings else 2)
    stored = _storage_dtype_bytes(config)
    at_model_dtype = f.n_layers * attn + n_dense * dense_mlp + n_sparse * shared_mlp + embeddings
    return int(at_model_dtype * stored + n_sparse * routed_mlp * _expert_dtype_bytes(config, stored))


def estimate_weight_bytes(
    n_layers: int = 0,
    d_model: int = 0,
    *,
    dtype_bytes: int = 2,
    config: Any = None,
    hf_model_id: str | None = None,
) -> int:
    """Weight bytes for the static VRAM ladder.

    Prefers the safetensors index ``total_size``, which is the checkpoint's own count, then a
    config-derived count that includes MoE experts, then a dense-transformer guess (the old
    formula). The last two are lower bounds -- see :func:`_safetensors_index_bytes` for why that
    matters enough to fetch a file over it.
    """
    if hf_model_id:
        indexed = _safetensors_index_bytes(hf_model_id)
        if indexed:
            return indexed
    if config is not None:
        counted = _config_weight_bytes(config)
        if counted:
            return counted
    hidden = max(int(d_model), 1)
    inter = 4 * hidden
    per_layer = (4 * hidden * hidden + 3 * hidden * inter) * dtype_bytes
    return int(n_layers * per_layer + 2 * 128_256 * hidden * dtype_bytes)


def quantized_on_load_bytes(weight_bytes: int, config: Any, quantization: str | None) -> int:
    """Weight bytes once vLLM's ``quantization=`` has narrowed a wider checkpoint at load.

    :func:`estimate_weight_bytes` prices the checkpoint as *stored*, and ``quantization="fp8"`` on a
    bf16 checkpoint halves every linear weight on the way in. Charging the stored total refused a
    static set for Llama-3.3-70B on a 96 GB card that holds its 68 GiB of fp8 weights beside a KV
    pool with room to spare. The arithmetic is :func:`interp_engine.memory.narrow_linear_weights`,
    the same rule the sizer prices, so the two cannot disagree about what fp8 costs. A scheme with no
    row in ``memory.VLLM_QUANTIZATION_NAMES``, or a checkpoint already stored at or below its width,
    changes nothing -- both are the direction that OOMs.
    """
    if not quantization or config is None:
        return int(weight_bytes)
    from interp_engine import facts
    from interp_engine.memory import QUANTIZATIONS, VLLM_QUANTIZATION_NAMES, narrow_linear_weights

    scheme = QUANTIZATIONS.get(VLLM_QUANTIZATION_NAMES.get(str(quantization).lower(), ""))
    if scheme is None:
        return int(weight_bytes)
    f = facts.resolve_facts(config)
    return narrow_linear_weights(
        int(weight_bytes),
        narrow=scheme.width,
        stored=_storage_dtype_bytes(config),
        embedding_params=f.vocab_size * f.d_model * (1 if f.tied_embeddings else 2),
    )


def static_read_width(
    reads: Sequence[Address],
    *,
    d_model: int,
    n_streams: int = 1,
) -> int:
    """Client-side width used to size static *read* buffers.

    ``resid_streams`` is ``n_streams * d_model`` elements per token. ``attn`` expands to three
    q/k/v buffers counted separately in ``n_sites``. Reads are the only per-token buffers: a write
    delta is one row (:func:`_alloc_site`), so the writes are not sized here and are not counted in
    ``n_sites`` either.
    """
    width = max(int(d_model), 1)
    if any(a.name == "resid_streams" for a in reads):
        return width * max(int(n_streams), 1)
    return width


def static_buffer_bytes(n_sites: int, max_n: int, width: int, *, dtype_bytes: int = 2) -> int:
    return int(n_sites) * int(max_n) * int(width) * int(dtype_bytes)


def kv_cache_width(
    *,
    n_kv_heads: int = 0,
    head_dim: int = 0,
    v_head_dim: int = 0,
    d_model: int = 0,
    latent_width: int = 0,
) -> int:
    """KV-cache elements per token per layer, K and V together, for the whole model.

    The floor term of the static ladder below: whatever room is left after weights and buffers
    still has to hold a KV cache, and this is what one token of it costs.

    ``latent_width`` wins when set: an MLA trunk caches one latent row per token in place of K and
    V (``facts.kv_latent_width``), 576 wide on DeepSeek-V3 and Kimi-K2 where the head dims would
    price 64 heads. ``2 * d_model`` -- the fallback when a caller has no head dims -- is the
    *pre-GQA* worst case and is wrong by 8x where static sizing is tight: Llama-3.3-70B caches 8 kv
    heads of 128 rather than 8192. That factor is the difference between fitting vLLM's default
    capture size and refusing to start.

    Model-wide head counts are what this wants, deliberately. Gemma-4 varies both by layer, and a
    floor that averages them is off by far less than the graph allowance it sits beside; asking per
    layer here would buy accuracy the term does not have anyway.
    """
    if int(latent_width) > 0:
        return int(latent_width)
    heads = max(int(n_kv_heads), 0)
    if heads <= 0 or int(head_dim) <= 0:
        return 2 * max(int(d_model), 1)
    return heads * (int(head_dim) + (int(v_head_dim) or int(head_dim)))


def fit_max_num_batched_tokens(
    *,
    n_sites: int,
    width: int,
    max_n: int,
    device_memory: int,
    gpu_memory_utilization: float,
    weight_bytes: int,
    max_model_len: int,
    kv_width: int,
    n_layers: int,
    tensor_parallel_size: int = 1,
    min_n: int = 0,
) -> int:
    """Largest capture size at or below ``max_n`` whose static buffers fit, or raise.

    The budget is per RANK, since ``device_memory`` is one card. ``weight_bytes`` is the WHOLE
    checkpoint and is divided here, because that is the term tensor parallelism actually shrinks per
    card and reading it as already-divided is how a 70B on two cards came to refuse a static that
    fits twice over. The static buffers are the term that does *not* shard -- a ``d_model``-wide tap
    is replicated on every rank -- so the fitted size is the same on one GPU as on eight.

    The KV floor is not divided by ``tensor_parallel_size`` even though the cache does shard: the
    split stops at the KV-head count (vLLM replicates a head it cannot divide), so dividing would be
    wrong in the direction that OOMs, and the term is ~1 GiB where the graph allowance beside it is
    3. See :func:`kv_cache_width` for the part of this that was worth getting exactly right.

    The 1024 floor is for ``"auto"`` / default ``max_n``: vLLM will not usefully serve with a
    tiny batch. A caller who already passed a smaller ``max_n`` (chunked-prefill tests) keeps it
    when it fits.

    ``min_n`` raises that floor to a size the *engine* will not start below, which is a different
    kind of limit and has to outrank the fit: shrinking under it trades an out-of-memory error for a
    refusal to boot, and the refusal comes from vLLM's scheduler talking about multimodal items,
    which reads as anything but a static-buffer problem. Above the floor it changes nothing --
    ``fitted == asked`` stays the common case. See :func:`interp_engine.facts.min_batched_tokens`.
    """
    graph_fudge = 3 * 1024**3
    tp = max(int(tensor_parallel_size), 1)
    min_kv = max(int(n_layers), 1) * max(int(max_model_len), 1) * max(int(kv_width), 1) * 2
    budget = int(gpu_memory_utilization * device_memory) - int(weight_bytes) // tp - graph_fudge - min_kv
    asked = int(max_n)
    floor = max(min(1024, asked), int(min_n))
    candidates = [max(asked, floor)] + [s for s in _CAPTURE_SIZES if s < asked]
    for n in candidates:
        if n < floor:
            continue
        if static_buffer_bytes(n_sites, n, width) <= max(budget, 0):
            return n
    need = static_buffer_bytes(n_sites, floor, width)
    raise ValueError(
        f"static buffers do not fit even at max_num_batched_tokens={floor} "
        f"({need} bytes for {n_sites} sites of width {width}; "
        f"budget {max(budget, 0)} bytes after weights/graphs/KV). "
        "Pass a smaller static_points set or more GPU."
    )


# --- worker state ------------------------------------------------------------


#: Ops static writes can serve. ``additive`` uses a static ``add_``; the rest read the live residual.
#: Every op :func:`~interp_engine.vllm_capture.steering._make_steer_modifier` builds, the lens's
#: three included: a lens intervention arrives here as the steering ops it is.
STATIC_WRITE_OPS = frozenset(m.value for m in SteerMethod)


@dataclass
class _WriteReq:
    """One request's write at one static site. Applied to that request's rows only."""

    modify: Callable[[torch.Tensor], torch.Tensor] | None = None
    vector: torch.Tensor | None = None
    skip_positions: tuple[int, ...] = ()
    prompt_len: int = 0
    steer_generated: bool = True


@dataclass(eq=False)
class _Site:
    address: Address
    buf: torch.Tensor | None = None
    delta: torch.Tensor | None = None
    module: torch.nn.Module | None = None
    modify: Callable[[torch.Tensor], torch.Tensor] | None = None
    lens_scope: dict[str, Any] | None = None
    #: Computes the point from :attr:`module`'s output instead of copying it: the fused QK-norm
    #: points, cut and normalized off the qkv projection (``_tree.fused_qk_norm_derivation``). A
    #: site with one is read-only and is always a *post* tap, whichever side its point's own module
    #: would have been read from.
    derive: Callable[[torch.Tensor], torch.Tensor] | None = None
    #: ``(max_n, *width)``: the per-token shape this site serves. A read ``buf`` is allocated at
    #: exactly this shape because every row differs. A write ``delta`` is one constant vector per
    #: token, so it is allocated ``(1, *width)`` and broadcast at add time. The row cap therefore
    #: cannot be read off whichever tensor happens to exist and is carried here instead. Left
    #: unset, it is taken from a buffer passed to the constructor, so a hand-built site still caps
    #: at that buffer's height.
    shape: tuple[int, ...] = ()
    #: Whether :attr:`delta` currently holds a write. Asked on the mHC path in place of asking the
    #: tensor: ``(delta != 0).any().item()`` is a device-to-host sync *inside the forward*, run once
    #: per stacked site per step, and each one drains the pipeline to fetch a single bool. Anything
    #: that writes ``delta`` owns this flag -- :func:`worker_set_static_delta` and
    #: :func:`worker_clear_static_delta` are the two that do.
    delta_set: bool = False
    #: On a looped trunk, the visit this site belongs to (its module runs on every pass); else None.
    visit: int | None = None
    #: The forward (:data:`_FORWARD`) whose MoE block last filled this expert site's buffer, or -1.
    #: A FULL decode graph replays the block without running Python, so the buffer still holds the
    #: prefill's rows: the harvest compares this to the current forward and refuses stale rows.
    written: int = -1

    def __post_init__(self) -> None:
        if not self.shape:
            given = self.buf if self.buf is not None else self.delta
            if given is not None:
                self.shape = tuple(given.shape)

    @property
    def rows(self) -> int:
        """Rows this site can serve. ``0`` when it holds no buffer at all, which means "no-op"."""
        if self.buf is None and self.delta is None:
            return 0
        return int(self.shape[0]) if self.shape else 0


#: One steer at ``expert_act`` on a static engine: the write and its position scope
#: (``steer_generated``, ``skip_positions``, ``prompt_len``; None for no scope).
_ExpertEntry = tuple[ExpertWrite, "dict[str, Any] | None"]


@dataclass(eq=False)
class _ExpertWriteSite:
    """A static write at ``expert_act.L``: what an eager break at the MoE block adds to its output.

    The fused kernel never exposes the activation, so there is no tensor to ``add_`` into. The write is
    the hooked engine's (:class:`~interp_engine.vllm_capture.moe_experts.ExpertWrite`): the down
    projection is linear, so a change ``delta`` to slot ``(t, e)`` moves the block's output by exactly
    ``scale * w[t, e] * W2[e] @ delta``. One eager break before the block works that out from its input
    (before, because some fused kernels write their output over their input); one after adds it to what
    the kernel returned. Both are ordinary PyTorch outside the recorded graph, so the routing-dependent
    shapes are fine, and every other op of the step stays in graphs.
    """

    address: Address
    block: Any
    kind: str
    n_experts: int
    d_expert: int
    device: torch.device
    visit: int | None = None
    #: ``set_static_delta``'s write, applied to every row until cleared.
    global_entry: _ExpertEntry | None = None
    #: Per request id: that request's write, applied to its rows only.
    reqs: dict[str, _ExpertEntry] = field(default_factory=dict)
    #: The correction the break before the block computed, for the break after it to add.
    pending: torch.Tensor | None = None

    @property
    def active(self) -> bool:
        return self.global_entry is not None or bool(self.reqs)


@dataclass
class StaticState:
    reads: dict[str, _Site] = field(default_factory=dict)
    writes: dict[str, _Site] = field(default_factory=dict)
    #: ``expert_act`` write sites by address, kept apart from :attr:`writes`: they have no delta buffer
    #: and no row in the write program, which serves only sites a static ``add_`` can land in.
    expert_writes: dict[str, _ExpertWriteSite] = field(default_factory=dict)
    harvest: dict[str, dict[str, list[torch.Tensor]]] = field(default_factory=dict)
    cap_points: dict[str, set[str]] = field(default_factory=dict)
    # Per request: the rows to send back, and the prompt length the harvest must have first.
    cap_rows: dict[str, tuple[list[int], int]] = field(default_factory=dict)
    lens_cursor: dict[str, int] = field(default_factory=dict)
    registered: set[str] = field(default_factory=set)
    write_reqs: dict[str, dict[str, _WriteReq]] = field(default_factory=dict)
    #: Why a request's capture was dropped mid-flight, by request id. Its rows are gone, so a
    #: read-out or collect raises this rather than return a sequence with a hole in it.
    failed: dict[str, str] = field(default_factory=dict)
    patched_execute: bool = False
    #: The write sites' device tables on a CUDA worker. When set, every write goes through it, so a
    #: FULL graph replays each request's own write. None on CPU, where the Python path serves.
    program: StaticWriteProgram | None = None


def _state(worker: object) -> StaticState | None:
    found = getattr(worker, "_ie_static", None)
    return found if isinstance(found, StaticState) else None


def _model_hidden_size(model: torch.nn.Module, layers: Iterable[torch.nn.Module]) -> int:
    """``d_model`` for static buffers. Not ``next(parameters()).shape[-1]``.

    On DeepSeek-V4 the first Parameter is often an mHC tensor whose last dim is
    ``hc_mult * hidden_size`` (16384, not 4096). Dividing ``hc_*_fn`` by that width
    reports one stream and allocates ``(max_n, 1, 16384)`` against a live stack of
    ``(tokens, 4, 4096)``.

    On a multimodal wrapper (Qwen3.5/3.8 ``ForConditionalGeneration``) the module's own
    ``hidden_size`` can be a vision width (16) while the decoder residual is
    ``text_config.hidden_size`` (5120). Sizing ``resid_mid`` from 16 dies in ``profile_run``.
    """

    def from_cfg(cfg: object) -> int:
        if cfg is None:
            return 0
        text = getattr(cfg, "text_config", None) or cfg
        for attr in ("hidden_size", "n_embd", "d_model"):
            value = getattr(text, attr, None)
            if isinstance(value, int) and value > 0:
                return value
        return 0

    for obj in (model, getattr(model, "model", None)):
        if obj is None:
            continue
        found = from_cfg(getattr(obj, "config", None))
        if found:
            return found
    for layer in layers:
        value = getattr(layer, "hidden_size", None)
        if isinstance(value, int) and value > 0:
            return value
        fn = getattr(layer, "hc_attn_fn", None)
        if fn is None:
            fn = getattr(layer, "hc_ffn_fn", None)
        hc = getattr(layer, "hc_mult", None)
        if fn is not None and hasattr(fn, "shape") and isinstance(hc, int) and hc > 1:
            width = int(fn.shape[-1])
            if width % hc == 0 and width // hc > 0:
                return width // hc
    for obj in (model, getattr(model, "model", None)):
        if obj is None:
            continue
        for attr in ("hidden_size", "n_embd", "d_model"):
            value = getattr(obj, attr, None)
            if isinstance(value, int) and value > 0:
                return value
    param = next(model.parameters())
    return int(param.shape[-1]) if param.ndim >= 1 else 0


def _hc_mult(layer: torch.nn.Module, d_model: int) -> int:
    """Stream count. Prefer ``layer.hc_mult``; else ``hc_*_fn`` last dim / ``d_model``."""
    explicit = getattr(layer, "hc_mult", None)
    if isinstance(explicit, int) and explicit > 0:
        return explicit
    fn = getattr(layer, "hc_attn_fn", None)
    if fn is None:
        fn = getattr(layer, "hc_ffn_fn", None)
    if fn is None or not hasattr(fn, "shape") or d_model <= 0:
        return 1
    width = int(fn.shape[-1])
    if width % d_model != 0:
        return 1
    return max(width // d_model, 1)


def _buffer_shape(
    name: str,
    layer: torch.nn.Module,
    max_n: int,
    d_model: int,
    *,
    qkv_widths: tuple[int, int, int] | None = None,
) -> tuple[int, ...]:
    hc = _hc_mult(layer, d_model)
    if name == "resid_streams":
        return (max_n, hc, d_model)
    if name in {"attn_stream_collapse", "mlp_stream_collapse"}:
        return (max_n, d_model)
    if name in {"attn_stream_write", "mlp_stream_write"}:
        return (max_n, hc)
    if name in {"attn_stream_mix", "mlp_stream_mix"}:
        return (max_n, hc, hc)
    if name in ATTN_STATIC_ROLES and qkv_widths is not None:
        q_w, k_w, v_w = qkv_widths
        width = {"q": q_w, "k": k_w, "v": v_w}[name]
        return (max_n, width)
    if name == "value" and qkv_widths is not None:
        # The value alone, not the fused `[q | k | v]` the projection hands back -- `_run_post`
        # narrows the live tensor to match. `d_model` is only coincidentally right here (MHA with
        # `n_heads * head_dim == d_model`, which is gpt2 and why this survived): Gemma-3-1B projects
        # one KV head of 256 against a 1152 `d_model`.
        return (max_n, qkv_widths[2])
    if name in QK_NORM_POINTS:
        return _qk_norm_buffer_shape(name, layer, max_n)
    return (max_n, d_model)


def _positive_int(value: Any) -> int:
    """``value`` when it is a positive int, else 0 -- so a caller can test the three at once.

    The dims below are read off a live vLLM module with ``getattr``, so any of them can be absent or
    a non-int placeholder. Narrowing here rather than in an ``all(isinstance(...))`` guard keeps the
    check and the arithmetic looking at the same values.
    """
    return int(value) if isinstance(value, int) and value > 0 else 0


def _layer_index(address: Address) -> int:
    """The decoder layer a static site sits at.

    Every site has one: :func:`resolve_static_points` refuses a layerless address before the engine
    is built. This restates the invariant on the worker side of the env round-trip, where the layer
    arrives as JSON and nothing else would catch a null.
    """
    if address.layer is None:
        raise ValueError(f"static sites need a layer index; got {address}")
    return int(address.layer)


def _attn_head_dims(layer: torch.nn.Module) -> tuple[int, int, int] | None:
    """``(n_heads, n_kv_heads, head_dim)`` off the live attention module, or None if it will not say.

    Falls back to the ``Attention`` op inside it, which vLLM constructs with exactly these three
    numbers and is the module the q/k/v tap wraps anyway. Some families keep them only there --
    gpt-oss is one, and guessing ``d_model`` instead is wrong by more than a name: its 64 heads of 64
    are 4096 wide against a 2880 ``d_model``, so the tap allocated a short buffer and the first
    forward raised ``live trailing (4096,) != buffer trailing (2880,)``, losing the engine.
    """
    from interp_engine.vllm_capture._tree import _attn_module

    outer = _attn_module(layer)
    for attn in outer.modules():  # includes `outer` itself, first
        head = _positive_int(getattr(attn, "head_size", None) or getattr(attn, "head_dim", None))
        n_heads = _positive_int(getattr(attn, "num_heads", None) or getattr(attn, "n_heads", None))
        n_kv = _positive_int(getattr(attn, "num_kv_heads", None) or getattr(attn, "n_kv_heads", None))
        if head and n_heads and n_kv:
            return n_heads, n_kv, head
    return None


def _attn_qkv_widths(layer: torch.nn.Module, d_model: int) -> tuple[int, int, int]:
    dims = _attn_head_dims(layer)
    if dims is None:
        return d_model, d_model, d_model
    n_heads, n_kv, head = dims
    return n_heads * head, n_kv * head, n_kv * head


def _qk_norm_buffer_shape(name: str, layer: torch.nn.Module, max_n: int) -> tuple[int, ...]:
    """Buffer shape for a QK-norm site, which is per head rather than one ``d_model`` row.

    This is why the four QK-norm points could not be given static taps. Qwen3 normalizes only the head dim, so the
    module hands back ``[tokens, heads, head_dim]`` and the ``(max_n, d_model)`` buffer every other
    point uses refuses the copy in :func:`_require_matching_width` -- on Qwen3.8-27B, ``live trailing
    (24, 256) != buffer trailing (5120,)``, which takes the engine down at the first forward rather
    than costing one point. OLMo-2 instead normalizes the whole ``heads * head_dim`` row, and the two
    conventions differ by a reshape rather than a scale, so guessing either one is a shape-plausible
    wrong answer. :func:`interp_engine.facts.qk_norm_shape` tells them apart by the norm's own weight
    width, which is the same signal the eager side reads.
    """
    from interp_engine.facts import QKNormShape, qk_norm_shape
    from interp_engine.vllm_capture._tree import _attn_module

    dims = _attn_head_dims(layer)
    if dims is None:
        raise RuntimeError(
            f"static site {name}: the attention module does not report num_heads/head_dim, so a "
            "per-head buffer cannot be sized. Omit the QK-norm points from static_points."
        )
    n_heads, n_kv, head_dim = dims
    heads = n_heads if name.startswith("q_") else n_kv
    kind = qk_norm_shape(_attn_module(layer), head_dim)
    if kind == QKNormShape.PER_HEAD:
        return (max_n, heads, head_dim)
    if kind == QKNormShape.FLAT:
        return (max_n, heads * head_dim)
    raise RuntimeError(
        f"static site {name}: the norm has no weight to read a width from, so whether it normalizes "
        "per head or the whole row is unknowable here. Omit the QK-norm points from static_points."
    )


def _resolve_attn_op(model: torch.nn.Module, layer: torch.nn.Module, index: int) -> torch.nn.Module:
    from interp_engine.vllm_capture.attn import _attn_op_module

    try:
        return _attn_op_module(layer)
    except RuntimeError:
        instances = getattr(model, "attention_instances", None)
        op = instances.get(index) if isinstance(instances, dict) else None
        if op is None:
            raise
        return op


def _alloc_site(
    address: Address,
    *,
    module: torch.nn.Module | None,
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    need_buf: bool,
    need_delta: bool,
) -> _Site:
    site = _Site(address=address, module=module, shape=tuple(shape))
    if need_buf:
        site.buf = torch.zeros(*shape, device=device, dtype=dtype)
    if need_delta:
        # One row, not `max_n`. A static write is the same constant vector on every token, so a
        # full-height delta stored `max_num_batched_tokens` copies of it and added them row by row;
        # one row broadcast over the live rows is the same arithmetic for a fraction of the VRAM.
        # An op that is not a constant never reaches this buffer at all -- it attaches a `modify`.
        site.delta = torch.zeros(1, *shape[1:], device=device, dtype=dtype)
    return site


def _absent_site_reason(model: torch.nn.Module, layer: torch.nn.Module, address: Address) -> str | None:
    """Why ``address`` cannot be wrapped on this loaded layer, or None when it can.

    Asks the same resolvers the install itself uses, so it cannot drift from them: a point is absent
    exactly when installing it would have raised.
    """
    name = address.name
    try:
        if name == ATTN_STATIC_POINT:
            _resolve_attn_op(model, layer, _layer_index(address))
        elif name in EXPERT_STATIC_POINTS:
            require(*find_moe_block(layer), name)
        elif name in MHC_KERNEL_POINTS or name in LAYER_RETURN_INDEX:
            return _absent_mhc_reason(layer, name)
        else:
            resolve_capture_module(model, layer, name)
            if name in QK_NORM_POINTS:
                _qk_norm_buffer_shape(name, layer, 1)
    except (ValueError, RuntimeError, AttributeError, KeyError, IndexError, NotImplementedError) as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _drop_absent_sites(
    model: torch.nn.Module,
    layers: torch.nn.ModuleList,
    reads: Sequence[Address],
    writes: Sequence[Address],
) -> tuple[list[Address], list[Address]]:
    """``(reads, writes)`` minus the sites this checkpoint does not carry. See
    :data:`STATIC_SKIP_ABSENT_ENV` for why a caller would want this rather than the refusal."""
    kept: dict[str, list[Address]] = {"read": [], "write": []}
    dropped: list[str] = []
    for kind, group in (("read", reads), ("write", writes)):
        for address in group:
            try:
                layer = layer_at(model, _layer_index(address), layers)
            except (IndexError, ValueError) as exc:
                dropped.append(f"{format_address(address)} ({type(exc).__name__}: {exc})")
                continue
            reason = _absent_site_reason(model, layer, address)
            if reason is None:
                kept[kind].append(address)
            else:
                dropped.append(f"{format_address(address)} ({reason})")
    if dropped:
        logger.warning(
            "static: %s of %s sites are not present on this checkpoint and were dropped rather than refused (%s=1): %s",
            len(dropped),
            len(reads) + len(writes),
            STATIC_SKIP_ABSENT_ENV,
            "; ".join(dropped[:8]) + (" ..." if len(dropped) > 8 else ""),
        )
    return kept["read"], kept["write"]


def worker_install_static(worker: object) -> None:
    """Wrap static sites on this worker. No-op when :data:`STATIC_ENV` is unset."""
    parsed = decode_static_env(os.environ.get(STATIC_ENV))
    if parsed is None:
        return
    reads, writes = parsed
    state = StaticState()
    worker._ie_static = state  # type: ignore[attr-defined]
    if not reads and not writes:
        return

    model = _worker_model(worker)
    layers = _get_layers(model)
    if os.environ.get(STATIC_SKIP_ABSENT_ENV) == "1":
        reads, writes = _drop_absent_sites(model, layers, reads, writes)
        if not reads and not writes:
            return
    param = next(model.parameters())
    device, dtype = param.device, param.dtype
    d_model = _model_hidden_size(model, layers)
    max_n = int(worker.vllm_config.scheduler_config.max_num_batched_tokens)  # type: ignore[attr-defined]
    read_keys = {format_address(a) for a in reads}

    by_module: dict[int, list[tuple[Address, str]]] = {}
    sites: dict[str, _Site] = {}
    attn_ops: dict[int, tuple[torch.nn.Module, _Site, _Site, _Site]] = {}
    mhc_sites: list[_Site] = []

    expert_reads = [a for a in reads if a.name in EXPERT_STATIC_POINTS]
    expert_writes = [a for a in writes if a.name in EXPERT_STATIC_POINTS]
    for address in expert_writes:
        if (why := static_write_refusal_reason(address.name)) is not None:
            raise ValueError(f"cannot static-write {format_address(address)}: {why}")
    reads = [a for a in reads if a.name not in EXPERT_STATIC_POINTS]
    writes = [a for a in writes if a.name not in EXPERT_STATIC_POINTS]
    if expert_reads or expert_writes:
        _install_expert_static(
            model, layers, expert_reads, state, max_n, dtype, device, writes=expert_writes, worker=worker
        )

    for address, kind in (*((a, "read") for a in reads), *((a, "write") for a in writes)):
        if address.layer is None and address.name == "final_norm" and kind == "read":
            tap = loop_final_tap(model)
            if tap is None:
                raise ValueError("static final_norm is served on a looped trunk only")
            key = format_address(address)
            site = _alloc_site(
                address, module=tap, shape=(max_n, d_model), device=device, dtype=dtype, need_buf=True, need_delta=False
            )
            sites[key] = site
            state.reads[key] = site
            by_module.setdefault(id(tap), []).append((address, kind))
            continue
        index = _layer_index(address)
        layer = layer_at(model, index, layers)
        if kind == "write" and (why := looped_resid_write_reason(layer, address.name)) is not None:
            raise ValueError(f"cannot static-write {format_address(address)}: {why}")
        if address.name == ATTN_STATIC_POINT:
            if kind == "write":
                raise ValueError(f"cannot static-write {address}: attn taps are capture-only")
            if index in attn_ops:
                continue
            op = _resolve_attn_op(model, layer, index)
            qkv = _attn_qkv_widths(layer, d_model)
            role_sites: list[_Site] = []
            for role in ATTN_STATIC_ROLES:
                role_addr = Address(role, index)
                site = _alloc_site(
                    role_addr,
                    module=op,
                    shape=_buffer_shape(role, layer, max_n, d_model, qkv_widths=qkv),
                    device=device,
                    dtype=dtype,
                    need_buf=True,
                    need_delta=False,
                )
                sites[format_address(role_addr)] = site
                state.reads[format_address(role_addr)] = site
                role_sites.append(site)
            attn_ops[index] = (op, role_sites[0], role_sites[1], role_sites[2])
            continue
        key = format_address(address)
        site = sites.get(key)
        if kind == "write" and (fused := fused_qk_norm_write_reason(layer, address.name)) is not None:
            raise ValueError(f"cannot static-write {key}: {fused}")
        if site is None:
            is_mhc = address.name in MHC_KERNEL_POINTS
            module = None if is_mhc else resolve_capture_module(model, layer, address.name)
            shape = _buffer_shape(
                address.name,
                layer,
                max_n,
                d_model,
                qkv_widths=_attn_qkv_widths(layer, d_model) if address.name == "value" else None,
            )
            # QK-norm keeps its per-head shape from `_buffer_shape`; the override below is a flat
            # width, which is the wrong rank for it. `value` keeps its width for the same reason:
            # `_activation_width` would answer `d_model` for the fused projection.
            tap_width = getattr(module, "_ie_width", None) if module is not None else None
            if isinstance(tap_width, int):
                # A looped visit's inner tap (`vllm_capture.loop_attn`), sized for its own layer.
                shape = (max_n, tap_width)
            elif (
                module is not None
                and address.name not in LAYER_RETURN_INDEX
                and address.name not in MHC_KERNEL_POINTS
                and address.name not in QK_NORM_POINTS
                and address.name != "value"
            ):
                width = _activation_width(module, address.name, d_model)
                shape = (max_n, width)
            site = _alloc_site(
                address,
                module=module,
                shape=shape,
                device=device,
                dtype=dtype,
                need_buf=kind == "read" or key in read_keys,
                need_delta=kind == "write",
            )
            site.derive = fused_qk_norm_derivation(layer, address.name)
            # On a looped trunk, the visit this site reads: its module also runs on the other passes.
            site.visit = visit_of(layer)
            sites[key] = site
        # Cross-seeding: a point asked for as both a read and a write is one site with both
        # buffers. Both come off `site.shape`, which is the shape `_alloc_site` was given --
        # re-deriving it here from the other buffer would read a write delta's single row as the
        # read height, and re-deriving it from `_buffer_shape` would miss the `_activation_width`
        # override above.
        if kind == "read":
            if site.buf is None:
                site.buf = torch.zeros(*site.shape, device=device, dtype=dtype)
            state.reads[key] = site
        else:
            if site.delta is None:
                site.delta = torch.zeros(1, *site.shape[1:], device=device, dtype=dtype)
            state.writes[key] = site
        if address.name in MHC_KERNEL_POINTS:
            mhc_sites.append(site)
            continue
        assert site.module is not None
        by_module.setdefault(id(site.module), []).append((address, kind))

    wrapped: set[int] = set()
    for mid, actions in by_module.items():
        site = sites[format_address(actions[0][0])]
        assert site.module is not None
        if mid in wrapped:
            continue
        _wrap_module(site.module, [(sites[format_address(a)], k) for a, k in actions], worker)
        wrapped.add(mid)

    for op, q_site, k_site, v_site in attn_ops.values():
        _wrap_attn(op, q_site, k_site, v_site, worker)

    if mhc_sites:
        _install_mhc_static(worker, mhc_sites)

    demux = _get_demux(worker)
    _ensure_patched(worker, demux)
    if state.writes and device.type == "cuda":
        state.program = StaticWriteProgram(sites=list(state.writes.values()), device=device, max_n=max_n)
        demux.on_meta.append(lambda: _fill_program_rows(worker))
    _patch_execute_model(worker)
    logger.info(
        "interp-engine static: %d read site(s), %d write site(s), max_n=%d",
        len(state.reads),
        len(state.writes),
        max_n,
    )


def _install_expert_static(
    model: torch.nn.Module,
    layers: torch.nn.ModuleList,
    addresses: Sequence[Address],
    state: StaticState,
    max_n: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    writes: Sequence[Address] = (),
    worker: object | None = None,
) -> None:
    """Static reads of the MoE expert points: an eager break at each MoE block that rebuilds them.

    ``writes`` are ``expert_act`` write sites (:class:`_ExpertWriteSite`), served by the same wrap: a
    break before the block that works out each steering request's correction, and one after it that
    adds the correction to the block's output.

    The fused kernel never materializes a routed expert's activation, so there is no tensor to
    ``copy_``. The break runs the same decomposition the hooked path runs
    (:meth:`~interp_engine.vllm_capture.moe_experts.ExpertAdapter.decompose`) on the block's live input
    and writes it into ``[max_n, top_k(, d_expert)]`` buffers the harvest reads like any other site's.
    It is ordinary PyTorch outside the recorded graph (``add_eager``), so routing-dependent shapes inside
    it are fine, and decode steps keep their graphs everywhere else.

    Refused at install, in the worker that would have to serve it, when the block cannot: no MoE block
    at the layer, or ``expert_act`` / ``expert_gate`` / ``expert_up`` on weights the rebuild cannot read.
    """
    blocks: dict[int, tuple[Any, str, list[tuple[int | None, dict[str, _Site]]], list[_ExpertWriteSite]]] = {}
    for address in writes:
        index = _layer_index(address)
        layer = layer_at(model, index, layers)
        block, kind = find_moe_block(layer)
        try:
            adapter = require(block, kind, "expert_act")
        except NotImplementedError as exc:
            raise ValueError(f"cannot static-write {format_address(address)}: {exc}") from exc
        assert adapter.weights is not None  # read the checkpoint now, as for a read
        wsite = _ExpertWriteSite(
            address=address,
            block=block,
            kind=kind,
            n_experts=int(adapter.n_experts),
            d_expert=int(adapter.d_expert),
            device=device,
            visit=visit_of(layer),
        )
        state.expert_writes[format_address(address)] = wsite
        blocks.setdefault(id(block), (block, kind, [], []))[3].append(wsite)
    for address in addresses:
        index = _layer_index(address)
        layer = layer_at(model, index, layers)
        block, kind = find_moe_block(layer)
        try:
            adapter = require(block, kind, address.name)
        except NotImplementedError as exc:
            raise ValueError(f"cannot static {format_address(address)}: {exc}") from exc
        k = int(adapter.top_k)
        if address.name in ("expert_act", "expert_gate", "expert_up"):
            # Read the checkpoint now, not inside the first forward (vLLM's profiling run, where the
            # decoded-weight cache also waits until the KV cache exists: `ExpertWeights._cached`).
            assert adapter.weights is not None
            shape: tuple[int, ...] = (max_n, k, adapter.d_expert)
            buf_dtype = dtype
        else:
            shape = (max_n, k)
            buf_dtype = torch.int64 if address.name == "expert_indices" else torch.float32
        site = _Site(address=address, module=block, shape=shape)
        site.buf = torch.zeros(*shape, device=device, dtype=buf_dtype)
        site.visit = visit_of(layer)
        state.reads[format_address(address)] = site
        _, _, per_visit, _ = blocks.setdefault(id(block), (block, kind, [], []))
        for visit, named in per_visit:
            if visit == site.visit:
                named[address.name] = site
                break
        else:
            per_visit.append((site.visit, {address.name: site}))
    for block, kind, per_visit, wsites in blocks.values():
        _wrap_expert_block(block, kind, per_visit, wsites, worker)


#: Forwards this worker process has run, counted in the patched ``execute_model`` before each runs.
_FORWARD = [0]

#: What a step that read an expert point without running its rebuild is refused with.
EXPERT_PREFILL_ONLY = (
    "static expert reads are prefill-only on this engine: its trunk is pinned to decode-only CUDA graphs "
    "(cudagraph_mode=FULL_DECODE_ONLY), and a FULL decode graph replays the MoE block without the "
    "rebuild. Read the prompt with capture(), or capture generated tokens on backend='vllm'"
)


def _in_full_graph_capture() -> bool:
    """Whether a FULL CUDA graph is being recorded, which no eager break can step out of."""
    if not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
        return False
    cap = _breakable_capture()
    if cap is None or not cap._capturing:
        return True
    try:
        from vllm.config import CUDAGraphMode  # pyright: ignore[reportMissingImports]
        from vllm.forward_context import (  # pyright: ignore[reportMissingImports]
            get_forward_context,
            is_forward_context_available,
        )
    except Exception:  # noqa: BLE001
        return False
    return bool(is_forward_context_available() and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL)


def stale_expert_site(site: _Site) -> bool:
    """Whether ``site`` is an expert read this forward did not fill (a replayed FULL decode graph)."""
    return site.address.name in EXPERT_STATIC_POINTS and site.written != _FORWARD[0]


#: ``INTERP_ENGINE_EXPERT_READ_GATE=0`` rebuilds every declared expert read on every step, as before
#: the gate (:func:`_gated_reads`). For a parity check of the gate itself; nothing else needs it.
EXPERT_READ_GATE_ENV = "INTERP_ENGINE_EXPERT_READ_GATE"


def _gated_reads(named: dict[str, _Site] | None, worker: object | None) -> dict[str, _Site] | None:
    """The expert reads in ``named`` that some registered capture asks for; the rest skip the rebuild.

    A declared expert read is an eager rebuild of the routed experts at its block on every step,
    whether or not anything reads it: on Inkling-2-Mini with ``expert_act`` and ``expert_indices``
    declared at all 48 visits that took decode from 14.7 to 72.6 ms/token with no capture running
    (RTX PRO 6000). The harvest copies a read only for the requests whose ``cap_points`` name it
    (:func:`_harvest`), so a read nobody names is never looked at. Gating on every registered
    capture rather than this step's batch keeps it simple and errs toward rebuilding: a capture is
    registered before its prompt is scheduled and stays until it is collected.

    A skipped site keeps last step's rows and its old ``written`` stamp, which the harvest would
    refuse as stale (:func:`stale_expert_site`) -- but only for a request that wanted it, and such a
    request turns the rebuild on. Without a worker (a hand-built wrap) there is nothing to ask, so
    every read is rebuilt.
    """
    if not named or worker is None or os.environ.get(EXPERT_READ_GATE_ENV) == "0":
        return named
    static = _state(worker)
    if static is None:
        return named
    if not static.cap_points:
        return None
    wanted: set[str] = set()
    for keys in static.cap_points.values():
        wanted.update(keys)
    live = {name: site for name, site in named.items() if format_address(site.address) in wanted}
    return live or None


def _wrap_expert_block(
    block: Any,
    kind: str,
    per_visit: list[tuple[int | None, dict[str, _Site]]],
    wsites: Sequence[_ExpertWriteSite] = (),
    worker: object | None = None,
) -> None:
    adapter = adapter_for(block, kind)
    orig = block.forward
    looped = any(v is not None for v, _ in per_visit) or any(w.visit is not None for w in wsites)

    def _record(named: dict[str, _Site], args: tuple, kwargs: dict) -> ExpertDecomposition | None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "static expert reads need cudagraph_mode=PIECEWISE: this graph records the MoE block "
                "with no eager break, and the rebuild cannot be recorded"
            )
        x, logits = block_inputs(block, kind, args, kwargs)
        if not isinstance(x, torch.Tensor):
            return None
        with torch.no_grad():
            decomp = adapter.decompose(
                x, logits, acts="expert_act" in named, pre=bool({"expert_gate", "expert_up"} & named.keys())
            )
        for name, site in named.items():
            assert site.buf is not None
            value = decomp.point(name)
            n = _rows(value, site)
            if n:
                site.buf[:n].copy_(value[:n])
            site.written = _FORWARD[0]
        return decomp

    def _before(named: dict[str, _Site] | None, wsite: _ExpertWriteSite | None, args: tuple, kwargs: dict) -> None:
        # Decided here, when the break runs (at replay, for a captured graph), not when it is recorded.
        # A step that writes at this block keeps its reads: the write is worked out on their rebuild and
        # updates them (_expert_write_before). Without them a steered Inkling decode drifted from the
        # hooked engine's by ~8% at the last layer.
        if wsite is None or not wsite.active:
            named = _gated_reads(named, worker)
        if not named and (wsite is None or not wsite.active):
            if wsite is not None:
                wsite.pending = None  # the break after the block adds nothing this step
            return
        decomp = _record(named, args, kwargs) if named else None
        if wsite is not None:
            _expert_write_before(wsite, adapter, block, kind, args, kwargs, decomp, named, worker)

    def wrapped(*args, **kwargs):  # noqa: ANN001
        visit = current_visit() if looped else None
        named = next((sites for v, sites in per_visit if v is None or v == visit), None)
        wsite = next((w for w in wsites if w.visit is None or w.visit == visit), None)
        if not named and wsite is None:
            return orig(*args, **kwargs)
        cap = _breakable_capture()
        if _in_full_graph_capture():
            # A decode-only trunk's FULL decode graph: neither the rebuild nor a write can be recorded.
            # Reads leave the buffers stale, which the harvest refuses (`stale_expert_site`); the client
            # refuses expert writes on such an engine before it starts (`_pin_piecewise_graphs_for_expert_points`).
            return orig(*args, **kwargs)
        if cap is not None and not cap._capturing:
            cap = None
        if cap is not None:
            weak_args, weak_kwargs = _weak_call(args, kwargs)
            cap.add_eager(lambda a=weak_args, kw=weak_kwargs, s=named, w=wsite: _before(s, w, a, kw))
        else:
            _before(named, wsite, args, kwargs)
        output = orig(*args, **kwargs)
        if wsite is not None:
            if cap is not None:
                weak_out = _weak_structure(output)
                cap.add_eager(lambda o=weak_out, w=wsite: _expert_write_after(w, o))
            else:
                _expert_write_after(wsite, output)
        return output

    block.forward = wrapped  # type: ignore[method-assign]


def _expert_segments(
    wsite: _ExpertWriteSite, worker: object | None, n_rows: int
) -> list[tuple[int, int, _ExpertEntry]]:
    """``(start, end, entry)`` for every write this step serves at ``wsite``: the global one over every
    row, then each registered request's over its own rows (``demux.current_meta`` order)."""
    out: list[tuple[int, int, _ExpertEntry]] = []
    if wsite.global_entry is not None:
        out.append((0, n_rows, wsite.global_entry))
    if not wsite.reqs:
        return out
    demux = _get_demux(worker) if worker is not None else None
    meta = demux.current_meta if demux is not None else None
    if meta is None or demux is None:
        if len(wsite.reqs) == 1:
            out.append((0, n_rows, next(iter(wsite.reqs.values()))))
        return out
    start = 0
    for full_id, length in zip(meta[0], meta[1], strict=False):
        end = start + int(length)
        if end > n_rows:
            break
        entry = wsite.reqs.get(_resolve_rid(demux, str(full_id)))
        if entry is not None:
            out.append((start, end, entry))
        start = end
    return out


def _scoped_expert_delta(entry: _ExpertEntry, slots: torch.Tensor, sub: torch.Tensor) -> torch.Tensor | None:
    """One write's change to its routed support activations, under its position scope: the hooked
    engine's rules (``requests._expert_delta``) -- a prompt-only write skips decode steps, and masked
    prompt positions are left alone on the prefill."""
    write, scope = entry
    n = slots.shape[0]
    scope = scope or {}
    if not bool(scope.get("steer_generated", True)) and n == 1:
        return None
    delta = write.delta(sub, slots)
    skip = scope.get("skip_positions") or ()
    if skip and n == int(scope.get("prompt_len") or 0):
        rows = torch.tensor(sorted(i for i in skip if 0 <= int(i) < n), dtype=torch.long, device=delta.device)
        delta[rows] = 0
    return delta


def _expert_write_before(
    wsite: _ExpertWriteSite,
    adapter: Any,
    block: Any,
    kind: str,
    args: tuple,
    kwargs: dict,
    decomp: ExpertDecomposition | None,
    named: dict[str, _Site] | None,
    worker: object | None,
) -> None:
    """Work out this step's correction at ``wsite`` from the block's input, into ``wsite.pending``.

    The routing and, where a static read already rebuilt them, the activations come from that read's
    decomposition; otherwise only the experts a write touches are rebuilt, on the rows routed to them.
    A static read of ``expert_act`` at the same visit is updated to the steered activation, as the
    hooked engine reports it. Several writes on one row (a global one and a request's) are each worked
    out on the unsteered activation and summed.
    """
    wsite.pending = None
    if not wsite.active:
        return
    x, logits = block_inputs(block, kind, args, kwargs)
    if not isinstance(x, torch.Tensor) or x.numel() == 0:
        return
    x = x.reshape(-1, x.shape[-1])
    with torch.no_grad():
        if decomp is not None:
            weights, ids = decomp.weights, decomp.indices
        else:
            weights, ids = adapter.route(x, logits)
        n_rows = int(ids.shape[0])
        segments = _expert_segments(wsite, worker, n_rows)
        if not segments:
            return
        read = named.get("expert_act") if named else None
        correction: torch.Tensor | None = None
        for start, end, entry in segments:
            write = entry[0]
            part_ids = ids[start:end]
            slots = write.slots(part_ids)
            if decomp is not None and decomp.has_acts:
                part = ExpertDecomposition(part_ids, weights[start:end], decomp.acts[start:end])
                sub = write.acts_from_decomposition(part, slots)
            else:
                sub = write.support_acts(adapter, x[start:end], slots)
            delta = _scoped_expert_delta(entry, slots, sub)
            if delta is None:
                continue
            if read is not None and read.buf is not None and end <= read.buf.shape[0]:
                write.add_to(read.buf[start:end], slots, delta)
            if not adapter.adds_correction():
                continue
            if correction is None:
                correction = torch.zeros(n_rows, adapter.d_model, dtype=torch.float32, device=x.device)
            correction[start:end] += write.correction(adapter, delta, slots, weights[start:end])
    wsite.pending = correction


def _expert_write_after(wsite: _ExpertWriteSite, output: object) -> None:
    """Add ``wsite.pending`` into the MoE block's output, in place, so the rest of the graph reads it."""
    correction, wsite.pending = wsite.pending, None
    if correction is None:
        return
    out = output[0] if isinstance(output, tuple) else output
    if not isinstance(out, torch.Tensor):
        return
    flat = out.view(-1, out.shape[-1])
    n = min(int(flat.shape[0]), int(correction.shape[0]))
    flat[:n].add_(correction[:n].to(dtype=flat.dtype))


def _fill_program_rows(worker: object) -> None:
    """Point the next forward's rows at their writers. On any failure, no row is written."""
    static = _state(worker)
    program = static.program if static is not None else None
    if program is None:
        return
    demux = _get_demux(worker)
    meta = demux.current_meta
    try:
        if meta is None:
            program.fill_rows([], [], None, lambda rid: rid)
        else:
            program.fill_rows(meta[0], meta[1], demux.current_starts, lambda rid: _resolve_rid(demux, rid))
    except Exception:
        logger.exception("static writes: could not map this step's rows to their writers; writing none")
        program.fill_rows([], [], None, lambda rid: rid)
        raise


def _install_mhc_static(worker: object, mhc_sites: Sequence[_Site]) -> None:
    """Wrap the mHC kernels for every stacked static site, refusing one this model cannot serve.

    A site that carries a ``delta`` is asked the STEER question rather than the capture one, because
    they differ by exactly the thing a write depends on: ``resid_streams`` is written by running the
    fused kernel's second half again on the edited stack, so that half has to be forwardable
    (:func:`~interp_engine.vllm_capture.mhc.pre_rerun_gap`). Asked here because static installs in
    ``Worker.load_model`` -- a gap found later surfaces mid-forward, on an engine that has already
    started and reported itself healthy.
    """
    from interp_engine.vllm_capture.mhc import mhc_taps, require_available, require_steerable

    model = _worker_model(worker)
    taps = mhc_taps(worker)
    seen: set[int] = set()
    for site in mhc_sites:
        if id(site) in seen:
            continue
        seen.add(id(site))
        if site.delta is not None:
            require_steerable(model, site.address.name, site.address.layer)
        else:
            require_available(model, site.address.name, site.address.layer)
        taps.add(site.address, _static_mhc_recorder(worker, site))


def _static_mhc_recorder(worker: object, site: _Site):
    def record(tensor: torch.Tensor) -> torch.Tensor:
        n = _rows(tensor, site)
        if n == 0:
            return tensor
        static = _state(worker)
        program = static.program if static is not None else None
        live = tensor
        if program is not None and program.has_site(site):
            # A recorded graph must hold the edit whether or not anything is registered now.
            if torch.cuda.is_current_stream_capturing() or not program.idle(site):
                live = tensor.clone()
                program.launch(site, live, None, n)
        elif (static is not None and _write_reqs_for(static, site)) or site.modify is not None or site.delta_set:
            live = tensor.clone()
            _apply_write(live, None, site, n, fused=False, worker=worker)
        if site.buf is not None:
            _copy_rows(site.buf, live, n)
        return live

    return record


def _site_width(site: _Site, name: str, d_model: int) -> int:
    """Width of an already-allocated static buffer. Must not boolean-evaluate the tensor."""
    existing = site.buf if site.buf is not None else site.delta
    if existing is not None:
        return int(existing.shape[-1])
    assert site.module is not None
    return _activation_width(site.module, name, d_model)


def _linear_in_width(module: torch.nn.Module) -> int | None:
    """Worker-local input width of a Linear. vLLM uses ``input_size``, not ``in_features``."""
    for attr in ("input_size_per_partition", "in_features", "input_size"):
        value = getattr(module, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return None


def _linear_out_width(module: torch.nn.Module) -> int | None:
    """Worker-local output width of a Linear. vLLM uses ``output_size``, not ``out_features``."""
    for attr in ("output_size_per_partition", "out_features", "output_size"):
        value = getattr(module, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return None


def _router_out_width(module: torch.nn.Module) -> int | None:
    """Expert count a router projects to, whether it *is* the projection or merely holds one.

    On most families the router is a bare ``ReplicatedLinear`` and states its own output size. Gemma-4
    wraps it: ``Gemma4Router`` normalizes and rescales its input, then delegates to a ``GateLinear``
    child, so the width is one level down and the wrapper reports nothing. Falling through to
    ``d_model`` there is not a near miss -- the buffer came out 2816 wide against 128 live -- and it
    fails at the first forward rather than at install, taking the engine core with it.

    A descendant qualifies on two counts, not one: it reports a linear output width *and* carries a
    2-D weight. The width alone would accept the wrapper's own ``RMSNorm``, which is a sibling of the
    projection and answers about the hidden size it normalizes over.
    """
    found = _linear_out_width(module)
    if found is not None:
        return found
    for child in module.modules():
        if child is module:
            continue
        weight = getattr(child, "weight", None)
        if getattr(weight, "ndim", 0) == 2 and (found := _linear_out_width(child)) is not None:
            return found
    return None


def _activation_width(module: torch.nn.Module, name: str, d_model: int) -> int:
    if name in {"z", "mlp_act"}:
        found = _linear_in_width(module)
        if found is not None:
            return found
    if name == "router_logits":
        found = _router_out_width(module)
        if found is not None:
            return found
    return int(d_model)


def _cuda_weak_ref(value: object) -> object:
    """Weak-ref a CUDA tensor the way vLLM's ``eager_break_during_capture`` does.

    A strong Python ref in an ``add_eager`` lambda pins the capture-time
    cudagraph-pool slot. Replay then recopies the dummy profile-run into the
    static buffer instead of the live request. Non-tensors and host tensors
    stay as they are.
    """
    if not isinstance(value, torch.Tensor) or not value.is_cuda:
        return value
    try:
        from vllm.utils.torch_utils import weak_ref_tensor  # pyright: ignore[reportMissingImports]
    except Exception:  # noqa: BLE001 - older vLLM, or no breakable path
        return value
    return weak_ref_tensor(value)


def _weak_structure(value: object) -> object:
    """Replace CUDA tensors in a call/return tree with weak refs. Tuples stay tuples."""
    if isinstance(value, tuple):
        return tuple(_weak_structure(item) for item in value)
    return _cuda_weak_ref(value)


def _weak_call(args: tuple[object, ...], kwargs: dict[str, object]) -> tuple[tuple[object, ...], dict[str, object]]:
    return tuple(_weak_structure(a) for a in args), {k: _weak_structure(v) for k, v in kwargs.items()}


def _breakable_capture() -> Any:
    """vLLM's currently recording ``BreakableCUDAGraphCapture``, or ``None`` when there is none.

    ``Any`` rather than a named type: vLLM is an optional extra that ships no stubs, and the two
    members driven below -- ``_capturing`` and ``add_eager`` -- are internals of a class this module
    must not import at type-check time.
    """
    try:
        from vllm.compilation.breakable_cudagraph import (  # pyright: ignore[reportMissingImports]
            BreakableCUDAGraphCapture,
        )
    except Exception:  # noqa: BLE001
        return None
    return BreakableCUDAGraphCapture.current()


def _wrap_module(
    module: torch.nn.Module,
    actions: Sequence[tuple[_Site, str]],
    worker: object | None = None,
) -> None:
    """Replace ``module.forward`` with a wrap that ``copy_`` / ``add_`` on static buffers."""
    orig = module.forward
    pre = [
        (s, k)
        for s, k in actions
        if s.derive is None and (s.address.name in _INPUT_POINTS or s.address.name in _KWARG_INPUT_POINTS)
    ]
    pre_ids = {id(s) for s, _ in pre}
    post = [(s, k) for s, k in actions if id(s) not in pre_ids]

    looped = any(s.visit is not None for s, _ in actions)
    all_pre, all_post = pre, post
    if any(k == "write" for _, k in actions):
        # Read by the looped trunk's residual taps (`vllm_capture.loop._may_write`), which write in place.
        module._ie_static_writes = True  # pyright: ignore[reportArgumentType]

    def wrapped(*args, **kwargs):  # noqa: ANN001
        pre, post = all_pre, all_post
        if looped:
            # One module, several visits of a looped trunk: act only for the visit running now. Decided
            # while the forward runs (or is being recorded), so a graph replays the right visit's copy.
            visit = current_visit()
            pre = [(s, k) for s, k in all_pre if s.visit is None or s.visit == visit]
            post = [(s, k) for s, k in all_post if s.visit is None or s.visit == visit]
        cap = _breakable_capture()
        if cap is not None and not cap._capturing:
            # A capture object exists but is not recording, so the tap runs inline exactly as it
            # does with no capture at all. Dropped to None rather than kept beside a flag, so that
            # `cap is not None` is the one question asked at both sites below.
            cap = None

        if pre:
            if cap is not None:
                weak_args, weak_kwargs = _weak_call(args, kwargs)
                cap.add_eager(lambda a=weak_args, kw=weak_kwargs: _run_pre(module, a, kw, pre, worker))
            else:
                _run_pre(module, args, kwargs, pre, worker)
        output = orig(*args, **kwargs)
        if not post:
            return output

        if cap is not None:
            weak_out = _weak_structure(output)
            cap.add_eager(lambda o=weak_out: _run_post(module, o, post, worker))
        else:
            _run_post(module, output, post, worker)
        return output

    module.forward = wrapped  # type: ignore[method-assign]


def _wrap_attn(
    module: torch.nn.Module,
    q_site: _Site,
    k_site: _Site,
    v_site: _Site,
    worker: object | None = None,  # noqa: ARG001
) -> None:
    """``copy_`` post-RoPE q/k/v at the attention op. Capture-only."""
    orig = module.forward

    def wrapped(*args, **kwargs):  # noqa: ANN001
        def _copy(a: tuple[object, ...] = args) -> None:
            if len(a) < 3:
                return
            for site, tensor in ((q_site, a[0]), (k_site, a[1]), (v_site, a[2])):
                if site.buf is None or not isinstance(tensor, torch.Tensor):
                    continue
                n = _rows(tensor, site)
                if n == 0:
                    continue
                _require_matching_width(tensor, site.buf, site)
                _copy_rows(site.buf, tensor, n)

        cap = _breakable_capture()
        if cap is not None and cap._capturing:
            weak_args, _ = _weak_call(args, kwargs)
            cap.add_eager(lambda a=weak_args: _copy(a))
        else:
            _copy()
        return orig(*args, **kwargs)

    module.forward = wrapped  # type: ignore[method-assign]


def _run_pre(
    module: torch.nn.Module,
    args: tuple,
    kwargs: dict,
    actions: Sequence[tuple[_Site, str]],
    worker: object | None = None,
) -> None:
    if not actions:
        return
    hidden = hidden_from_call(args, kwargs)
    if hidden is None:
        index = hidden_arg_index(args)
        hidden = args[index] if index is not None else None
    if hidden is None:
        return
    residual = None
    index = hidden_arg_index(args)
    if index is not None and len(args) > index + 1 and isinstance(args[index + 1], torch.Tensor):
        residual = args[index + 1]
    for site, kind in _writes_then_reads(actions):
        live = _row_view(hidden, site)
        resid = _row_view(residual, site)
        if live is None:
            continue
        n = _rows(live, site)
        if n == 0:
            continue
        if kind == "write":
            _apply_write(
                live,
                resid,
                site,
                n,
                fused=_is_fused_resid(module, site.address.name, resid),
                worker=worker,
            )
        if kind == "read" and site.buf is not None:
            source = live
            if site.address.name in {"resid_pre", "resid_mid"} and resid is not None:
                if site.address.name == "resid_pre" and returns_full_residual(module):
                    source = live
                else:
                    _require_matching_width(live, site.buf, site)
                    _copy_sum(site.buf, live, resid, n)
                    continue
            _require_matching_width(source, site.buf, site)
            _copy_rows(site.buf, source, n)


def _run_post(
    module: torch.nn.Module,
    output: object,
    actions: Sequence[tuple[_Site, str]],
    worker: object | None = None,
) -> None:
    if not actions:
        return
    hidden = output[0] if isinstance(output, tuple) else output
    residual = None
    if isinstance(output, tuple) and len(output) > 1 and isinstance(output[1], torch.Tensor):
        residual = output[1]
    for site, kind in _writes_then_reads(actions):
        if site.address.name in LAYER_RETURN_INDEX:
            tensor = layer_return_tensor(output, site.address.name)
            n = _rows(tensor, site)
            if n == 0:
                continue
            if kind == "read" and site.buf is not None:
                _require_matching_width(tensor, site.buf, site)
                _copy_rows(site.buf, tensor, n)
            continue
        if not isinstance(hidden, torch.Tensor):
            continue
        if site.derive is not None:
            # Read-only by construction (the install refuses a write), so there is no delta to apply.
            tensor = site.derive(hidden)
            n = _rows(tensor, site)
            if n and kind == "read" and site.buf is not None:
                _require_matching_width(tensor, site.buf, site)
                _copy_rows(site.buf, tensor, n)
            continue
        live = _row_view(_value_view(hidden, site), site)
        resid = _row_view(residual, site)
        if live is None:
            continue
        if site.address.name == "value":
            live = flat_value(live)
        n = _rows(live, site)
        if n == 0:
            continue
        if kind == "write":
            _apply_write(
                live,
                resid,
                site,
                n,
                fused=_is_fused_resid(module, site.address.name, resid),
                worker=worker,
            )
        if kind == "read" and site.buf is not None:
            if site.address.name == "resid_post" and resid is not None and not returns_full_residual(module):
                _require_matching_width(live, site.buf, site)
                _copy_sum(site.buf, live, resid, n)
            else:
                _require_matching_width(live, site.buf, site)
                _copy_rows(site.buf, live, n)


def _writes_then_reads(actions: Sequence[tuple[_Site, str]]) -> list[tuple[_Site, str]]:
    """Steer before capture, matching hooked vLLM (post-intervention rows)."""
    writes = [(s, k) for s, k in actions if k == "write"]
    reads = [(s, k) for s, k in actions if k != "write"]
    return writes + reads


def _row_view(live: torch.Tensor | None, site: _Site) -> torch.Tensor | None:
    """``live`` with a leading batch axis of 1 dropped, when that is the shape this site's buffer wants.

    Most vLLM families hand a decoder layer its hidden state already flattened to ``(tokens, d_model)``,
    which is how every static buffer is allocated. Some keep the batch axis: GPT-BigCode, OLMo-2,
    Starcoder2 and SmolLM3 all call attention with ``(1, tokens, d_model)``, and the copy then failed on
    the trailing dims and took the engine core down at the first forward. A view, so a steer written
    through it still lands in the tensor the model goes on to use.

    Conditioned on the buffer's trailing shape rather than on ``shape[0] == 1`` alone, so a site whose
    rows are genuinely per head (QK-norm, ``(tokens, heads, head_dim)``) is never squeezed -- not even
    for a one-token prompt, where the batched and per-head shapes are otherwise indistinguishable.
    """
    if live is None:
        return None
    if not site.shape:
        return live
    ndim, trailing = len(site.shape), tuple(site.shape[1:])
    while live.ndim > ndim and live.shape[0] == 1 and tuple(live.shape[2:]) == trailing:
        live = live[0]
    return live


def _value_view(hidden: torch.Tensor, site: _Site) -> torch.Tensor:
    """``hidden`` narrowed to the value columns, for the one point whose module packs three tensors.

    vLLM fuses q, k and v into a single ``QKVParallelLinear`` on every family that has a fused
    implementation, so the value point's module hands back ``[q | k | v]`` and a copy of the whole
    thing is queries and keys under the value's name. The hooked path has cut this out since
    :func:`~interp_engine.vllm_capture._tree.value_span` was written; static resolved the same module
    and never called it, which took the engine core down at the first forward rather than returning a
    wrong tensor -- the buffer is the value's width, so the copy is refused instead of fitting.

    Before :func:`_row_view` rather than after, because that squeezes a leading batch axis only when
    the trailing dims already match the buffer, which they do not until the narrowing has happened.
    A view, so a static write through it still lands in the fused tensor the model goes on to use.
    """
    return value_columns(hidden, site.module) if site.address.name == "value" else hidden


def _rows(tensor: torch.Tensor, site: _Site) -> int:
    return min(int(tensor.shape[0]), site.rows)


def _require_matching_width(live: torch.Tensor, cap: torch.Tensor, site: _Site) -> None:
    if tuple(live.shape[1:]) != tuple(cap.shape[1:]):
        raise RuntimeError(
            f"static site {format_address(site.address)}: live trailing {tuple(live.shape[1:])} "
            f"!= buffer trailing {tuple(cap.shape[1:])} "
            f"(live shape {tuple(live.shape)}, buffer shape {tuple(cap.shape)}, "
            f"module {type(site.module).__name__})"
        )


def _add_rows(live: torch.Tensor, delta: torch.Tensor, n: int) -> None:
    if tuple(live.shape[1:]) != tuple(delta.shape[1:]):
        raise RuntimeError(
            f"static add_ trailing {tuple(delta.shape[1:])} does not match activation trailing {tuple(live.shape[1:])}"
        )
    # A constant write's `delta` is one row: the slice keeps that row and it broadcasts over all
    # `n`. A full-height delta slices to `n` rows and adds elementwise, as it always did.
    live[:n].add_(delta[:n])


def _copy_rows(buf: torch.Tensor, live: torch.Tensor, n: int) -> None:
    if tuple(live.shape[1:]) != tuple(buf.shape[1:]):
        raise RuntimeError(
            f"static copy_ trailing {tuple(buf.shape[1:])} does not match activation trailing {tuple(live.shape[1:])}"
        )
    buf[:n].copy_(live[:n])


def _copy_sum(buf: torch.Tensor, hidden: torch.Tensor, residual: torch.Tensor, n: int) -> None:
    """``resid_post`` / fused-norm residual: ``buf = hidden + residual`` without a fresh alloc."""
    h = hidden.reshape(-1, hidden.shape[-1])
    r = residual.reshape(-1, residual.shape[-1])
    buf[:n].copy_(h[:n])
    buf[:n].add_(r[:n])


def _is_fused_resid(module: torch.nn.Module, name: str, residual: torch.Tensor | None) -> bool:
    """True when the live hidden is not the residual: hooked writes project against the sum."""
    if residual is None:
        return False
    if name == "resid_post":
        return not returns_full_residual(module)
    if name in {"resid_pre", "resid_mid"}:
        return not (name == "resid_pre" and returns_full_residual(module))
    return False


def _apply_lens_scope(delta: torch.Tensor, n: int, scope: dict[str, Any] | None) -> torch.Tensor | None:
    """A write's position scope: masked prefill rows, and prompt-only. None means leave the live tensor alone.

    The mask comes from :func:`~interp_engine.vllm_capture._hooks.position_mask`, the one the hooked
    path uses, rather than being built here: a ``[tokens, 1]`` mask is right for every point with one
    width axis and wrong for a hyper-connection trunk, where the delta is ``[tokens, streams,
    width]`` and broadcasting -- which pads on the LEFT -- lines the token axis up against the stream
    axis. There is nothing about the answer that differs between the two paths, so there is no
    longer a second construction of it here.
    """
    if not scope:
        return delta
    is_prefill = n > 1
    if not bool(scope.get("steer_generated", True)) and not is_prefill:
        return None
    skip = scope.get("skip_positions") or []
    prompt_len = int(scope.get("prompt_len") or 0)
    if is_prefill and skip and n == prompt_len:
        mask = position_mask((int(i) for i in skip), n, delta)
        delta = torch.where(mask, torch.zeros_like(delta), delta)
    return delta


def _apply_write(
    hidden: torch.Tensor,
    residual: torch.Tensor | None,
    site: _Site,
    n: int,
    *,
    fused: bool,
    worker: object | None = None,
) -> None:
    """Add into ``hidden`` only. Live ops project against ``hidden + residual`` when fused."""
    if n <= 0:
        return
    static = _state(worker) if worker is not None else None
    program = static.program if static is not None else None
    if program is not None and program.has_site(site):
        # A recorded graph launches the kernel on every replay; an eager forward may skip an idle site.
        if torch.cuda.is_current_stream_capturing() or not program.idle(site):
            program.launch(site, hidden, residual if fused else None, n)
        return
    reqs = _write_reqs_for(static, site) if static is not None else []
    if reqs:
        _apply_demuxed_writes(hidden, residual, n, fused, worker, reqs)
        return
    if site.modify is not None:
        rows = hidden[:n]
        full: torch.Tensor = rows
        if fused and residual is not None:
            r = residual[:n]
            if tuple(r.shape[1:]) != tuple(rows.shape[1:]):
                raise RuntimeError(
                    f"static site {format_address(site.address)}: residual trailing "
                    f"{tuple(r.shape[1:])} != hidden trailing {tuple(rows.shape[1:])}"
                )
            full = rows + r
        delta = site.modify(full)
        if delta.shape != rows.shape:
            delta = torch.zeros_like(rows) + delta
        delta = _apply_lens_scope(delta, n, site.lens_scope)
        if delta is None:
            return
        rows.add_(delta.to(dtype=rows.dtype, device=rows.device))
        return
    if site.delta is not None:
        _require_matching_width(hidden, site.delta, site)
        _add_rows(hidden, site.delta, n)


def _write_reqs_for(static: StaticState, site: _Site) -> list[tuple[str, _WriteReq]]:
    aliases = {format_address(a) for a in resid_stream_aliases(site.address)}
    found: list[tuple[str, _WriteReq]] = []
    for rid, by_site in static.write_reqs.items():
        for key, wr in by_site.items():
            if key in aliases:
                found.append((rid, wr))
                break
    return found


def _apply_one_write(
    rows: torch.Tensor,
    residual_rows: torch.Tensor | None,
    wr: _WriteReq,
    n: int,
    *,
    fused: bool,
) -> None:
    full: torch.Tensor = rows
    if fused and residual_rows is not None:
        full = rows + residual_rows
    if wr.modify is not None:
        delta = wr.modify(full)
        if delta.shape != rows.shape:
            delta = torch.zeros_like(rows) + delta
    elif wr.vector is not None:
        delta = torch.zeros_like(rows) + wr.vector.to(dtype=rows.dtype, device=rows.device)
    else:
        return
    delta = _apply_lens_scope(
        delta,
        n,
        {
            "steer_generated": wr.steer_generated,
            "skip_positions": list(wr.skip_positions),
            "prompt_len": wr.prompt_len,
        },
    )
    if delta is None:
        return
    rows.add_(delta.to(dtype=rows.dtype, device=rows.device))


def _apply_demuxed_writes(
    hidden: torch.Tensor,
    residual: torch.Tensor | None,
    n: int,
    fused: bool,
    worker: object | None,
    reqs: list[tuple[str, _WriteReq]],
) -> None:
    rows_all = hidden[:n]
    r_all = None
    if fused and residual is not None:
        r_all = residual[:n]
    meta = _get_demux(worker).current_meta if worker is not None else None
    if meta is None:
        if len(reqs) == 1:
            _apply_one_write(rows_all, r_all, reqs[0][1], n, fused=fused)
        return
    req_ids, seq_lens = meta
    by_rid = dict(reqs)
    demux = _get_demux(worker)
    start = 0
    for full_id, length in zip(req_ids, seq_lens, strict=False):
        end = start + int(length)
        if end > n:
            break
        wr = by_rid.get(_resolve_rid(demux, str(full_id)))
        if wr is not None:
            _apply_one_write(
                rows_all[start:end],
                None if r_all is None else r_all[start:end],
                wr,
                end - start,
                fused=fused,
            )
        start = end


def _patch_execute_model(worker: object) -> None:
    state = _state(worker)
    if state is None or state.patched_execute:
        return
    try:
        from vllm.v1.worker.gpu_worker import Worker  # pyright: ignore[reportMissingImports]
    except Exception:  # noqa: BLE001
        return
    orig = Worker.execute_model
    if getattr(orig, "_ie_static_exec", False):
        state.patched_execute = True
        return

    def execute_model(self, scheduler_output, *args, **kwargs):  # noqa: ANN001
        _FORWARD[0] += 1
        out = orig(self, scheduler_output, *args, **kwargs)
        static = _state(self)
        if static is not None and static.registered:
            n = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
            _harvest(self, static, n)
        return out

    execute_model._ie_static_exec = True  # type: ignore[attr-defined]
    Worker.execute_model = execute_model  # type: ignore[method-assign]
    state.patched_execute = True


def _harvest(worker: object, static: StaticState, n: int) -> None:
    """Copy this step's rows out of the read buffers, for each request capturing them.

    Runs inside ``execute_model``, where an exception kills the engine for every request. So an
    out-of-memory copy fails only the request it was for (:func:`_fail_capture`), and the step
    goes on.
    """
    if n <= 0 or not static.reads or not static.cap_points:
        return
    wanted_keys = {key for wanted in static.cap_points.values() for key in wanted}
    if not wanted_keys:
        return
    demux = _get_demux(worker)
    meta = demux.current_meta
    # One copy per request, of its own rows. A slice of one batch-wide copy would keep the whole
    # batch alive -- co-batched requests that capture nothing included -- until every request
    # holding a slice had drained.
    spans: list[tuple[list[str], int, int]] = []
    if meta is None:
        spans.append((list(static.cap_points), 0, n))
    else:
        req_ids, seq_lens = meta
        start = 0
        for full_id, length in zip(req_ids, seq_lens, strict=False):
            end = start + int(length)
            rid = _resolve_rid(demux, str(full_id))
            if rid in static.cap_points:
                spans.append(([rid], start, end))
            start = end
    for key, site in static.reads.items():
        if key not in wanted_keys or site.buf is None:
            continue
        for rids, start, end in spans:
            takers = [rid for rid in rids if key in static.cap_points.get(rid, ())]
            if not takers or end <= start:
                continue
            if stale_expert_site(site):
                for rid in takers:
                    _fail_capture(static, rid, f"{key}: {EXPERT_PREFILL_ONLY}")
                continue
            try:
                rows = site.buf[start:end].detach().clone()
            except torch.cuda.OutOfMemoryError as exc:
                for rid in takers:
                    _fail_capture(static, rid, f"out of memory copying {end - start} rows of {key}: {exc}")
                continue
            for rid in takers:
                static.harvest.setdefault(rid, {}).setdefault(key, []).append(rows)


def _fail_capture(static: StaticState, req_id: str, reason: str) -> None:
    """Drop ``req_id``'s capture and record why. The rows already taken go with it.

    ``cap_points`` stays registered but empty, so the harvest stops copying for it while a
    read-out still sees a static request, and raises ``reason`` to its caller.
    """
    if req_id not in static.failed:
        logger.warning("static capture for %s dropped: %s", req_id, reason)
    static.failed[req_id] = reason
    static.harvest.pop(req_id, None)
    static.cap_points[req_id] = set()


def take_static_rows(
    static: StaticState, req_id: str, *, final: bool
) -> tuple[dict[str, list[torch.Tensor]], str | None]:
    """Take ``req_id``'s harvested rows out of ``static``, before anything is allocated from them.

    The caller owns what comes back, so an allocation that fails while it is concatenated or
    encoded cannot strand the rows on the worker. ``final`` also deregisters the capture. Returns
    the rows and the reason the capture failed, or None.
    """
    rows = static.harvest.pop(req_id, None) or {}
    if not final:
        return rows, static.failed.get(req_id)
    failure = static.failed.pop(req_id, None)
    static.cap_points.pop(req_id, None)
    static.cap_rows.pop(req_id, None)
    static.lens_cursor.pop(req_id, None)
    return rows, failure


def _write_site(static: StaticState, address: Address) -> _Site:
    for alias in resid_stream_aliases(address):
        candidate = static.writes.get(format_address(alias))
        if candidate is not None and candidate.delta is not None:
            return candidate
    raise ValueError(
        f"static taps has no write site {format_address(address)} "
        f"(tried {[format_address(a) for a in resid_stream_aliases(address)]})"
    )


def worker_set_static_delta(
    worker: object,
    specs: list[dict],
    lens_scope: dict[str, Any] | None = None,
) -> None:
    """Install static writes from worker specs. Zeros every write site first.

    On a CUDA worker the ops go to :class:`~interp_engine.vllm_capture.static_program.StaticWriteProgram`
    as its global write. Without one, additive ``op="additive"`` without a scope fills the static
    ``delta`` buffer, and every other op attaches a live ``modify`` that reads the residual each
    forward. ``lens_scope`` is the write's position scope: ``skip_positions``, ``prompt_len`` and
    ``steer_generated``.

    A ``stream`` disqualifies the static buffer too. The buffer is added whole to a ``[tokens,
    streams, width]`` activation, so it has no way to say "this stream and not the others"; taking
    the fast path anyway would steer all four streams of a hyper-connection trunk on a request that
    asked for one, and report success. :func:`~interp_engine.vllm_capture.steering._one_stream`
    knows how, so a stream is served by the modifier path like every other op that is not a plain
    constant.
    """
    static = _state(worker)
    if static is None:
        raise RuntimeError("set_static_delta: this worker has no static wraps")
    worker_clear_static_delta(worker)
    from interp_engine.vllm_capture.steering import _make_steer_modifiers

    specs, expert = _split_expert_specs(static, specs)
    for wsite, group in expert.items():
        wsite.global_entry = (
            ExpertWrite(group, wsite.n_experts, wsite.d_expert, wsite.device),
            dict(lens_scope) if lens_scope else None,
        )
    groups = _group_by_site(static, specs)
    if static.program is not None:
        static.program.set_global(groups, lens_scope)
    for site, group in groups.items():
        assert site.delta is not None
        constant = _constant_delta(group, site.delta.device, site.delta.dtype) if lens_scope is None else None
        if constant is not None:
            site.delta.copy_(constant.expand_as(site.delta))
            site.delta_set = True
            continue
        site.modify = _make_steer_modifiers(group, site.delta.device, site.delta.dtype)
        site.lens_scope = dict(lens_scope) if lens_scope else None


def _split_expert_specs(
    static: StaticState, specs: list[dict]
) -> tuple[list[dict], dict[_ExpertWriteSite, list[dict]]]:
    """``specs`` split into the ones the write program serves and the ``expert_act`` ones, by site."""
    rest: list[dict] = []
    expert: dict[_ExpertWriteSite, list[dict]] = {}
    for spec in specs:
        point = str(spec.get("point") or "resid_post")
        if point not in EXPERT_STATIC_POINTS:
            rest.append(spec)
            continue
        if (why := static_write_refusal_reason(point)) is not None:
            raise ValueError(f"cannot static-write {point}.{spec.get('layer')}: {why}")
        op = str(spec.get("op", SteerMethod.ADDITIVE))
        if op not in STATIC_WRITE_OPS:
            raise ValueError(f"static taps cannot serve op={op!r}; supported ops are {sorted(STATIC_WRITE_OPS)}")
        key = format_address(Address(point, int(spec["layer"])))
        wsite = static.expert_writes.get(key)
        if wsite is None:
            raise ValueError(
                f"static taps has no write site {key}; declare it in static_writes "
                f"(declared expert writes: {sorted(static.expert_writes)})"
            )
        expert.setdefault(wsite, []).append(spec)
    return rest, expert


def _group_by_site(static: StaticState, specs: list[dict]) -> dict[_Site, list[dict]]:
    """``specs`` per write site, in order, each op checked against what a static tap can serve."""
    out: dict[_Site, list[dict]] = {}
    for spec in specs:
        op = str(spec.get("op", SteerMethod.ADDITIVE))
        if op not in STATIC_WRITE_OPS:
            raise ValueError(f"static taps cannot serve op={op!r}; supported ops are {sorted(STATIC_WRITE_OPS)}")
        site = _write_site(static, Address(str(spec.get("point") or "resid_post"), int(spec["layer"])))
        out.setdefault(site, []).append(spec)
    return out


def _constant_delta(group: list[dict], device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
    """The ``[1, width]`` sum of ``group``'s deltas when every op is a plain add; else ``None``.

    A constant vector broadcasts over a stream axis and so cannot exclude one: a ``stream`` has to
    go the modifier way.
    """
    if any(
        str(s.get("op", SteerMethod.ADDITIVE)) != SteerMethod.ADDITIVE or s.get("stream") is not None for s in group
    ):
        return None
    total = sum(torch.tensor(s["vector"], dtype=torch.float32, device=device) * float(s["coeff"]) for s in group)
    return torch.as_tensor(total).to(dtype=dtype).reshape(1, -1)


def _compile_write_req(
    group: list[dict],
    site: _Site,
    *,
    skip_positions: tuple[int, ...],
    prompt_len: int,
    steer_generated: bool,
) -> _WriteReq:
    assert site.delta is not None
    device, dtype = site.delta.device, site.delta.dtype
    constant = _constant_delta(group, device, dtype)
    if constant is not None:
        return _WriteReq(
            vector=constant,
            skip_positions=skip_positions,
            prompt_len=prompt_len,
            steer_generated=steer_generated,
        )
    from interp_engine.vllm_capture.steering import _make_steer_modifiers

    return _WriteReq(
        modify=_make_steer_modifiers(group, device, dtype),
        skip_positions=skip_positions,
        prompt_len=prompt_len,
        steer_generated=steer_generated,
    )


def worker_register_static_write(
    worker: object,
    req_id: str,
    specs: list[dict],
    skip_positions: list[int] | None = None,
    prompt_len: int = 0,
    lens_scope: dict[str, Any] | None = None,
) -> None:
    """Per-request static write. Sliced by ``demux.current_meta`` so a co-batched request is unsteered."""
    static = _state(worker)
    if static is None:
        raise RuntimeError("register_static_write: this worker has no static wraps")
    skip = tuple(int(i) for i in (skip_positions or []))
    generated = True
    length = int(prompt_len)
    if lens_scope:
        skip = tuple(int(i) for i in (lens_scope.get("skip_positions") or skip))
        length = int(lens_scope.get("prompt_len") or length)
        generated = bool(lens_scope.get("steer_generated", False))
    specs, expert = _split_expert_specs(static, specs)
    for wsite, group in expert.items():
        scope = {"steer_generated": generated, "skip_positions": list(skip), "prompt_len": length}
        wsite.reqs[req_id] = (ExpertWrite(group, wsite.n_experts, wsite.d_expert, wsite.device), scope)
    groups = _group_by_site(static, specs)
    if static.program is not None:
        static.program.register(req_id, groups, skip=skip, prompt_len=length, generated=generated)
    by_site: dict[str, _WriteReq] = {}
    for site, group in groups.items():
        by_site[format_address(site.address)] = _compile_write_req(
            group, site, skip_positions=skip, prompt_len=length, steer_generated=generated
        )
    static.write_reqs[req_id] = by_site
    static.registered.add(req_id)
    _get_demux(worker).registered.add(req_id)


def worker_unregister_static_write(worker: object, req_id: str) -> None:
    static = _state(worker)
    if static is None:
        return
    static.write_reqs.pop(req_id, None)
    for wsite in static.expert_writes.values():
        wsite.reqs.pop(req_id, None)
    if static.program is not None:
        static.program.unregister(req_id)
    if req_id not in static.cap_points:
        static.registered.discard(req_id)


def worker_clear_static_delta(worker: object) -> None:
    static = _state(worker)
    if static is None:
        return
    if static.program is not None:
        static.program.clear_global()
    for wsite in static.expert_writes.values():
        wsite.global_entry = None
    for site in static.writes.values():
        site.modify = None
        site.lens_scope = None
        if site.delta is not None:
            site.delta.zero_()
        site.delta_set = False


def worker_register_static_capture(
    worker: object,
    req_id: str,
    points: list[str],
    rows: list[int] | None = None,
    n_prompt: int | None = None,
) -> None:
    static = _state(worker)
    if static is None:
        raise RuntimeError("register_static_capture: this worker has no static wraps")
    wanted: set[str] = set()
    for point in points:
        address = parse_address(point)
        if address.name == ATTN_STATIC_POINT:
            wanted.update(attn_payload_key(role, int(address.layer)) for role in ATTN_STATIC_ROLES)
        else:
            wanted.add(point)
    missing = sorted(wanted - set(static.reads))
    if missing and os.environ.get(STATIC_SKIP_ABSENT_ENV) == "1":
        # The install already dropped these and said why; the caller's point list was built from a
        # spec rather than from this checkpoint, so refusing here would cost the whole capture over a
        # point that was never going to be there. What comes back is short by exactly `missing`, which
        # the caller compares against what it asked for.
        logger.warning("static capture: %s not installed on this checkpoint; harvesting the rest", missing)
        wanted -= set(missing)
        missing = []
    if missing:
        raise ValueError(f"static capture asked for {missing}, not in static reads {sorted(static.reads)}")
    static.cap_points[req_id] = wanted
    if rows is not None and n_prompt is not None:
        static.cap_rows[req_id] = ([int(r) for r in rows], int(n_prompt))
    else:
        static.cap_rows.pop(req_id, None)
    static.harvest.pop(req_id, None)
    static.failed.pop(req_id, None)
    static.registered.add(req_id)
    demux = _get_demux(worker)
    demux.registered.add(req_id)


def worker_collect_static(worker: object, req_id: str) -> dict[str, tuple]:
    return _collect_static(worker, req_id, _encode_harvest)


def collect_static_rows(worker: object, req_id: str) -> dict[str, torch.Tensor]:
    """:func:`worker_collect_static` before encoding, and without the attention sinks."""
    return _collect_static(worker, req_id, lambda rows, picked, w: _harvest_rows(rows, picked, w)[0])


_Picked = tuple[list[int], int] | None


def _collect_static(
    worker: object, req_id: str, read: Callable[[dict[str, list[torch.Tensor]], _Picked, object], dict]
) -> dict:
    static = _state(worker)
    if static is None:
        return {}
    picked = static.cap_rows.get(req_id)
    rows, failure = take_static_rows(static, req_id, final=True)
    if req_id not in static.write_reqs:
        static.registered.discard(req_id)
    raise_if_any_rank_failed(failure, f"static capture for {req_id}")
    return read(rows, picked, worker)


def worker_drain_static(worker: object, req_id: str) -> dict[str, tuple]:
    static = _state(worker)
    if static is None:
        return {}
    picked = static.cap_rows.get(req_id)
    rows, failure = take_static_rows(static, req_id, final=False)
    raise_if_any_rank_failed(failure, f"static capture for {req_id}")
    return _encode_harvest(rows, picked, worker)


def drain_static_rows(worker: object, req_id: str) -> dict[str, torch.Tensor]:
    """:func:`worker_drain_static` before encoding, and without the attention sinks."""
    static = _state(worker)
    if static is None:
        return {}
    picked = static.cap_rows.get(req_id)
    rows, failure = take_static_rows(static, req_id, final=False)
    raise_if_any_rank_failed(failure, f"static capture for {req_id}")
    return _harvest_rows(rows, picked, worker)[0]


def _encode_harvest(rows: dict[str, list[torch.Tensor]], picked: _Picked, worker: object) -> dict[str, tuple]:
    """Encode harvested rows, which the caller has already taken out of the worker state."""
    gathered, attn_layers = _harvest_rows(rows, picked, worker)
    tensors = dict(gathered)
    if attn_layers:
        from interp_engine.vllm_capture.attn import _attn_sinks

        layer_list = _get_layers(_worker_model(worker))
        for layer in sorted(attn_layers):  # one order on every rank: the sinks gather is a collective
            sinks = _attn_sinks(layer_list[layer])
            if sinks is not None:
                tensors[attn_payload_key("sinks", layer)] = sinks
    return encode_payload_dict(tensors)


def _harvest_rows(
    rows: dict[str, list[torch.Tensor]], picked: _Picked, worker: object
) -> tuple[dict[str, torch.Tensor], set[int]]:
    """Taken rows, picked, gathered and scaled per point, and the layers they read attention at."""
    model = _worker_model(worker)
    out: dict[str, torch.Tensor] = {}
    attn_layers: set[int] = set()
    layers = None
    # Sharded points and the attention roles are gathered across ranks before they are encoded:
    # every rank runs this collect, so the all-gather is a legal collective here.
    for key, chunks in rows.items():
        if not chunks:
            continue
        tensor = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
        # Freed key by key, so the peak is the harvest plus one key's copy rather than two harvests.
        chunks.clear()
        if picked is not None:
            wanted_rows, n_prompt = picked
            if int(tensor.shape[0]) != n_prompt:
                raise RuntimeError(
                    f"static capture harvested {int(tensor.shape[0])} rows of {key} for a {n_prompt}-token "
                    "prompt. Most likely the request reached the prefix cache (see VLLMModel._prompt)."
                )
            tensor = tensor[wanted_rows]
        address = parse_address(key)
        if address.name in ATTN_STATIC_ROLES and address.layer is not None:
            attn_layers.add(int(address.layer))
            layers = _get_layers(model) if layers is None else layers
            tensor = gather_attn_role(layer_at(model, int(address.layer), layers), address.name, tensor)
        else:
            tensor = gather_capture(model, key, tensor)
        out[key] = scale_capture(model, key, tensor)
    return out, attn_layers


def decode_static_payload(payloads: object) -> dict[Address, torch.Tensor]:
    """Rank-0 static harvest, same shape as :func:`decode_capture_payload`."""
    return decode_capture_payload(payloads[0] if isinstance(payloads, list | tuple) else payloads)  # type: ignore[index]


def patch_worker_for_static() -> None:
    """Monkeypatch ``Worker.load_model`` so static wraps run before graph capture.

    Must not be a method named ``load_model`` on :class:`InterpWorkerExtension`: vLLM refuses
    extension attribute names that collide with ``Worker``.
    """
    try:
        from vllm.v1.worker.gpu_worker import Worker  # pyright: ignore[reportMissingImports]
    except Exception:  # noqa: BLE001
        return
    orig = Worker.load_model
    if getattr(orig, "_ie_static_load", False):
        return

    def load_model(self, *args, **kwargs):  # noqa: ANN001
        orig(self, *args, **kwargs)
        from interp_engine.vllm_capture.expert_weights import remember_checkpoint

        # Only the MoE expert points need it, and they say so when it is missing.
        with contextlib.suppress(Exception):
            remember_checkpoint(self)
        worker_install_static(self)

    load_model._ie_static_load = True  # type: ignore[attr-defined]
    Worker.load_model = load_model  # type: ignore[method-assign]
