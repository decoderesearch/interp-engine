"""Per-expert MoE neuron activations on the vLLM worker: ``expert_act`` and the routing it is indexed by.

A dense MLP's neuron basis is ``mlp_act``, the input of its down projection. A sparse block has one such
basis per expert -- ``act(gate_e(x)) * up_e(x)``, ``d_expert`` wide -- and a token only ever lands in
``top_k`` of them. vLLM never forms that tensor where a hook can see it: the fused MoE kernels run the
first grouped GEMM, the activation and the second GEMM inside one call (``fused_experts`` / the modular
kernel's ``apply``), with the intermediate in a reused workspace and, on quantized paths, re-quantized
before the second GEMM. Inkling 2 goes further and has no ``FusedMoE`` at all, only its own Triton
routing and expert kernels (``vllm/models/inkling2/nvidia/moe.py``).

So the activation is **rebuilt, at the block, from the block's own input**, and the routing it is
indexed by is the block's own router run on that same input:

1. a forward pre-hook on the MoE block takes the hidden state the experts consume (and the router
   logits, where the block is handed them);
2. the block's router is called on it -- the same object the kernel path calls, so the same top-k and
   the same weights, in the router's slot order;
3. for each expert that received a token, its gate/up rows are dequantized (only that expert's, only
   once per forward) and applied to the tokens routed to it, followed by the family's activation.

The output is token-major tensors, which is what lets them through the per-request demux and the
visit gate unchanged:

``expert_indices``  ``[tokens, top_k]``           the global expert id in each routing slot
``expert_weights``  ``[tokens, top_k]``           the weight that slot's output is scaled by
``expert_act``      ``[tokens, top_k, d_expert]`` the hidden activation of that slot's expert, *before*
                                                  the routing weight (which some kernels fold in early)
``expert_gate``     ``[tokens, top_k, d_expert]`` that expert's gate projection, before the activation
``expert_up``       ``[tokens, top_k, d_expert]`` that expert's up projection, before the activation

``expert_gate`` and ``expert_up`` are the two halves of the first GEMM that ``expert_act`` is computed
from (``expert_act = act(expert_gate, expert_up)``, with the family's own activation: plain
``act(gate) * up``, gpt-oss's clamped SwiGLU, Inkling's softcapped SiTU), split by the family's own
layout (gate rows then up rows, or interleaved), so they are raw pre-activations: no clamp, no softcap.
In every family served here the activation's sign is the gate's (``silu``, ``gelu``, gpt-oss's
``g * sigmoid(1.702 g)`` and Inkling's ``softcap(g, 4) * sigmoid(g)`` are all positive exactly where
``g > 0``), so "the gate is open" is ``expert_gate > 0``. They are capture-only, and never steered:
a steer of ``expert_act`` changes the activation after them.

A neuron is ``(expert, unit)``; a dashboard addresses it as the flat index ``expert * d_expert + unit``
over a virtual ``n_experts * d_expert`` basis, see :func:`flat_neuron_ids` / :func:`to_dense`.

**Why rebuild rather than tap the kernel.** A tap on the modular kernel's ``activation`` call (the
``intermediate_cache2`` of ``TritonExperts.apply``) is free and exact for that one kernel, but the
kernel is chosen per checkpoint, quantization and GPU by vLLM's MoE oracle, several kernels fuse the
activation with the down-projection's input quantization so the bf16 tensor never exists, and Inkling's
kernels are none of them. The rebuild works on every block an adapter below knows, costs one extra
first-GEMM for the tokens and experts actually routed (``2 * tokens * top_k * 2 * d_expert * d_model``
FLOPs) at only the hooked layers, and is verified the one way that cannot be argued around:
:func:`closure_error` pushes the rebuilt activation through the down projection, weights and sums it,
and compares that with what the fused kernel returned.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from typing import Any

import torch

from interp_engine.vllm_capture import expert_weights
from interp_engine.vllm_capture.expert_weights import ExpertWeights

#: The points this module serves. ``expert_indices``/``expert_weights`` are the rows the point table
#: lists as unreachable on vLLM; they come out of the same router call that indexes ``expert_act``.
EXPERT_POINTS = ("expert_act", "expert_indices", "expert_weights", "expert_gate", "expert_up")

#: The two halves of the first GEMM, before the activation: capture-only (see the module docstring).
EXPERT_PRE_POINTS = frozenset({"expert_gate", "expert_up"})

#: The points rebuilt from the experts' weights, so refused where the weights cannot be read; the
#: routing points need only the router.
EXPERT_WEIGHT_POINTS = frozenset({"expert_act"}) | EXPERT_PRE_POINTS


@dataclass
class ExpertDecomposition:
    """One block's routed computation on one forward, slot by slot. See the module docstring."""

    indices: torch.Tensor  # [T, k] int64, global expert ids
    weights: torch.Tensor  # [T, k] float32
    acts: torch.Tensor  # [T, k, d_expert]
    gate: torch.Tensor | None = None  # [T, k, d_expert], the gate projection; None unless asked for
    up: torch.Tensor | None = None  # [T, k, d_expert], the up projection; None unless asked for
    #: The block's ``output_scale``. ``weights`` stay the router's, which :meth:`ExpertAdapter.recombine`
    #: and a steer multiply by it after the sum; the ``expert_weights`` point carries it folded in, so
    #: it is what each slot's output is scaled by, as the eager engine reads it off an HF router that
    #: folds ``routed_scaling_factor`` (DeepSeek-V2/V3, 2.5 on V3) into its weights.
    scale: float = 1.0

    def point(self, name: str) -> torch.Tensor:
        if name in EXPERT_PRE_POINTS:
            value = self.gate if name == "expert_gate" else self.up
            if value is None:
                raise RuntimeError(f"{name} was not rebuilt in this decomposition (decompose(..., pre=True))")
            return value
        if name == "expert_weights":
            return self.weights * self.scale if self.scale != 1.0 else self.weights
        return {"expert_act": self.acts, "expert_indices": self.indices}[name]

    @property
    def has_acts(self) -> bool:
        """False for a routing-only decomposition (``acts`` is ``[T, k, 0]``)."""
        return self.acts.shape[-1] > 0

    @property
    def has_pre(self) -> bool:
        """Whether ``expert_gate`` / ``expert_up`` were rebuilt too."""
        return self.gate is not None

    def with_acts(self, acts: torch.Tensor) -> ExpertDecomposition:
        """This decomposition with ``acts`` in place of its activations (a steer's), the rest kept."""
        return dataclasses.replace(self, acts=acts)

    def rows(self, start: int, end: int) -> ExpertDecomposition:
        """Token rows ``start:end`` of every tensor."""
        cut = lambda t: None if t is None else t[start:end]  # noqa: E731
        return ExpertDecomposition(
            self.indices[start:end],
            self.weights[start:end],
            self.acts[start:end],
            cut(self.gate),
            cut(self.up),
            self.scale,
        )


# --- addressing ------------------------------------------------------------------------------------


def flat_neuron_ids(indices: torch.Tensor, d_expert: int) -> torch.Tensor:
    """``[T, k, d_expert]`` flat neuron ids ``expert * d_expert + unit``, aligned with ``expert_act``."""
    units = torch.arange(d_expert, device=indices.device)
    return indices.long().unsqueeze(-1) * d_expert + units


def to_dense(decomp: ExpertDecomposition, n_experts: int) -> torch.Tensor:
    """``[T, n_experts * d_expert]``, zero for every expert a token was not routed to.

    Memory is ``n_experts / top_k`` times the sparse form (16x on Inkling, 8x on OLMoE), so this is for
    small slices and tests; a dashboard should keep the sparse ``(indices, acts)`` pair.
    """
    T, k, d = decomp.acts.shape
    dense = decomp.acts.new_zeros(T, n_experts * d)
    dense.scatter_(1, flat_neuron_ids(decomp.indices, d).reshape(T, k * d), decomp.acts.reshape(T, k * d))
    return dense


def neuron(decomp: ExpertDecomposition, expert: int, unit: int) -> torch.Tensor:
    """``[T]`` activation of one ``(expert, unit)`` neuron, 0 where the token did not route to it."""
    hit = decomp.indices == expert  # [T, k]; an expert appears at most once per token
    vals = decomp.acts[..., unit]
    return torch.where(hit, vals, torch.zeros_like(vals)).sum(-1)


# --- the rebuild -----------------------------------------------------------------------------------


def _per_expert(x: torch.Tensor, indices: torch.Tensor, d_out: int, fn: Any, out_dtype: torch.dtype) -> torch.Tensor:
    """``fn(expert, x_rows) -> [rows, d_out]`` applied to the rows routed to each expert, in slot order."""
    T, k = indices.shape
    flat = indices.reshape(-1)
    out = torch.zeros(T * k, d_out, dtype=out_dtype, device=x.device)
    order = torch.argsort(flat, stable=True)
    sorted_ids = flat[order]
    experts, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
    start = 0
    for expert, count in zip(experts.tolist(), counts.tolist(), strict=True):
        rows = order[start : start + count]
        start += count
        if expert < 0:  # not routed (padding, or another rank's expert)
            continue
        out[rows] = fn(expert, x[rows // k]).to(out_dtype)
    return out.view(T, k, d_out)


def _grouped(
    x: torch.Tensor,
    indices: torch.Tensor,
    n_experts: int,
    d_out: int,
    bank: Any,
    activate: Any,
    chunk: int,
    pre: torch.Tensor | None = None,
) -> torch.Tensor:
    """The same as ``_per_expert`` with ``act``, as a handful of batched kernels per chunk of experts.

    Rows are sorted by expert and laid out padded, ``[experts, max_rows, d_model]``, so one ``bmm``
    against ``bank(expert_ids) -> [experts, 2 * d_expert, d_model]`` does every expert's first GEMM at
    once. Padding costs ``n_experts * max_rows`` rows of compute against ``tokens * top_k`` useful ones,
    which is close to 1x on a prefill (load-balanced routers) and irrelevant on a decode step, and buys
    out of the Python loop: ~5 launches per chunk instead of ~8 per expert. ``chunk`` bounds how many
    experts' weights ``bank`` materializes at once, which matters where it has to dequantize them.

    ``pre``, a zeroed ``[T * k, 2 * d_out]`` buffer, also receives each routed slot's ``gate_up``.
    """
    T, k = indices.shape
    flat = indices.reshape(-1)
    out = torch.zeros(T * k, d_out, dtype=torch.float32, device=x.device)
    valid = flat >= 0
    counts = torch.bincount(flat[valid], minlength=n_experts)
    order = torch.argsort(torch.where(valid, flat, n_experts), stable=True)  # unrouted slots sort last
    starts = torch.cumsum(counts, 0) - counts
    max_rows = int(counts.max().item()) if counts.numel() else 0
    if max_rows == 0:
        return out.view(T, k, d_out)
    lane = torch.arange(max_rows, device=x.device)
    used = torch.nonzero(counts).flatten()  # experts no token routed to cost nothing, not even a dequant
    for lo in range(0, used.numel(), chunk):
        ids = used[lo : lo + chunk]
        slot = (starts[ids, None] + lane).clamp_max(T * k - 1)  # [C, max_rows] into `order`
        mask = lane < counts[ids, None]
        rows = order[slot]  # flat (token * k + slot) indices
        xs = x[rows // k] * mask.unsqueeze(-1).to(x.dtype)  # [C, max_rows, d_model]
        gate_up = torch.bmm(xs, bank(ids).transpose(1, 2)).float()  # [C, max_rows, 2 * d_expert]
        out[rows[mask]] = activate(gate_up)[mask]
        if pre is not None:
            pre[rows[mask]] = gate_up[mask].to(pre.dtype)
    return out.view(T, k, d_out)


#: Above this many routed slots per expert, :meth:`ExpertAdapter.decompose` takes the sorted path.
_GROUPED_MAX_SLOTS_PER_EXPERT = 32

#: Benchmarks only (:func:`worker_set_sorted_path`): off sends prefills back through the per-expert loop.
_SORTED_ENABLED = [True]

#: Rows per activation call in :func:`_sorted`: bounds its fp32 temporaries (~150 MB at Inkling's width).
_SORTED_ACT_ROWS = 16384

#: ``INTERP_ENGINE_EXPERT_FUSED_ACT=0`` runs the activation op by op instead of as one compiled kernel.
_FUSED_ACT = [os.environ.get("INTERP_ENGINE_EXPERT_FUSED_ACT", "1") != "0"]


def _fused(activate: Any) -> Any:
    """``activate(gate_up.float()).to(dtype)`` as one kernel: the upcast, the family's activation and the
    cast back, which op by op is a handful of full-size fp32 temporaries and launches (Inkling's softcapped
    SwiGLU: ~3-6 ms of a prefill's rebuild). Falls back to the op-by-op form, for good, if compiling fails.
    """

    def plain(gate_up: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return activate(gate_up.float()).to(dtype)

    if not _FUSED_ACT[0]:
        return plain
    compiled = torch.compile(plain, dynamic=True)
    state = {"ok": True}

    def run(gate_up: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if state["ok"] and gate_up.is_cuda:
            try:
                return compiled(gate_up, dtype)
            except Exception:  # noqa: BLE001 - no compiler on this host: same numbers, slower
                state["ok"] = False
        return plain(gate_up, dtype)

    return run


def _sorted(
    x: torch.Tensor, indices: torch.Tensor, adapter: ExpertAdapter, pre: torch.Tensor | None = None
) -> torch.Tensor:
    """``expert_act`` with one gather, one GEMM per routed expert, and one activation and one scatter.

    The per-expert loop (:func:`_per_expert`) launches a gather, a GEMM, the activation's handful of
    elementwise kernels and a scatter for *each* routed expert; on a prefill, where every expert is
    routed, the elementwise launches cost more than the GEMMs (``profile_rebuild``). Here the slots are
    sorted by expert once, each expert's GEMM writes its contiguous block of one ``gate_up`` buffer, and
    the activation and the scatter back to slot order run over all of it. Same arithmetic, same
    dtypes, so the same numbers. Written straight into the model dtype, with no zero fill: every row
    is either a routed slot or, explicitly, an unrouted one.

    ``pre``, a zeroed ``[T * k, 2 * d_expert]`` buffer, also receives each routed slot's ``gate_up``.
    """
    T, k = indices.shape
    n_experts, d = adapter.n_experts, adapter.d_expert
    flat = indices.reshape(-1)
    key = torch.where(flat >= 0, flat, n_experts)  # unrouted slots sort last
    order = torch.argsort(key, stable=True)
    counts = torch.bincount(key, minlength=n_experts + 1).tolist()  # the one host sync
    n_valid = T * k - counts[n_experts]
    out = torch.empty(T * k, d, dtype=x.dtype, device=x.device)
    if n_valid < T * k:
        out[order[n_valid:]] = 0
    if n_valid == 0:
        return out.view(T, k, d)
    routed = order[:n_valid]
    xs = x[routed // k]
    gate_up = torch.empty(n_valid, 2 * d, dtype=x.dtype, device=x.device)
    start = 0
    for expert, count in enumerate(counts[:n_experts]):
        if count:
            w, b = adapter.w13_of(expert)
            block = gate_up[start : start + count]
            torch.mm(xs[start : start + count], w.t(), out=block)
            if b is not None:
                block += b
            start += count
    if pre is not None:
        pre[routed] = gate_up.to(pre.dtype)
    for lo in range(0, n_valid, _SORTED_ACT_ROWS):
        hi = min(lo + _SORTED_ACT_ROWS, n_valid)
        out[routed[lo:hi]] = adapter.activate_to(gate_up[lo:hi], x.dtype)
    return out.view(T, k, d)


class ExpertAdapter:
    """What the rebuild needs from one family's MoE block. One subclass per family.

    A family gives its routing (:meth:`route`), its activation (:meth:`activate`) and where its expert
    weights come from (:meth:`_load_weights`, an :class:`~.expert_weights.ExpertWeights`); everything
    else -- the first GEMM, the per-expert reference, the down projection -- is here, on plain
    model-dtype matrices, whatever format the checkpoint stores them in.

    The routing points need only the router. ``expert_act`` also needs the weights, and a block whose
    weights cannot be read (:meth:`act_refusal`) still serves ``expert_indices`` / ``expert_weights``.
    """

    n_experts: int
    top_k: int

    def route(self, x: torch.Tensor, router_logits: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """``(weights [T,k] fp32, ids [T,k] int64)`` -- the decision the block's kernel acts on."""
        raise NotImplementedError

    def activate(self, gate_up: torch.Tensor) -> torch.Tensor:
        """The family's activation on fp32 ``[..., 2 * d_expert]`` gate/up columns (unweighted)."""
        raise NotImplementedError

    def _load_weights(self) -> ExpertWeights:
        raise NotImplementedError

    def act_refusal(self) -> str | None:
        """Why ``expert_act`` cannot be rebuilt on this block (its weights or its activation), or None.

        Cheap: it reads the checkpoint's index and headers, not its tensors."""
        return None

    @property
    def weights(self) -> ExpertWeights:
        w = self.__dict__.get("_weights")
        if w is None:
            if (why := self.act_refusal()) is not None:
                raise NotImplementedError(why)
            w = self.__dict__["_weights"] = self._load_weights()
        return w

    @property
    def d_expert(self) -> int:
        return self.weights.d_expert

    @property
    def d_model(self) -> int:
        return self.weights.d_model

    #: Benchmarks and validation: the per-expert loop only (see Inkling's activation rounding).
    sorted_path = True

    @property
    def bank_chunk(self) -> int | None:
        """Experts per batched chunk in :func:`_grouped`; None sends small calls down the per-expert loop
        (which adds a bias the padded bmm would not)."""
        return None if self.weights.b13 is not None else 16

    def bank(self, ids: torch.Tensor) -> torch.Tensor:
        """``[len(ids), 2 * d_expert, d_model]`` gate/up weights of the sorted experts ``ids``."""
        return self.weights.w13_bank(ids)

    def w13_of(self, expert: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``(W, bias)`` of one expert's fused gate/up projection, rows in :meth:`activate`'s order."""
        w = self.weights
        return w.w13(expert), None if w.b13 is None else w.b13[expert]

    def pre_act(self, expert: int, x: torch.Tensor) -> torch.Tensor:
        """``[rows, 2 * d_expert]`` first GEMM of ``expert`` on ``x``: gate and up, in :meth:`activate`'s layout."""
        w, b = self.w13_of(expert)
        return torch.nn.functional.linear(x.to(w.dtype), w, b)

    def act(self, expert: int, x: torch.Tensor) -> torch.Tensor:
        """``[rows, d_expert]`` hidden activation of ``expert`` on ``x`` (unweighted)."""
        return self.activate(self.pre_act(expert, x).float())

    def split(self, gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(gate, up)``, each ``[..., d_expert]``, from ``[..., 2 * d_expert]`` columns in :meth:`activate`'s layout."""
        if self.interleaved:
            return gate_up[..., 0::2], gate_up[..., 1::2]
        gate, up = gate_up.chunk(2, dim=-1)
        return gate, up

    def join(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """The inverse of :meth:`split`: ``activate(join(gate, up))`` is ``expert_act``."""
        if self.interleaved:
            return torch.stack([gate, up], -1).flatten(-2)
        return torch.cat([gate, up], -1)

    def down(self, expert: int, act: torch.Tensor) -> torch.Tensor:
        """``[rows, d_model]`` down projection of ``expert``, bias included."""
        w2, b2 = self.weights.w2(expert), self.weights.b2
        return torch.nn.functional.linear(act.to(w2.dtype), w2, None if b2 is None else b2[expert])

    def down_delta(self, expert: int, delta: torch.Tensor) -> torch.Tensor:
        """The down projection's *linear* part on ``delta`` -- no bias -- which is what a change to the
        activation changes the output by."""
        w2 = self.weights.w2(expert)
        return torch.nn.functional.linear(delta.to(w2.dtype), w2)

    def decompose(
        self,
        x: torch.Tensor,
        router_logits: Any = None,
        *,
        acts: bool = True,
        pre: bool = False,
        routing: ExpertDecomposition | None = None,
    ) -> ExpertDecomposition:
        """The routing of ``x`` and, with ``acts``, every routed slot's activation; with ``pre``, its gate
        and up projections as well (and the activation, which comes from them for free). ``routing`` is a
        decomposition of the same call already made without them, whose routing is reused."""
        x = x.reshape(-1, x.shape[-1])
        weights, ids = (routing.weights, routing.indices) if routing is not None else self.route(x, router_logits)
        if not (acts or pre) or self.act_refusal() is not None:
            # Routing only: the routing points need nothing more, and a refused ``expert_act`` was
            # refused at registration.
            return ExpertDecomposition(
                indices=ids, weights=weights, acts=x.new_empty(*ids.shape, 0), scale=self.output_scale
            )
        T, k = ids.shape
        gate_up = torch.zeros(T * k, 2 * self.d_expert, dtype=x.dtype, device=x.device) if pre else None
        # Measured on an RTX 5090 (64 experts, d_model 2048): the padded bmm wins on decode and small
        # prefills (~20% at 8-128 tokens), the sorted path on large ones, where each expert's GEMM is big
        # enough to fill the card and the padding is pure waste.
        if self.bank_chunk and ids.numel() <= _GROUPED_MAX_SLOTS_PER_EXPERT * self.n_experts:
            out = _grouped(x, ids, self.n_experts, self.d_expert, self.bank, self.activate, self.bank_chunk, gate_up)
        elif self.sorted_path and _SORTED_ENABLED[0]:
            out = _sorted(x, ids, self, gate_up)
        elif pre:
            full = _per_expert(x, ids, 2 * self.d_expert, self.pre_act, torch.float32)
            out = self.activate(full)
            gate_up = full.view(T * k, -1).to(x.dtype)
        else:
            out = _per_expert(x, ids, self.d_expert, self.act, torch.float32)
        decomp = ExpertDecomposition(indices=ids, weights=weights, acts=out.to(x.dtype), scale=self.output_scale)
        if gate_up is not None:
            gate, up = self.split(gate_up.view(T, k, -1))
            decomp.gate, decomp.up = gate.contiguous(), up.contiguous()
        return decomp

    #: Whether ``w13`` interleaves gate and up (row ``2u`` gate, ``2u + 1`` up) rather than stacking
    #: every gate row before every up row. Decides which rows one unit needs (:meth:`unit_rows`).
    interleaved = False

    def unit_rows(self, units: torch.Tensor) -> torch.Tensor:
        """The rows of ``w13`` that units ``units`` read, in the layout :meth:`activate` expects."""
        if self.interleaved:
            return torch.stack([2 * units, 2 * units + 1], -1).flatten()
        return torch.cat([units, units + self.d_expert])

    def select_acts(
        self, x: torch.Tensor, ids: torch.Tensor, wanted: dict[int, list[int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Only the activations of the ``(expert, unit)`` neurons in ``wanted`` (``{expert: [unit]}``).

        Returns ``([T, k, U], units)``: ``units`` is the sorted union of the units asked for, and column
        ``j`` of a slot is unit ``units[j]`` of that slot's expert where that neuron was asked for, else
        0. Each expert asked for costs a GEMM of its routed tokens against ``2 * len(its units)`` rows
        rather than ``2 * d_expert``, and the experts nobody asked for cost nothing.
        """
        x = x.reshape(-1, x.shape[-1])
        T, k = ids.shape
        units = sorted({u for us in wanted.values() for u in us})
        column = {u: j for j, u in enumerate(units)}
        out = x.new_zeros(T * k, len(units))
        flat = ids.reshape(-1)
        for expert, us in wanted.items():
            slots = torch.nonzero(flat == expert).flatten()
            if slots.numel() == 0:
                continue
            mine = sorted(set(us))
            rows = self.unit_rows(torch.tensor(mine, device=x.device))
            w, b = self.w13_of(expert)
            gate_up = torch.nn.functional.linear(x[slots // k].to(w.dtype), w[rows], None if b is None else b[rows])
            cols = torch.tensor([column[u] for u in mine], device=x.device)
            out[slots.unsqueeze(-1), cols] = self.activate(gate_up.float()).to(x.dtype)
        return out.view(T, k, len(units)), torch.tensor(units, dtype=torch.long)

    def activate_to(self, gate_up: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """:meth:`activate` on model-dtype ``gate_up``, returned in ``dtype``, fused into one kernel."""
        fn = self.__dict__.get("_activate_fused")
        if fn is None:
            fn = self.__dict__["_activate_fused"] = _fused(self.activate)
        return fn(gate_up, dtype)

    def adds_correction(self) -> bool:
        """Whether this rank adds a steer's correction to the block's output (see FusedMoEAdapter)."""
        return True

    def recombine(self, decomp: ExpertDecomposition) -> torch.Tensor:
        """``sum_k weight * down(act)`` in fp32: what the block's routed experts should have returned."""
        T, k, _ = decomp.acts.shape
        d_model = self.d_model
        # One row per slot, its routing weight riding along as a last column so `_per_expert` (which
        # hands `fn` rows only) can pass it to `weighted_down`.
        rows = torch.cat([decomp.acts.reshape(T * k, -1).float(), decomp.weights.reshape(T * k, 1).float()], -1)

        def _down(expert: int, r: torch.Tensor) -> torch.Tensor:
            return self.weighted_down(expert, r[:, :-1], r[:, -1:]).float()

        per_slot = _per_expert(rows, decomp.indices.reshape(-1, 1), d_model, _down, torch.float32)
        return per_slot.view(T, k, d_model).sum(1) * self.output_scale

    def weighted_down(self, expert: int, act: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """``weight * down(act)`` for one expert's rows; a family whose kernel folds the weight in first
        (Inkling) overrides this to do it in the kernel's order."""
        return self.down(expert, act) * weight

    @property
    def output_scale(self) -> float:
        """What the block multiplies its routed output by after the weighted sum (1 for most families)."""
        return 1.0


def closure_error(adapter: ExpertAdapter, decomp: ExpertDecomposition, block_out: torch.Tensor) -> dict:
    """How far ``recombine(decomp)`` is from the routed output the fused kernel actually produced."""
    ref = block_out.reshape(-1, block_out.shape[-1]).float()
    got = adapter.recombine(decomp)
    diff = (got - ref).abs()
    return {
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "ref_mean_abs": ref.abs().mean().item(),
        "rel_fro": (torch.linalg.norm(got - ref) / torch.linalg.norm(ref).clamp_min(1e-12)).item(),
        "cos": torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item(),
    }


# --- vLLM FusedMoE (MoERunner) ---------------------------------------------------------------------


def _swigluoai(gate_up: torch.Tensor, alpha: float = 1.702, limit: float = 7.0) -> torch.Tensor:
    """gpt-oss's clamped SwiGLU on interleaved gate/up columns (vLLM's ``SwigluOAIAndMul.forward_native``)."""
    gate = gate_up[..., 0::2].clamp(max=limit)
    up = gate_up[..., 1::2].clamp(-limit, limit)
    return (up + 1) * gate * torch.sigmoid(gate * alpha)


def _gated(act: Any) -> Any:
    """``act(gate) * up`` on ``[gate rows | up rows]``, the order ``silu_and_mul`` reads."""

    def activate(gate_up: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        return act(gate) * up

    return activate


class FusedMoEAdapter(ExpertAdapter):
    """vLLM's ``FusedMoE`` (a ``MoERunner`` since 0.3x): every native MoE family and the Transformers
    backend's MoE (OLMoE, Qwen2-MoE) route through it.

    Routing is the runner's own router. The weights are the block's own stacks when unquantized and the
    checkpoint's otherwise (:mod:`.expert_weights`), so the quantization method, its kernel and the GPU
    play no part.

    Under tensor or expert parallelism every rank holds a shard (units, or experts) while the router is
    replicated, so each rank reads every expert's weights from the checkpoint and rebuilds the whole
    decomposition itself: rank 0's rows are complete with no collective, and a steer's correction is the
    same on every rank. Data, context or sequence parallelism -- where a rank sees only some of the
    tokens -- is refused.
    """

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        cfg = runner.moe_config
        par = cfg.moe_parallel_config
        if par.dp_size > 1 or par.pcp_size > 1 or par.is_sequence_parallel or par.use_all2all_kernels:
            raise NotImplementedError(
                "expert points where each rank sees only some tokens (data, context or sequence parallel "
                "MoE, all2all kernels): the block's input on one rank is not the whole batch"
            )
        self.parallel = par.tp_size > 1 or par.ep_size > 1
        self.n_experts = cfg.num_experts
        self.top_k = cfg.experts_per_token

    def act_refusal(self) -> str | None:
        if "_refusal" in self.__dict__:
            return self.__dict__["_refusal"]
        why = None
        try:
            self._activate = self._activation()
            if getattr(self.runner.routed_experts, "apply_router_weight_on_input", False):
                why = (
                    "expert_act where the routing weight scales the expert's INPUT (Llama-4): the hidden "
                    "activation is then of the weighted input, a different quantity"
                )
            elif self.parallel or self._block_layout() is None:
                expert_weights.checkpoint_format(self.runner)
        except NotImplementedError as exc:
            why = str(exc)
        self.__dict__["_refusal"] = why
        return why

    def _activation(self) -> Any:
        from vllm.model_executor.layers.fused_moe.activation import (  # pyright: ignore[reportMissingImports]
            MoEActivation,
        )

        act = self.runner.activation
        table = {
            MoEActivation.SILU: _gated(torch.nn.functional.silu),
            MoEActivation.GELU: _gated(torch.nn.functional.gelu),
            MoEActivation.GELU_TANH: _gated(lambda g: torch.nn.functional.gelu(g, approximate="tanh")),
            MoEActivation.SWIGLUOAI: _swigluoai,
        }
        if act not in table:
            raise NotImplementedError(f"expert_act for MoE activation {act.value!r}")
        self.interleaved = act == MoEActivation.SWIGLUOAI  # gpt-oss: gate and up alternate
        return table[act]

    def _unquantized(self) -> bool:
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (  # pyright: ignore[reportMissingImports]
            UnquantizedFusedMoEMethod,
        )

        return isinstance(self.runner.routed_experts.quant_method, UnquantizedFusedMoEMethod)

    def _block_layout(self) -> str | None:
        """How an unquantized block's live ``w13`` is laid out: ``"gate_up"``, ``"up_gate"``, or None
        where it is not the checkpoint's matrix at all (quantized, or re-laid for its kernel).

        vLLM rewrites unquantized experts for some kernels after loading: FlashInfer CUTLASS (the bf16
        default on Blackwell) swaps the halves to ``[up; gate]``, TRT-LLM pads and re-blocks, CuTeDSL
        interleaves, AITER shuffles. The swap is undone per expert; the rest are read from the checkpoint.
        """
        if not self._unquantized():
            return None
        experts = self.runner.routed_experts
        backend = getattr(getattr(experts.quant_method, "unquantized_backend", None), "name", "TRITON")
        if backend in ("TRITON", "BATCHED_TRITON", "CPU", "XPU", "TPU", "NONE"):
            return "gate_up"
        if backend == "FLASHINFER_CUTLASS":
            gated = getattr(getattr(experts, "moe_config", None), "is_act_and_mul", True)
            return "up_gate" if gated else "gate_up"
        return None

    def _load_weights(self) -> ExpertWeights:
        experts = self.runner.routed_experts
        layout = self._block_layout()
        if layout is not None and not self.parallel:
            return expert_weights.from_block(
                experts.w13_weight,
                experts.w2_weight,
                getattr(experts, "w13_bias", None),
                getattr(experts, "w2_bias", None),
                up_first=layout == "up_gate",
            )
        return expert_weights.from_checkpoint(self.runner, experts.w13_weight.device)

    def activate(self, gate_up):  # noqa: ANN001
        return self._activate(gate_up)

    def adds_correction(self) -> bool:
        """Whether this rank adds a steer's correction to the block's output. Every rank computes the
        whole correction; where the runner returns its partial sum for the model to reduce later, only
        rank 0 adds it, so the reduction counts it once."""
        cfg = self.runner.moe_config
        if not self.parallel or not cfg.skip_final_all_reduce:
            return True
        from vllm.distributed import get_tensor_model_parallel_rank  # pyright: ignore[reportMissingImports]

        return get_tensor_model_parallel_rank() == 0

    def route(self, x, router_logits):  # noqa: ANN001
        if isinstance(router_logits, tuple):
            # The Transformers backend routes in the HF block and hands the runner the decision.
            ids, weights = router_logits
            return weights.float(), ids.long()
        gate = getattr(self.runner, "gate", None)
        if gate is not None:
            # A runner that holds its gate computes the logits itself, and whatever it was handed in
            # their place is a placeholder: the Transformers backend's fused MoE path passes the hidden
            # state there (`experts(hidden_states, router_logits=hidden_states)`).
            out = gate(x)
            router_logits = out[0] if isinstance(out, tuple) else out
        elif router_logits is None:
            raise RuntimeError("FusedMoE block was called without router logits and holds no gate")
        weights, ids = self.runner.router.select_experts(hidden_states=x, router_logits=router_logits)
        return weights.float(), ids.long()

    @property
    def output_scale(self) -> float:
        # `MoERunner._maybe_apply_routed_scale_to_output`: the scale multiplies the routed output unless
        # the router already folded it into the weights (RoutedScaleMode.ROUTER leaves this at 1).
        return float(getattr(self.runner, "routed_scaling_factor", 1.0) or 1.0)


# --- Inkling 2 (custom NVFP4 / MXFP8 kernels) ------------------------------------------------------


def _inkling_softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return cap * torch.tanh(x / cap) if cap > 0 else x


class Inkling2Adapter(ExpertAdapter):
    """vLLM's ``Inkling2MoE``: 128 routed experts, top-8, no shared expert; NVFP4 weights on layers 0-19
    and MXFP8 on 20-23 (``hf_quant_config.json``), read from the checkpoint like any quantized block's,
    so every Inkling kernel path (SM120 Triton, SM100, Hopper/Humming) is served the same way.

    Routing is ``ops.moe_sm90.select_experts`` -- the same ``_select_experts`` the SM100/SM120 ``route``
    kernel runs, minus the expert-sorted layout -- asked for all experts (``all_experts``), which is what
    ``Inkling2MoE.routed_expert_ids`` already does for vLLM's routed-experts capture. Weights are
    selected on ``logits + bias`` and weighted by the selected experts' sigmoids renormalized over the
    top-k and times ``route_scale`` (``ops.moe._routing_weights``) -- so the weights sum to 8, not 1.

    The activation is the softcapped SwiGLU ("SiTU") of ``ops.activation._situ``::

        softcap(gate, 4) * sigmoid(gate) * softcap(up, 25)

    with gate and up **interleaved** in ``w13`` (row ``2u`` is unit ``u``'s gate, ``2u + 1`` its up). The
    kernel multiplies by the routing weight inside the same expression before re-quantizing for the
    down GEMM; ``expert_act`` stops before that multiply, like every other family's.

    One precision caveat the closure check makes visible: the real kernel quantizes the *input* to
    NVFP4 too, and this rebuild applies the dequantized weights to the bf16 input. So ``expert_act`` is
    the activation of the unquantized hidden state through the deployed weights -- the quantity an SAE
    on the bf16 residual stream sees -- not bit-for-bit what the kernel fed its second GEMM.
    """

    def __init__(self, moe: Any) -> None:
        experts = moe.experts
        if experts.ep_size != 1:
            raise NotImplementedError("expert points under expert parallelism: this rank holds a subset of experts")
        self.moe = moe
        self.experts = experts
        self.gate = moe.gate
        self.n_experts = experts.num_experts
        self.top_k = experts.topk
        self.gate_cap = experts.gate_cap
        self.up_cap = experts.up_cap
        self.interleaved = True
        #: Validation only: round the expert input and the down projection's input through the same
        #: NVFP4 / MXFP8 activation quantizers the kernels use, so :func:`closure_error` measures the
        #: rebuild rather than the precision the kernel throws away. Off for capture (see the class
        #: docstring: ``expert_act`` is of the unquantized hidden state).
        self.emulate_activation_quant = False

    @property
    def d_expert(self) -> int:  # type: ignore[override]
        return self.experts.intermediate_size

    @property
    def d_model(self) -> int:  # type: ignore[override]
        return self.experts.hidden_size

    def act_refusal(self) -> str | None:
        if "_refusal" not in self.__dict__:
            try:
                expert_weights.checkpoint_format(self.moe)
                self.__dict__["_refusal"] = None
            except NotImplementedError as exc:
                self.__dict__["_refusal"] = str(exc)
        return self.__dict__["_refusal"]

    def _load_weights(self) -> ExpertWeights:
        return expert_weights.from_checkpoint(self.moe, self.gate.weight.device)

    @property
    def sorted_path(self) -> bool:  # type: ignore[override]
        # The rounding emulation quantizes each expert's own rows, which only the loop does.
        return not self.emulate_activation_quant

    @property
    def bank_chunk(self) -> int | None:  # type: ignore[override]
        # 16 experts' w13 is ~170 MiB of bf16 -- what vLLM leaves free for transients after it sizes the
        # KV cache is a couple of GiB. The emulated-rounding path stays on the per-expert loop.
        return None if self.emulate_activation_quant else 16

    def route(self, x, router_logits):  # noqa: ANN001
        from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts  # pyright: ignore[reportMissingImports]

        g = self.gate
        ids, weights, _ = select_experts(x.contiguous(), g.weight, g.bias, g.topk, g.route_scale, self.moe.all_experts)
        return weights.view(ids.shape).float(), ids.long()

    def _fake_quant(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` rounded through the kernels' own activation quantizer, back in bf16."""
        x = x.to(torch.bfloat16).contiguous()
        if self.experts.nvfp4:
            from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (  # pyright: ignore[reportMissingImports]
                break_fp4_bytes,
            )
            from vllm.models.inkling2.nvidia.ops.nvfp4 import nvfp4_quantize  # pyright: ignore[reportMissingImports]

            values, scales, amax = nvfp4_quantize(x)
            e2m1 = break_fp4_bytes(values, torch.float32).view(x.shape[0], -1, 16)
            per_block = scales.float().view(x.shape[0], -1, 1) * (amax / 1536.0).view(-1, 1, 1)
            return (e2m1 * per_block).view_as(x).to(torch.bfloat16)
        from vllm.models.inkling2.nvidia.ops.mxfp8 import mxfp8_quantize  # pyright: ignore[reportMissingImports]

        values, scales = mxfp8_quantize(x)
        scale = torch.exp2(scales.float() - 127.0).view(x.shape[0], -1, 1)
        return (values.float().view(x.shape[0], -1, 32) * scale).view_as(x).to(torch.bfloat16)

    def pre_act(self, expert, x):  # noqa: ANN001
        return super().pre_act(expert, self._fake_quant(x) if self.emulate_activation_quant else x)

    def activate(self, gate_up):  # noqa: ANN001
        gate, up = gate_up[..., 0::2], gate_up[..., 1::2]
        return _inkling_softcap(gate, self.gate_cap) * torch.sigmoid(gate) * _inkling_softcap(up, self.up_cap)

    def weighted_down(self, expert, act, weight):  # noqa: ANN001
        # The kernel multiplies by the routing weight inside the SiTU, rounds to bf16 and quantizes that.
        scaled = (act.float() * weight).to(torch.bfloat16)
        if self.emulate_activation_quant:
            scaled = self._fake_quant(scaled)
        return self.down(expert, scaled)


# --- writes: steering ``expert_act`` through the down projection -----------------------------------
#
# The fused kernel never exposes the activation, so a write cannot replace it. It does not need to:
# the down projection is linear, so changing slot ``(t, e)``'s activation by ``delta`` changes the
# block's routed output by exactly ``output_scale * w[t, e] * W2[e] @ delta``. A write is that
# correction, added to what the kernel returned, for the tokens routed to ``e`` and no others.
# Zero-ablating unit ``u`` of expert ``e`` is the same as zeroing column ``u`` of ``W2[e]``, which is
# what the GPU test checks it against.


class ExpertWrite:
    """One request's steering ops at ``expert_act`` on one block, over the flat ``n_experts * d_expert``
    neuron basis (:func:`flat_neuron_ids`).

    Each spec is an ordinary steering op (``additive``, ``orthogonal``, ``projection_cap``, the lens
    ops...) whose vector is that wide. Only the experts the vectors touch -- the *support* -- are
    rebuilt, so a one-unit ablation costs one expert's first GEMM on the tokens routed to it. The ops
    see a token's activation as the support's blocks laid side by side, zero where the token did not
    route; whatever they write into an expert the token did not route to is dropped, because that
    expert never ran.
    """

    def __init__(self, specs: list[dict], n_experts: int, d_expert: int, device: torch.device) -> None:
        from interp_engine.vllm_capture.steering import _make_steer_modifiers

        width = n_experts * d_expert
        vectors = []
        for spec in specs:
            v = torch.as_tensor(spec["vector"], dtype=torch.float32)
            if v.shape[-1] != width:  # before the reshape, which would raise its own, opaque error
                raise ValueError(
                    f"a steering vector at expert_act has {v.shape[-1]} values; this block's neuron basis is "
                    f"n_experts * d_expert = {n_experts} * {d_expert} = {width} (expert * d_expert + unit)"
                )
            v = v.reshape(-1, width)
            vectors.append(v.view(v.shape[0], n_experts, d_expert))
        touched = torch.zeros(n_experts, dtype=torch.bool)
        for v in vectors:
            touched |= v.abs().sum((0, 2)) > 0
        support = torch.nonzero(touched).flatten()
        if support.numel() == 0:
            support = torch.zeros(1, dtype=torch.long)  # an all-zero vector: one expert, a no-op write
        self.experts: list[int] = support.tolist()
        self.d_expert = d_expert
        restricted = [
            {**spec, "vector": v[:, support].reshape(v.shape[0], -1).squeeze(0).tolist()}
            for spec, v in zip(specs, vectors, strict=True)
        ]
        self.modify = _make_steer_modifiers(restricted, device, torch.float32)
        self._expert_ids = support.to(device)

    def slots(self, ids: torch.Tensor) -> torch.Tensor:
        """``[T, |S|]``: the slot each token routed support expert ``j`` into, or -1."""
        hit = ids.unsqueeze(-1) == self._expert_ids.to(ids.device)  # [T, k, S]
        slot = hit.int().argmax(1)
        return torch.where(hit.any(1), slot, torch.full_like(slot, -1))

    def support_acts(self, adapter: ExpertAdapter, x: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """``[T, |S| * d_expert]`` fp32: the support's activations, rebuilt from ``x`` for routed rows only."""
        T = x.shape[0]
        sub = torch.zeros(T, len(self.experts), self.d_expert, dtype=torch.float32, device=x.device)
        for j, e in enumerate(self.experts):
            rows = torch.nonzero(slots[:, j] >= 0).flatten()
            if rows.numel():
                sub[rows, j] = adapter.act(e, x[rows]).float()
        return sub.view(T, -1)

    def acts_from_decomposition(self, decomp: ExpertDecomposition, slots: torch.Tensor) -> torch.Tensor:
        """The same as :meth:`support_acts`, gathered from a capture's full rebuild instead."""
        T = slots.shape[0]
        safe = slots.clamp_min(0)
        sub = decomp.acts[torch.arange(T, device=slots.device).unsqueeze(-1), safe].float()  # [T, S, d]
        return (sub * (slots >= 0).unsqueeze(-1)).view(T, -1)

    def delta(self, sub: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """``[T, |S|, d_expert]``: the ops' change to each routed support activation (0 off-route)."""
        T = sub.shape[0]
        d = (torch.zeros_like(sub) + self.modify(sub)).view(T, len(self.experts), self.d_expert)
        return d * (slots >= 0).unsqueeze(-1)

    def correction(
        self, adapter: ExpertAdapter, delta: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """``[T, d_model]`` fp32 to add to the block's output: ``scale * w * W2[e] @ delta`` per routed slot."""
        T = delta.shape[0]
        out = torch.zeros(T, adapter.d_model, dtype=torch.float32, device=delta.device)
        for j, e in enumerate(self.experts):
            rows = torch.nonzero(slots[:, j] >= 0).flatten()
            if rows.numel():
                w = weights[rows, slots[rows, j]].float().unsqueeze(-1)
                out[rows] += adapter.down_delta(e, delta[rows, j] * w).float()
        return out * adapter.output_scale

    def apply(
        self,
        adapter: ExpertAdapter,
        ids: torch.Tensor,
        *,
        x: torch.Tensor | None = None,
        decomp: ExpertDecomposition | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(slots, delta)`` for rows routed by ``ids``: the support's activations are gathered from
        ``decomp`` where a capture already rebuilt them, and rebuilt from ``x`` otherwise."""
        slots = self.slots(ids)
        if decomp is not None and decomp.has_acts:
            sub = self.acts_from_decomposition(decomp, slots)
        else:
            if x is None:
                raise ValueError("an expert write needs the block's input or a decomposition with activations")
            sub = self.support_acts(adapter, x, slots)
        return slots, self.delta(sub, slots)

    def laid_onto(self, other: ExpertWrite, delta: torch.Tensor) -> torch.Tensor:
        """This write's ``delta`` (``[T, |S|, d_expert]``) on ``other``'s support: ``[T, |S_other|, d_expert]``,
        zero for the experts this write does not touch. Both writes index slots by the same routing."""
        out = delta.new_zeros(delta.shape[0], len(other.experts), self.d_expert)
        mine = {e: j for j, e in enumerate(self.experts)}
        for j, e in enumerate(other.experts):
            if e in mine:
                out[:, j] = delta[:, mine[e]]
        return out

    def add_to(self, acts: torch.Tensor, slots: torch.Tensor, delta: torch.Tensor) -> None:
        """Add ``delta`` into ``acts`` (``[T, top_k, d_expert]``, in place) at each routed support slot."""
        for j in range(slots.shape[1]):
            rows = torch.nonzero(slots[:, j] >= 0).flatten()
            acts[rows, slots[rows, j]] += delta[rows, j].to(acts.dtype)


# --- global writes: ``set_steering`` at ``expert_act`` ---------------------------------------------
#
# The single-request form of the write above (``worker_install_steering``): one :class:`ExpertWrite` per
# block and visit, applied to every row of every call until it is cleared. It is kept on the block, keyed
# by the visit, so the per-request paths at the same site read it rather than racing its hooks: a capture
# of ``expert_act`` reports the globally steered activation, and a per-request steer there reads that
# steered activation and adds its own change on top -- what two writes at any other point do, where the
# global hook runs first and the request's hook sees its output.

_GLOBAL_WRITES = "_ie_global_expert_writes"


def global_expert_write(block: Any, layer: int | None) -> ExpertWrite | None:
    """The global write ``set_steering`` installed at ``expert_act.{layer}`` on ``block``, or None."""
    writes = block.__dict__.get(_GLOBAL_WRITES)
    if not writes or layer is None:
        return None
    return writes.get(int(layer))


def globally_steered(block: Any, layer: int | None, adapter: ExpertAdapter, decomp: ExpertDecomposition):  # noqa: ANN201
    """``decomp`` with the global write at ``layer`` applied to its activations (the same object when none is)."""
    write = global_expert_write(block, layer)
    if write is None or not decomp.has_acts:
        return decomp
    with torch.no_grad():
        slots, delta = write.apply(adapter, decomp.indices, decomp=decomp)
        acts = decomp.acts.clone()
        write.add_to(acts, slots, delta)
    return decomp.with_acts(acts)


class _GlobalExpertWrite:
    """The handle :func:`install_global_expert_write` returns: removing it takes the hooks off and the
    write out of the block, so a capture after ``clear_steering`` reads the unsteered activation again."""

    def __init__(self, block: Any, layer: int, slot: str, handles: list) -> None:
        self.block, self.layer, self.slot, self.handles = block, layer, slot, handles

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []
        writes = self.block.__dict__.get(_GLOBAL_WRITES)
        if writes is not None:
            writes.pop(self.layer, None)
            if not writes:
                self.block.__dict__.pop(_GLOBAL_WRITES, None)
        self.block.__dict__.pop(self.slot, None)


def install_global_expert_write(model: Any, layer: int, specs: list[dict], device: torch.device) -> _GlobalExpertWrite:
    """Steer ``expert_act.{layer}`` on every row of every call, with ``specs`` applied in order.

    The arithmetic is the per-request write's (:class:`ExpertWrite`), so the ops, the flat neuron basis and
    the correction through the down projection are the same; what differs is only which rows it covers.
    Refuses a block the rebuild cannot serve here, rather than inside a forward.
    """
    from interp_engine.vllm_capture.loop import gate, layer_at

    L = layer_at(model, int(layer))
    block, kind = find_moe_block(L)
    adapter = require(block, kind, "expert_act")
    write = ExpertWrite(specs, adapter.n_experts, adapter.d_expert, device)
    writes = block.__dict__.setdefault(_GLOBAL_WRITES, {})
    if int(layer) in writes:
        raise ValueError(f"expert_act.{layer} already carries a global steer; clear it first")
    slot = f"_ie_global_expert_correction_{int(layer)}"

    def _pre(_m, args, kwargs):  # noqa: ANN001
        block.__dict__.pop(slot, None)
        x, logits = block_inputs(block, kind, args, kwargs)
        if x is None or x.numel() == 0:
            return
        x = x.reshape(-1, x.shape[-1])
        with torch.no_grad():
            weights, ids = adapter.route(x, logits)
            slots, delta = write.apply(adapter, ids, x=x)
            if adapter.adds_correction():
                block.__dict__[slot] = write.correction(adapter, delta, slots, weights)

    def _post(_m, _args, _kwargs, output):  # noqa: ANN001
        correction = block.__dict__.pop(slot, None)
        if correction is None:
            return None
        out = output[0] if isinstance(output, tuple) else output
        new = out + correction.reshape(out.shape).to(out.dtype)
        return (new, *output[1:]) if isinstance(output, tuple) else new

    handles = [
        block.register_forward_pre_hook(gate(L, _pre), with_kwargs=True),
        block.register_forward_hook(gate(L, _post), with_kwargs=True),
    ]
    writes[int(layer)] = write
    return _GlobalExpertWrite(block, int(layer), slot, handles)


# --- the decoded-weight cache (kept where it fits) ---------------------------------------------
#
# Decoding a quantized family's gate/up weights is a fixed cost per hooked call, paid again by every
# visit of a looped trunk's core layer, which shares one physical block (and so one adapter) across its
# passes. Keeping the decoded copy removes that cost at a memory price vLLM does not know about: it must
# come out of what the KV cache would otherwise take, so start the engine with a lower
# ``gpu_memory_utilization`` -- by :func:`weight_cache_bytes` per *physical* layer hooked.


def weight_cache_bytes(n_experts: int, d_expert: int, d_model: int, dtype_bytes: int = 2) -> int:
    """What the cache holds per physical MoE layer: every expert's ``w13`` in the model dtype.

    Inkling-2-Mini (128 experts, d_expert 1152, d_model 2304): 1.27 GiB.
    """
    return n_experts * 2 * d_expert * d_model * dtype_bytes


def worker_set_weight_cache(worker: object, enabled: bool | str) -> int:
    """Turn the cache on, off or back to ``"auto"`` in this worker; off frees every cached copy.
    Returns bytes freed."""
    mode = enabled if isinstance(enabled, str) else "on" if enabled else "off"
    expert_weights.set_weight_cache(mode)
    freed = 0
    if mode == "off":
        from interp_engine.vllm_capture._tree import _worker_model

        for module in _worker_model(worker).modules():
            adapter = module.__dict__.get("_ie_expert_adapter")
            weights = None if adapter is None else adapter.__dict__.get("_weights")
            if weights is not None:
                freed += weights.drop_cache()
        torch.cuda.empty_cache()
    return freed


# --- finding the block -----------------------------------------------------------------------------


def find_moe_block(layer: Any) -> tuple[Any, str]:
    """``(module, kind)`` for the MoE block of a decoder layer -- the module whose INPUT is the hidden
    state the routed experts consume. ``kind`` is ``"fused_moe"`` or ``"inkling2"``.

    For ``FusedMoE`` that is the ``MoERunner`` itself rather than the family's sparse-block wrapper,
    because the wrapper may add a shared expert or scale the input before handing it on, and the
    runner's ``forward(hidden_states, router_logits)`` carries both things the rebuild needs.
    """
    physical = getattr(layer, "physical", layer)  # a LoopVisit stands in for the layer
    for module in physical.modules():
        cls = type(module).__name__
        if cls == "Inkling2MoE":
            return module, "inkling2"
    from vllm.model_executor.layers.fused_moe.runner.moe_runner_interface import (  # pyright: ignore[reportMissingImports]
        MoERunnerInterface,
    )

    for module in physical.modules():
        if isinstance(module, MoERunnerInterface):
            return module, "fused_moe"
    raise ValueError(f"{type(physical).__name__} has no MoE block (no FusedMoE runner, no Inkling2MoE)")


def adapter_for(block: Any, kind: str) -> ExpertAdapter:
    cached = getattr(block, "_ie_expert_adapter", None)
    if cached is not None:
        return cached
    adapter: ExpertAdapter = Inkling2Adapter(block) if kind == "inkling2" else FusedMoEAdapter(block)
    block._ie_expert_adapter = adapter  # type: ignore[attr-defined]
    return adapter


def require(block: Any, kind: str, point: str) -> ExpertAdapter:
    """The block's adapter, refusing ``point`` if this block cannot serve it.

    The routing points need only the router; ``expert_act``, ``expert_gate`` and ``expert_up`` also need
    weights the rebuild can read (:meth:`ExpertAdapter.act_refusal`). Called wherever a point is resolved
    or registered, so the refusal reaches the caller rather than surfacing inside a forward.
    """
    adapter = adapter_for(block, kind)
    if point in EXPERT_WEIGHT_POINTS and (why := adapter.act_refusal()) is not None:
        raise NotImplementedError(why)
    return adapter


def _is_transformers_runner(block: Any) -> bool:
    try:
        from vllm.model_executor.models.transformers.moe import (  # pyright: ignore[reportMissingImports]
            TransformersMoERunner,
        )
    except ImportError:  # pragma: no cover - vLLM without the Transformers backend
        return False
    return isinstance(block, TransformersMoERunner)


def block_inputs(block: Any, kind: str, args: tuple, kwargs: dict) -> tuple[Any, Any]:
    """``(hidden_states, router_logits)`` from a call of the block found by :func:`find_moe_block`."""
    if kind == "inkling2":
        x = kwargs.get("x", args[0] if args else None)
        return x, None
    x = kwargs.get("hidden_states", args[0] if args else None)
    if _is_transformers_runner(block):
        # forward(hidden_states, topk_ids, topk_weights): the HF gate already chose.
        ids = kwargs.get("topk_ids", args[1] if len(args) > 1 else None)
        weights = kwargs.get("topk_weights", args[2] if len(args) > 2 else None)
        return x, (ids, weights)
    logits = kwargs.get("router_logits", args[1] if len(args) > 1 else None)
    return x, logits


def decompose_call(
    block: Any, kind: str, args: tuple, kwargs: dict, *, acts: bool = True, pre: bool = False
) -> ExpertDecomposition:
    adapter = adapter_for(block, kind)
    x, logits = block_inputs(block, kind, args, kwargs)
    with torch.no_grad():
        return adapter.decompose(x, logits, acts=acts, pre=pre)


def cached_decompose(
    block: Any, kind: str, args: tuple, kwargs: dict, forward_id: int, *, acts: bool = True, pre: bool = False
) -> ExpertDecomposition:
    """:func:`decompose_call`, once per call of the block however many expert points hook it.

    The expert points are separate hook sites (each refcounted by its own address), so a request for all
    three runs three pre-hooks on the same call. Keyed by the forward and by the input tensor itself
    (pointer, shape, and version outside inference mode) and the running visit, which tells apart the passes of a looped trunk's
    core layer.
    """
    key = call_key(block, kind, args, kwargs, forward_id)
    hit = cached_decomposition(block, key)
    if hit is not None and (hit.has_acts or not acts) and (hit.has_pre or not pre):
        return hit
    adapter = adapter_for(block, kind)
    x, logits = block_inputs(block, kind, args, kwargs)
    with torch.no_grad():
        decomp = adapter.decompose(x, logits, acts=acts, pre=pre, routing=hit)
    block.__dict__["_ie_expert_cache"] = (key, decomp)
    return decomp


class _PreWanted:
    """A hook handle's companion: while it is installed, every rebuild at ``block`` keeps gate and up."""

    def __init__(self, block: Any) -> None:
        self.block = block
        block.__dict__["_ie_pre_wanted"] = block.__dict__.get("_ie_pre_wanted", 0) + 1

    def remove(self) -> None:
        if self.block is not None:
            self.block.__dict__["_ie_pre_wanted"] -= 1
            self.block = None


def want_pre(block: Any) -> _PreWanted:
    """Mark ``block`` as having an ``expert_gate`` / ``expert_up`` capture installed, until the returned
    handle is removed, so the one rebuild a forward shares keeps the pre-activations rather than
    ``expert_act``'s hook building it without them and the gate's hook running the GEMM again."""
    return _PreWanted(block)


def pre_wanted(block: Any) -> bool:
    return block.__dict__.get("_ie_pre_wanted", 0) > 0


def call_key(block: Any, kind: str, args: tuple, kwargs: dict, forward_id: int) -> tuple:
    """What identifies one call of ``block``: see :func:`cached_decompose`."""
    from interp_engine.vllm_capture.loop import current_visit

    x, _ = block_inputs(block, kind, args, kwargs)
    # The visit is in the key as well because the allocator may hand a later pass the very buffer an
    # earlier one freed, at the same pointer and version.
    # vLLM runs the model under ``torch.inference_mode``, whose tensors carry no version counter.
    version = None if x.is_inference() else x._version
    return (forward_id, current_visit(), x.data_ptr(), tuple(x.shape), version)


def cached_decomposition(block: Any, key: tuple) -> ExpertDecomposition | None:
    """The decomposition capture already built for the call ``key`` names, or None."""
    hit = block.__dict__.get("_ie_expert_cache")
    return hit[1] if hit is not None and hit[0] == key else None


def make_expert_pre_hook(block: Any, kind: str, sink: Any) -> Any:
    """A ``with_kwargs`` forward pre-hook that hands each forward's decomposition to ``sink``.

    Capture-only: it returns ``None`` so the block runs on exactly what it was given.
    """

    def _pre(_m, args, kwargs):  # noqa: ANN001
        sink(decompose_call(block, kind, args, kwargs))

    return _pre


def worker_expert_shape(worker: object, layer: int) -> tuple[int, int]:
    """``(n_experts, d_expert)`` of the MoE block at ``layer`` (a visit, on a looped trunk)."""
    from interp_engine.vllm_capture._tree import _worker_model
    from interp_engine.vllm_capture.loop import layer_at

    adapter = adapter_for(*find_moe_block(layer_at(_worker_model(worker), int(layer))))
    return int(adapter.n_experts), int(adapter.d_expert)


# --- a worker-side probe, for validation and benchmarks --------------------------------------------
#
# Independent of the per-request demux on purpose: it keeps every forward's decomposition AND the
# block's own output, which the closure check needs and a capture never would. Reached through
# `collective_rpc` (as a function, so VLLM_ALLOW_INSECURE_SERIALIZATION=1).


def worker_expert_probe_install(worker: object, layers: list[int], keep_output: bool = True) -> list[str]:
    """Install the expert rebuild on ``layers`` (visits, on a looped trunk). Returns the block kinds."""
    from interp_engine.vllm_capture._tree import _worker_model
    from interp_engine.vllm_capture.loop import gate, layer_at

    model = _worker_model(worker)
    state = worker.__dict__.setdefault("_ie_expert_probe", {"handles": [], "records": {}, "calls": {}})
    kinds = []
    for index in layers:
        L = layer_at(model, index)
        block, kind = find_moe_block(L)
        require(block, kind, "expert_act")  # refuse an unsupported block now, not mid-forward
        records = state["records"].setdefault(index, [])

        def _sink(decomp: ExpertDecomposition, records: list = records, index: int = index) -> None:
            state["calls"][index] = state["calls"].get(index, 0) + 1
            if not keep_output:  # timing only: hold one call's tensors, not every call's
                records.clear()
            records.append({"decomp": decomp})

        def _in(_m, args, kwargs, records: list = records, block=block, kind=kind) -> None:  # noqa: ANN001
            x, logits = block_inputs(block, kind, args, kwargs)
            records[-1]["x"] = x.detach().reshape(-1, x.shape[-1]).clone()
            if isinstance(logits, torch.Tensor):
                records[-1]["logits"] = logits.detach().clone()

        def _out(_m, _a, _k, output, records: list = records) -> None:  # noqa: ANN001
            if records and "out" not in records[-1]:
                out = output[0] if isinstance(output, tuple) else output
                records[-1]["out"] = None if out is None else out.detach().clone()

        state["handles"].append(
            block.register_forward_pre_hook(gate(L, make_expert_pre_hook(block, kind, _sink)), with_kwargs=True)
        )
        if keep_output:
            state["handles"].append(block.register_forward_pre_hook(gate(L, _in), with_kwargs=True))
            state["handles"].append(block.register_forward_hook(gate(L, _out), with_kwargs=True))
        kinds.append(kind)
    return kinds


def worker_set_sorted_path(worker: object, enabled: bool) -> None:
    """Benchmarks only: take (or stop taking) :func:`_sorted` on large calls, to time it against the loop."""
    _SORTED_ENABLED[0] = bool(enabled)


def worker_set_fused_activation(worker: object, enabled: bool) -> None:
    """Benchmarks only: compile the activation into one kernel (the default), or run it op by op."""
    from interp_engine.vllm_capture._tree import _worker_model

    _FUSED_ACT[0] = bool(enabled)
    for module in _worker_model(worker).modules():
        adapter = module.__dict__.get("_ie_expert_adapter")
        if adapter is not None:
            adapter.__dict__.pop("_activate_fused", None)


def worker_expert_probe_calls(worker: object) -> dict[int, int]:
    """How many block calls the probe has rebuilt, per layer -- proof a timing run hooked anything."""
    state = worker.__dict__.get("_ie_expert_probe")
    return dict(state["calls"]) if state is not None else {}


def worker_expert_probe_collect(worker: object, path: str, closure: bool = True, emulate_quant: bool = False) -> dict:
    """Save every record to ``path`` (CPU tensors) and return closure stats per layer; clears state."""
    state = worker.__dict__.get("_ie_expert_probe")
    if state is None:
        return {}
    from interp_engine.vllm_capture._tree import _worker_model
    from interp_engine.vllm_capture.loop import layer_at

    model = _worker_model(worker)
    stats: dict = {}
    dump: dict = {}
    for index, records in state["records"].items():
        block, kind = find_moe_block(layer_at(model, index))
        adapter = adapter_for(block, kind)
        layer_stats = []
        for rec in records:
            d = rec["decomp"]
            if closure and rec.get("out") is not None:
                stats_one = closure_error(adapter, d, rec["out"])
                if emulate_quant and isinstance(adapter, Inkling2Adapter) and rec.get("x") is not None:
                    # Re-run the rebuild with the kernels' activation rounding, on the same input.
                    adapter.emulate_activation_quant = True
                    try:
                        emulated = adapter.decompose(rec["x"])
                        stats_one = {
                            "bf16_input": stats_one,
                            "kernel_rounding": closure_error(adapter, emulated, rec["out"]),
                        }
                    finally:
                        adapter.emulate_activation_quant = False
                layer_stats.append(stats_one)
        stats[index] = layer_stats
        dump[index] = [
            {
                "indices": r["decomp"].indices.cpu(),
                "weights": r["decomp"].weights.cpu(),
                "acts": r["decomp"].acts.cpu(),
                "out": None if r.get("out") is None else r["out"].cpu(),
                "x": None if r.get("x") is None else r["x"].cpu(),
            }
            for r in records
        ]
    torch.save(dump, path)
    for h in state["handles"]:
        h.remove()
    worker.__dict__.pop("_ie_expert_probe", None)
    return stats


def _cuda_ms(fn: Any, n_iter: int) -> float:
    """Median time of ``fn()`` on the current stream, in ms, after one warm call."""
    fn()
    times = []
    for _ in range(n_iter):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def profile_rebuild(adapter: ExpertAdapter, x: torch.Tensor, logits: Any, n_iter: int = 5) -> dict:
    """The rebuild of one call split into stages, each timed alone on ``x`` (ms, median of ``n_iter``).

    ``rebuild_total_ms`` is the call as capture runs it; the rest are its pieces measured separately:
    routing, weight decoding (quantized checkpoints), gathering each expert's rows, the first GEMMs on weights
    already in bf16, the activation, the sort and the scatter into the output, the fp32 zero-fill, the
    cast to the model dtype, and the copy to the host at fp32 and at bf16. Plus a torch.profiler table
    of the whole call's top kernels.
    """
    from torch.profiler import ProfilerActivity, profile

    weights, ids = adapter.route(x, logits)
    T, k = ids.shape
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    experts_c, counts = torch.unique_consecutive(flat[order], return_counts=True)
    groups, start = [], 0
    for e, c in zip(experts_c.tolist(), counts.tolist(), strict=True):
        if e >= 0:
            groups.append((e, order[start : start + c]))
        start += c
    quantized = adapter.weights.quantized

    def w13(e: int) -> torch.Tensor:
        return adapter.weights.w13(e)

    stages: dict = {"tokens": T, "top_k": k, "experts_used": len(groups)}
    stages["route_ms"] = _cuda_ms(lambda: adapter.route(x, logits), n_iter)
    stages["rebuild_total_ms"] = _cuda_ms(lambda: adapter.decompose(x, logits), n_iter)
    # A dashboard's targeted read: three neurons, on the three most-routed experts.
    busiest = torch.bincount(flat[flat >= 0], minlength=adapter.n_experts).argsort(descending=True)[:3].tolist()
    picks = {e: [j * 7 % adapter.d_expert] for j, e in enumerate(busiest)}
    stages["select_3_neurons_ms"] = _cuda_ms(lambda: adapter.select_acts(x, ids, picks), n_iter)
    if quantized:
        stages["dequant_ms"] = _cuda_ms(lambda: [w13(e) for e, _ in groups], n_iter)
    bank = {e: w13(e) for e, _ in groups}
    stages["gather_rows_ms"] = _cuda_ms(lambda: [x[rows // k] for _, rows in groups], n_iter)
    xs = {e: x[rows // k] for e, rows in groups}
    stages["gemm_ms"] = _cuda_ms(lambda: [torch.nn.functional.linear(xs[e], bank[e]) for e in xs], n_iter)
    gu = {e: torch.nn.functional.linear(xs[e], bank[e]).float() for e in xs}
    stages["activation_ms"] = _cuda_ms(lambda: [adapter.activate(gu[e]) for e in gu], n_iter)
    acts = {e: adapter.activate(gu[e]) for e in gu}
    buf = torch.zeros(T * k, adapter.d_expert, dtype=torch.float32, device=x.device)

    def _scatter() -> None:
        for e, rows in groups:
            buf[rows] = acts[e]

    stages["scatter_ms"] = _cuda_ms(_scatter, n_iter)
    stages["sort_ms"] = _cuda_ms(
        lambda: torch.unique_consecutive(flat[torch.argsort(flat, stable=True)], return_counts=True), n_iter
    )
    stages["zeros_fp32_ms"] = _cuda_ms(lambda: torch.zeros_like(buf), n_iter)
    stages["cast_to_model_dtype_ms"] = _cuda_ms(lambda: buf.to(x.dtype), n_iter)
    stages["d2h_fp32_ms"] = _cuda_ms(lambda: buf.cpu(), n_iter)
    stages["d2h_bf16_ms"] = _cuda_ms(lambda: buf.to(torch.bfloat16).cpu(), n_iter)
    stages["acts_mib_bf16"] = T * k * adapter.d_expert * 2 / 2**20
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        adapter.decompose(x, logits)
        torch.cuda.synchronize()
    stages["profiler_top"] = prof.key_averages().table(
        sort_by="cuda_time_total", row_limit=12, max_name_column_width=60
    )
    return stages


def worker_expert_profile(worker: object, n_iter: int = 5) -> dict:
    """:func:`profile_rebuild` on each probed layer's first recorded input; clears the probe.

    Run after :func:`worker_expert_probe_install` (``keep_output=True``) and one forward.
    """
    state = worker.__dict__.get("_ie_expert_probe")
    if state is None:
        return {}
    from interp_engine.vllm_capture._tree import _worker_model
    from interp_engine.vllm_capture.loop import layer_at

    model = _worker_model(worker)
    out: dict = {}
    for index, records in state["records"].items():
        rec = next((r for r in records if r.get("x") is not None), None)
        if rec is None:
            continue
        block, kind = find_moe_block(layer_at(model, index))
        with torch.no_grad():
            out[int(index)] = profile_rebuild(adapter_for(block, kind), rec["x"], rec.get("logits"), n_iter)
        torch.cuda.empty_cache()
    for h in state["handles"]:
        h.remove()
    worker.__dict__.pop("_ie_expert_probe", None)
    return out
