"""Inkling 2 through vLLM: the looped trunk and its NVFP4 / MXFP8 experts.

Inkling 2 is the one family here whose trunk runs part of its stack more than once (48 visits over 24
physical layers) and whose experts are NVFP4 / MXFP8 read from the checkpoint file. These check:

- the expert rebuild closes against the fused kernel's own output at a prelude, three passes of one
  core layer, and the coda;
- ablating one expert neuron at a visit moves exactly the tokens routed to its expert, at that visit;
- `vllm-static` reads the same rows as the hooked engine, visit by visit, under vLLM's own graphs:
  bit for bit on a prompt (against a hooked step padded to the same row count, since Inkling's
  prefill is not batch-invariant), and on decode steps, for `resid_post` and the expert points;
- `expert_gate` / `expert_up` are the two halves `expert_act` is made of (SiTU), and the gate is open
  (> 0) exactly where the activation is positive.

Each runs on two checkpoints. ``tiny`` is built by :mod:`tiny_inkling` (the real config, tokenizer
and expert formats, every width shrunk, random weights; ~325 MB written locally), so it runs in the
GPU CI job on an L4. ``Inkling-2-Mini`` is the real 18.2 GiB checkpoint, marked ``xl``:

    pytest tests/test_inkling_gpu.py -m xl -v -s

Both run on Ada (L4), Hopper and Blackwell. On Ada and Hopper vLLM's Humming kernels keep the
activations in bf16, so the rebuild matches the kernel to bf16 rounding. On Blackwell (SM100 /
SM120) the kernels quantize the activations too (NVFP4, MXFP8 on the last layer), which the bf16
rebuild does not; there the check is that emulating that rounding explains the gap.

Agreement with transformers is the validator's job (`validator/comparison/sweep_models.json` lists
the real checkpoint): its eager reference dequantizes the experts to about 53 GB of bf16.
"""

from __future__ import annotations

import gc
import warnings

import pytest
import torch
from harness import require_vllm

require_vllm()

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="the vLLM backend initializes on CUDA"),
    pytest.mark.skipif(
        torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 9),
        reason="vLLM's Inkling 2 kernels need Ada (SM89) or newer",
    ),
]

REAL = "thinkingmachines/Inkling-2-Mini"
PROMPT = (
    "The lighthouse keeper climbed the stairs at dusk, lit the lamp, and wrote in the log that the sea "
    "had been calm all day, though a strange signal had come in from the north just after noon."
)
# Visit 0 is in the prelude, 6 / 18 / 30 are physical layer 6 on its three passes through the looped
# core, and 47 is the coda's last layer (physical 23, the one MXFP8 layer).
VISITS = [0, 6, 18, 30, 47]


def _blackwell() -> bool:
    return torch.cuda.get_device_capability()[0] in (10, 12)


@pytest.fixture(scope="module", params=["tiny", pytest.param("real", marks=pytest.mark.xl)])
def checkpoint(request, tmp_path_factory) -> tuple[str, dict]:  # noqa: ANN001
    """``(path or repo id, load_model kwargs)``."""
    if request.param == "tiny":
        from tiny_inkling import write_tiny_inkling

        path = write_tiny_inkling(str(tmp_path_factory.mktemp("tiny_inkling")))
        return path, {"max_model_len": 512, "gpu_memory_utilization": 0.3}
    # 18.2 GiB of weights: on a 24 GB card (an L4) the KV cache gets what is left of nearly all of it.
    if torch.cuda.get_device_properties(0).total_memory < 40 * 2**30:
        return REAL, {"max_model_len": 512, "gpu_memory_utilization": 0.97}
    return REAL, {"max_model_len": 1024, "gpu_memory_utilization": 0.6}


def _free(model) -> None:  # noqa: ANN001
    model.shutdown()
    gc.collect()
    torch.cuda.empty_cache()


def _hooked(checkpoint):  # noqa: ANN001, ANN202
    from interp_engine import load_model
    from interp_engine.sync import sync_model

    path, kw = checkpoint
    if path != REAL:
        return sync_model(load_model(path, backend="vllm", enforce_eager=True, **kw))
    try:
        return sync_model(load_model(path, backend="vllm", enforce_eager=True, **kw))
    except Exception as exc:  # noqa: BLE001 - the real weights / VRAM may be unavailable
        pytest.skip(f"{REAL} did not load: {type(exc).__name__}: {str(exc)[:200]}")


# Off the padded step, the hooked and static prefill round differently by up to this much (Inkling's
# prefill is not batch-invariant, vllm-project/vllm#75497): 3.5-10.4% on ``resid_post`` on the tiny
# checkpoint on an RTX 5090, most at the coda.
LOOSE = 1e-1
LOOSE_CODA = 1.5e-1


def _loose(address) -> float:  # noqa: ANN001
    return LOOSE_CODA if address.layer == 47 else LOOSE


def _padded_reference(model, tokens, filler, points, filler_points, steer=None, tries=10):  # noqa: ANN001, ANN202
    """The hooked engine's rows for ``tokens`` with ``filler`` in the same step: ``(rows, padded, alone)``.

    The filler fills the step to a captured row count, the count static runs the prompt at, so the
    two engines see the same GEMM shapes and agree bit for bit. Whether the filler shares the step
    is the scheduler's call, so this retries until the prompt's ``resid_post`` rows differ from a
    run of the prompt alone, the sign that it did. The filler carries the same steer: a steered and
    an unsteered request may not share a step. ``padded`` is False when no try did (or the two row
    counts round alike); ``alone`` is the prompt run by itself.
    """
    import asyncio

    inner = model.model

    def cpu(rows: dict) -> dict:
        return {a: t.float().cpu() for a, t in rows.items()}

    async def solo() -> dict:
        return await inner.capture(tokens, points, steering_spec=steer)

    async def shared() -> dict:
        ours, _ = await asyncio.gather(
            inner.capture(tokens, points, steering_spec=steer),
            inner.capture(filler, filler_points, steering_spec=steer),
        )
        return ours

    alone = cpu(model.runner.run(solo(), what="solo capture"))
    rows = alone
    for _ in range(tries):
        rows = cpu(model.runner.run(shared(), what="padded capture"))
        if any(not torch.equal(rows[a], alone[a]) for a in points if a.name == "resid_post"):
            return rows, True, alone
    warnings.warn(
        f"the filler never shared the prompt's step in {tries} tries: comparing within the batch non-invariance",
        stacklevel=2,
    )
    return rows, False, alone


def test_the_expert_rebuild_closes_against_the_kernel_at_every_kind_of_visit(checkpoint, monkeypatch) -> None:  # noqa: ANN001
    """Rebuilt acts -> down projection -> routing weights, against the fused kernel's routed output.

    On Ada / Hopper the kernel computes in bf16 like the rebuild, so they agree to bf16 rounding. On
    Blackwell it quantizes its activations, which leaves 3-10% against the bf16 rebuild; emulating that
    rounding must take most of it away, or the remainder is the rebuild's own error.
    """
    import os
    import tempfile

    from interp_engine.address import Address
    from interp_engine.vllm_capture import moe_experts as me

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    emulate = _blackwell()
    model = _hooked(checkpoint)
    try:
        tokens = list(model.tokenizer(PROMPT)["input_ids"])
        model.capture(tokens, [Address("resid_post", 0)])  # the engine starts on first use
        rpc = model._model.engine.collective_rpc
        model._runner.run(rpc(me.worker_expert_probe_install, args=(VISITS,)), what="probe")
        model.capture(tokens, [Address("resid_post", 0)])
        dump = os.path.join(tempfile.gettempdir(), f"inkling_probe_{os.getpid()}.pt")
        stats = model._runner.run(rpc(me.worker_expert_probe_collect, args=(dump, True, emulate)), what="closure")[0]
    finally:
        _free(model)
    assert sorted(int(k) for k in stats) == VISITS, stats.keys()
    for visit, records in stats.items():
        for rec in records:
            if not emulate:
                assert rec["cos"] > 0.9995 and rec["rel_fro"] < 0.03, f"visit {visit}: {rec}"
                continue
            plain, emulated = rec["bf16_input"], rec["kernel_rounding"]
            # Random tiny weights round worse than trained ones (0.15 at visit 0 against 0.07-0.10).
            cos, rel = (0.99, 0.13) if checkpoint[0] == REAL else (0.98, 0.25)
            assert plain["cos"] > cos and plain["rel_fro"] < rel, f"visit {visit}: {plain}"
            assert emulated["rel_fro"] < 0.05, f"visit {visit}: {emulated}"
            assert emulated["rel_fro"] < 0.5 * plain["rel_fro"], f"visit {visit}: the rounding does not explain it"


def test_ablating_an_expert_neuron_moves_only_the_tokens_routed_to_its_expert(checkpoint) -> None:  # noqa: ANN001
    """At visit 30 (layer 6, third pass) the steer is added to the block's output. The visit's own
    residual moves at every token routed to the neuron's expert and at none before the first of them
    (Inkling's short convolutions carry a change forward a few positions, never back). The earlier
    passes of the same physical layer (visits 6 and 18) ran before it and do not move at all."""
    from interp_engine.address import Address
    from interp_engine.expert_neurons import capture_experts, expert_neuron_steering, expert_shape

    visit = 30
    model = _hooked(checkpoint)
    try:
        tokens = list(model.tokenizer(PROMPT)["input_ids"])
        shape = expert_shape(model, visit)
        decomp = capture_experts(model, tokens, [visit])[visit]
        indices = decomp.indices.cpu()
        # Of the experts at least two tokens went to, the one whose first token comes latest, so there
        # are positions before it that must not move.
        counts = torch.bincount(indices.flatten(), minlength=shape[0])
        first = {e: int((indices == e).any(-1).nonzero()[0]) for e in range(shape[0]) if counts[e] >= 2}
        expert = max(first, key=first.get)
        routed = (indices == expert).any(-1)
        unit = int(decomp.acts.cpu()[indices == expert].float().abs().sum(0).argmax())
        points = [Address("resid_post", v) for v in (6, 18, visit, 47)]
        base = {a: t.float().cpu() for a, t in model.capture(tokens, points).items()}
        spec = expert_neuron_steering(visit, expert, unit, shape, scale=0.0)
        steered = {a: t.float().cpu() for a, t in model.capture(tokens, points, steering_spec=spec).items()}
    finally:
        _free(model)

    for v in (6, 18):
        a = Address("resid_post", v)
        rel = ((steered[a] - base[a]).norm() / base[a].norm()).item()
        assert rel < 1e-5, f"visit {v} ran before the steer and still moved ({rel:.2e})"
    here = Address("resid_post", visit)
    rows = base[here].reshape(len(tokens), -1)
    moved = (steered[here].reshape(len(tokens), -1) - rows).norm(dim=-1) / rows.norm(dim=-1)
    start = first[expert]
    assert start > 0, "every candidate expert routes the first token; the test proves nothing about order"
    assert bool((moved[:start] < 1e-5).all()), f"a token before the expert's first moved: {moved[:start]}"
    assert bool((moved[routed] > 1e-4).all()), f"a token routed to the expert did not move: {moved[routed]}"
    later = Address("resid_post", 47)
    assert (steered[later] - base[later]).norm() > 0, "the ablation did not reach the coda"


#: CUDA-graph sizes for the static engine: a decode step (one row) replays the size-1 graph unpadded,
#: and the prompt's prefill pads to the next size up, which the hooked run then fills with a second
#: prompt.
GRAPH_SIZES = [1, 2, 4, 8, 64]


def test_vllm_static_reads_the_hooked_rows_visit_by_visit(checkpoint) -> None:  # noqa: ANN001
    """Hooked first, then static (two engines cannot share the process: static sets
    ``VLLM_USE_BREAKABLE_CUDAGRAPH`` process-wide).

    Static keeps vLLM's graphs on Inkling, so its prefill runs padded to a captured row count, and
    Inkling's prefill is not batch-invariant (vllm-project/vllm#75497): some GEMMs round differently
    with the row count. The hooked reference therefore runs the prompt with a second, filler prompt in
    the same step, filling it to the same row count, as the vLLM maintainers did. Then:

    - ``resid_post`` and every expert point (indices, act, gate, up) match the hooked engine on the
      prompt, within the batch non-invariance: usually bit for bit, but whether the filler shares
      the prompt's step is the scheduler's call, so a run can come out unpadded on one side and
      round differently (3.5-8.5% on ``resid_post`` at the last visit, measured on the real
      checkpoint). Routing must agree on nearly every token, and each read within 10%;
    - a generation's ``resid_post`` and expert points match the hooked engine's on each decode step
      (one row, which the size-1 graph replays unpadded).
    """

    from interp_engine import load_model
    from interp_engine.address import Address
    from interp_engine.sync import sync_model

    path, kw = checkpoint
    visits = [6, 18, 47]
    resid = [Address("resid_post", v) for v in visits]
    expert = [Address(n, v) for v in visits for n in ("expert_indices", "expert_act", "expert_gate", "expert_up")]
    points = resid + expert
    model = _hooked(checkpoint)
    tokens = list(model.tokenizer(PROMPT)["input_ids"])
    pad_to = min(size for size in GRAPH_SIZES if size >= len(tokens))
    assert pad_to > len(tokens), "the prompt must leave room for a filler in its padded step"
    filler = list(reversed(tokens))[: pad_to - len(tokens)]

    def cpu(rows: dict) -> dict:
        return {a: t.float().cpu() for a, t in rows.items()}

    try:
        prefill, padded, alone = _padded_reference(model, tokens, filler, points, resid[:1])
        _, rows = model.capture_generation(tokens, points, max_tokens=4, temperature=0.0)
        hooked = (prefill, cpu(rows))
    finally:
        _free(model)

    if path == REAL and torch.cuda.get_device_properties(0).total_memory < 40 * 2**30:
        # Inkling is multimodal, so vLLM will not start below 8192 batched tokens
        # (`facts.min_batched_tokens`), and 8192-row static buffers do not fit the static budget beside
        # 18 GiB of weights on a 24 GB card. The tiny checkpoint covers the same path there.
        pytest.skip("the real checkpoint leaves no room for static buffers on a card under 40 GB")
    model = sync_model(
        load_model(
            path,
            backend="vllm-static",
            static_points=points,
            static_writes=[],
            extra_vllm_kwargs={"compilation_config": {"cudagraph_capture_sizes": GRAPH_SIZES}},
            **kw,
        )
    )
    try:
        _, rows = model.capture_generation(tokens, points, max_tokens=4, temperature=0.0)
        static = (cpu(model.capture(tokens, points)), cpu(rows))
    finally:
        _free(model)

    for a in points:
        h, s = hooked[0][a], static[0][a].reshape(hooked[0][a].shape)
        if padded:
            assert torch.equal(h, s), f"{a} prefill: static differs from the padded hooked step"
            continue
        if torch.equal(h, s):
            continue
        if a.name == "expert_indices":
            # The routed set per token: a near-tie between two experts may flip with the rounding.
            same = (h.sort(-1).values == s.sort(-1).values).all(-1).float().mean().item()
            assert same >= 0.9, f"{a} prefill: routing agrees on only {same:.0%} of tokens"
            continue
        rel = ((h - s).norm() / h.norm()).item()
        assert rel < _loose(a), f"{a} prefill: static differs from the unpadded hooked step by {rel:.2e}"
    # A generation's capture is one forward over the prompt and the generated tokens, which the hooked
    # engine runs at its own row count and static at a captured one: the gap of the prompt run alone
    # on the hooked engine against static's prefill, which this holds it to.
    for a in points:
        h, s = hooked[1][a], static[1][a].reshape(hooked[1][a].shape)
        if a.name == "expert_indices":
            # Near-ties flip with the rounding more often over the longer generation forward: held to
            # how well routing agrees on the prompt alone, less a margin.
            same = (h.sort(-1).values == s.sort(-1).values).all(-1).float().mean().item()
            ref = alone[a]
            alike = (
                (ref.sort(-1).values == static[0][a].reshape(ref.shape).sort(-1).values).all(-1).float().mean().item()
            )
            assert same >= alike - 0.2, (
                f"{a} generation: routing agrees on only {same:.0%} of tokens, against {alike:.0%} on the prompt alone"
            )
            continue
        rel = ((h - s).norm() / h.norm()).item()
        floor = ((alone[a] - static[0][a].reshape(alone[a].shape)).norm() / alone[a].norm()).item()
        assert rel <= max(_loose(a), 1.5 * floor + 1e-2), (
            f"{a} generation: static differs from hooked by {rel:.2e}, against {floor:.2e} on the prompt alone"
        )
    same_layer = [hooked[0][Address("resid_post", v)] for v in (6, 18)]
    assert not torch.allclose(*same_layer), "two passes of one physical layer read the same rows"


def test_vllm_static_steers_an_expert_neuron_as_the_hooked_engine_does(checkpoint) -> None:  # noqa: ANN001
    """A static ``expert_act`` write is the hooked engine's write, under graphs.

    One neuron of the busiest expert at visit 30 (layer 6, third pass) is ablated, and then pushed up,
    on the hooked engine and on a static one that declares ``expert_act.30`` as a write. As in
    :func:`test_vllm_static_reads_the_hooked_rows_visit_by_visit`, the prompt shares its step with an
    unsteered filler prompt that pads it to a captured row count, which also makes the write a
    per-request one: the filler's rows must come out exactly as they do with no steer at all.

    - on the prompt, the steered ``resid_post`` (at the visit and at the coda) and the steered
      ``expert_act`` read match the hooked engine's;
    - over four greedy decode steps, the steered generation matches the hooked one;
    - the steer moved something, and the filler did not move.
    """
    import asyncio

    from interp_engine import load_model
    from interp_engine.address import Address
    from interp_engine.expert_neurons import capture_experts, expert_neuron_steering, expert_shape
    from interp_engine.sync import sync_model

    path, kw = checkpoint
    visit = 30
    points = [Address("resid_post", visit), Address("resid_post", 47), Address("expert_act", visit)]
    resid = points[:2]
    model = _hooked(checkpoint)
    tokens = list(model.tokenizer(PROMPT)["input_ids"])
    pad_to = min(size for size in GRAPH_SIZES if size >= len(tokens))
    assert pad_to > len(tokens), "the prompt must leave room for a filler in its padded step"
    filler = list(reversed(tokens))[: pad_to - len(tokens)]

    def cpu(rows: dict) -> dict:
        return {a: t.float().cpu() for a, t in rows.items()}

    def run_all(m) -> dict:  # noqa: ANN001
        async def padded(steer) -> tuple[dict, dict]:  # noqa: ANN001
            inner = m.model
            ours, theirs = await asyncio.gather(
                inner.capture(tokens, points, steering_spec=steer), inner.capture(filler, resid)
            )
            return cpu(ours), cpu(theirs)

        out = {}
        for name, steer in specs.items():
            prompt, filler_rows = m.runner.run(padded(steer), what=f"padded capture ({name})")
            ids, rows = m.capture_generation(tokens, resid, max_tokens=4, temperature=0.0, steering_spec=steer)
            out[name] = (prompt, filler_rows, cpu(rows), ids)
        return out

    try:
        shape = expert_shape(model, visit)
        decomp = capture_experts(model, tokens, [visit])[visit]
        indices = decomp.indices.cpu()
        expert = int(torch.bincount(indices.flatten(), minlength=shape[0]).argmax())
        unit = int(decomp.acts.cpu()[indices == expert].float().abs().sum(0).argmax())
        top = float(decomp.acts.cpu()[indices == expert][:, unit].abs().max())
        specs = {
            "base": None,
            "ablate": expert_neuron_steering(visit, expert, unit, shape, scale=0.0),
            "add": expert_neuron_steering(visit, expert, unit, shape, add=4.0 * max(top, 1.0)),
        }
        hooked = {}
        for name, steer in specs.items():
            prompt, padded, alone = _padded_reference(model, tokens, filler, points, resid, steer=steer)
            ids, rows = model.capture_generation(tokens, resid, max_tokens=4, temperature=0.0, steering_spec=steer)
            hooked[name] = (prompt, padded, alone, cpu(rows), ids)
    finally:
        _free(model)

    if path == REAL and torch.cuda.get_device_properties(0).total_memory < 40 * 2**30:
        pytest.skip("the real checkpoint leaves no room for static buffers on a card under 40 GB")
    model = sync_model(
        load_model(
            path,
            backend="vllm-static",
            static_points=points,
            # resid_post.47 as well: the static self-test proves a write with a residual-width sentinel.
            static_writes=[Address("expert_act", visit), Address("resid_post", 47)],
            extra_vllm_kwargs={"compilation_config": {"cudagraph_capture_sizes": GRAPH_SIZES}},
            **kw,
        )
    )
    try:
        static = run_all(model)
    finally:
        _free(model)

    def rel(h, s) -> float:  # noqa: ANN001
        return ((h - s).norm() / h.norm()).item()

    base_prompt = static["base"][0]
    for name in ("ablate", "add"):
        h_prompt, padded, h_alone, h_gen, h_ids = hooked[name]
        s_prompt, s_filler, s_gen, s_ids = static[name]
        moved = (s_prompt[resid[1]] - base_prompt[resid[1]]).norm() / base_prompt[resid[1]].norm()
        assert moved > 1e-4, f"{name}: the static steer did not move the coda ({moved:.2e})"
        for a in points:
            s = s_prompt[a].reshape(h_prompt[a].shape)
            if padded:
                gap = rel(h_prompt[a], s)
                assert gap < 1e-3, f"{name} {a} prefill: static differs from the padded hooked steer by {gap:.2e}"
                continue
            # Off the padded step, the steered gap is the unsteered one, measured the same way: the
            # prompt alone on the hooked engine against static. A write on the wrong rows, visit or
            # expert would add to it.
            gap = rel(h_alone[a], s)
            floor = rel(hooked["base"][2][a], static["base"][0][a].reshape(h_alone[a].shape))
            assert gap <= 1.25 * floor + 1e-3, (
                f"{name} {a} prefill: static differs from the unpadded hooked steer by {gap:.2e}, "
                f"against {floor:.2e} with no steer"
            )
        for a in resid:
            assert torch.equal(s_filler[a], static["base"][1][a]), f"{name}: the unsteered filler moved at {a}"
            gap = rel(h_gen[a], s_gen[a].reshape(h_gen[a].shape))
            assert gap < _loose(a), f"{name} {a} generation: static differs from the hooked steer by {gap:.2e}"
        assert list(h_ids.token_ids) == list(s_ids.token_ids), f"{name}: the steered greedy tokens differ"


def test_gate_and_up_make_expert_act_and_mark_the_open_gate(checkpoint) -> None:  # noqa: ANN001
    """At every kind of visit, ``softcap(gate, 4) * sigmoid(gate) * softcap(up, 25)`` of the captured
    halves is the captured ``expert_act`` (one rebuild serves all three), and a gate-open filter is
    ``expert_gate > 0``: the activation is positive exactly where the gate is (up's sign aside, which
    flips a unit's sign, not whether its gate is open)."""
    from interp_engine.address import Address

    names = ("expert_act", "expert_gate", "expert_up")
    model = _hooked(checkpoint)
    try:
        tokens = list(model.tokenizer(PROMPT)["input_ids"])
        got = model.capture(tokens, [Address(n, v) for v in VISITS for n in names])
    finally:
        _free(model)

    def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
        return cap * torch.tanh(x / cap)

    for v in VISITS:
        act, gate, up = (got[Address(n, v)].float() for n in names)
        assert act.shape == gate.shape == up.shape and act.shape[-2:] == (8, act.shape[-1]), act.shape
        situ = softcap(gate, 4.0) * torch.sigmoid(gate) * softcap(up, 25.0)
        rel = ((situ - act).norm() / act.norm()).item()
        assert rel < 1e-2, f"visit {v}: SiTU(gate, up) is {rel:.2e} off expert_act"
        live = (act != 0) & (up != 0)
        agree = ((act * up.sign() > 0) == (gate > 0))[live].float().mean().item()
        assert agree > 0.999, f"visit {v}: gate > 0 matches a positive activation on only {agree:.4f}"


def test_expert_act_scatters_to_the_flat_dashboard_layout(checkpoint) -> None:  # noqa: ANN001
    """The layout a per-layer neuron dashboard numbers by: ``[T, n_experts * d_expert]``, neuron
    ``expert * d_expert + unit``, zero where the token did not route to the expert, the value the
    activation before the routing weight (the closure test above shows the kernel's output is the
    weighted sum of exactly these through the down projection), indexed by visit, not physical layer."""
    from interp_engine.address import Address
    from interp_engine.expert_neurons import ExpertDecomposition, expert_shape, to_dense

    visit = 30
    model = _hooked(checkpoint)
    try:
        tokens = list(model.tokenizer(PROMPT)["input_ids"])
        n_experts, d_expert = expert_shape(model, visit)
        points = [Address(n, v) for v in (6, visit) for n in ("expert_act", "expert_indices")]
        got = {a: t.float().cpu() for a, t in model.capture(tokens, points).items()}
    finally:
        _free(model)
    acts, indices = got[Address("expert_act", visit)], got[Address("expert_indices", visit)].long()
    T, k, d = acts.shape
    assert d == d_expert and indices.shape == (T, k)

    by_hand = torch.zeros(T, n_experts * d_expert)
    for t in range(T):
        for slot in range(k):
            e = int(indices[t, slot])
            by_hand[t, e * d_expert : (e + 1) * d_expert] = acts[t, slot]
    dense = to_dense(ExpertDecomposition(indices=indices, weights=torch.ones(T, k), acts=acts), n_experts)
    assert torch.equal(dense, by_hand)
    routed_blocks = (by_hand.view(T, n_experts, d_expert) != 0).any(-1).sum(-1)
    assert bool((routed_blocks <= k).all()), "a token has more than top_k experts' neurons set"
    # Visit 30 is physical layer 6 on its third pass: not the rows visit 6 read.
    assert not torch.equal(acts, got[Address("expert_act", 6)]), "visits 6 and 30 read the same rows"
