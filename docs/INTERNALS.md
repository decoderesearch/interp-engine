# Internals

What each file in `interp_engine/` owns, and what the engine checks about itself. Read this before
editing the engine; [AGENTS.md](../AGENTS.md) is the companion piece on the boundaries between those
files and why they are where they are.

- [Modules](#modules)
- [Correctness](#correctness)

## Modules

- `model.py` — `EagerModel`: wraps `AutoModelForCausalLM` (eager, `no_processing` semantics),
  holds the tokenizer + config-derived dims, canonical hook-point resolution, and an optional
  `quantization_config` passthrough to `from_pretrained`.
- `facts.py` — the single source of truth for model facts, shared by both backends: structural
  attribute-name vocabularies, config-derived dims, per-layer window/linear-attention predicates,
  and the per-backend tables (fused-QKV layout, parallel-block architectures). Config arithmetic
  and string tables only — no torch, no live model — so the vLLM client can answer dims for a model
  it never builds.
- `arch.py` — the **eager adapter**: binds a live HF module tree to the structural roles in
  `facts.py`, plus the machine-readable known-quirks table (attention sinks, softcapping, hybrid
  attention, ...).
- `protocol.py` — `InterpModel`: the surface both backends implement, and the contract a sync free
  function dispatches against. Adding a method here means adding it to both backends and to
  `sync.py`; `tests/test_sync_parity.py` fails on a missing twin.
- `sync.py` / `_loop.py` — `sync_model(model)`: the protocol without an event loop, one explicit
  wrapper per method over a background loop thread that is created lazily, reused per model, and
  refuses rather than deadlocks when called from inside a running loop. Each call runs in a copy of
  the caller's context, so an open `steer()` block is what the method reads on the loop thread.
- `dispatch.py` — the shared plumbing every free function's two arms sit on: token coercion
  (`TokensLike`, batch refusals) and `CAPABILITIES`, the table each `CapabilityUnsupported` message
  is built from.
- `points.py` — the canonical point registry: every point's scope, width and vLLM support, and the
  engine's own sentence for each refusal. [SUPPORTED_POINTS.md](SUPPORTED_POINTS.md) is that table
  as prose, and is checked against this module by `tests/test_points_registry.py`.
- `hooks.py` — the low-level read/write forward-hook substrate.
- `capture.py` — capture context manager returning a cache keyed by canonical names
  (`resid_post`, `resid_mid`, `mlp_in`, `mlp_act`, `attn_probs`, `value`, `router_logits`,
  `embeddings`, ...), plus the post-processing a captured tensor needs to be usable (fused-QKV
  splits, the attention gate, a norm's scale and gain, per-head residual contributions, dense expert
  assignments).
- `attn_scores.py` — the pre-softmax attention scores, which no module boundary carries: it registers
  a wrapping attention implementation for the duration of a capture and delegates to the
  checkpoint's own eager function, so the forward is unchanged.
- `tokenize.py` — `to_tokens`/`to_str_tokens`/`to_string` (TransformerLens-parity), chat
  templating, and per-token span metadata (the single source of truth for message boundaries).
- `chat_conventions.py` — the only per-model chat table: harmony markers, reasoning delimiters,
  turn-end tokens. Selected by tokenizer capability, never by model name (see
  [Where model-specific config lives](ARCHITECTURE_QUIRKS.md#where-model-specific-config-lives)).
- `chat_compose.py` — rebuilds assistant messages from a generation (`compose_assistant_turns`),
  reading the generated text only; callers pair it with the prompt messages they already have.
- `lens.py` — logit + Jacobian lens by calling the real `final_norm` + `lm_head`. Returns **raw**
  logits unless the caller passes a `softcap`. The vLLM path never returns raw logits (see [vLLM
  `compute_logits` is not a bare unembed](ARCHITECTURE_QUIRKS.md#vllm-compute_logits-is-not-a-bare-unembed)).
- `folded_unembed.py` — what a direction does to the logits (`direction_logits`): the final norm's
  gain, read off the norm's outputs and snapped to its weight, folded into the head. Both backends
  run these functions, eager on the whole head and the vLLM worker on its vocab shard, so the two
  agree by construction.
- `steer.py` — steering, and the per-token generation stream. Each method's arithmetic is one
  `steer_delta` branch, which is what the vLLM worker's modifier computes too and what
  `tests/test_steer_math_parity.py` runs against it on CPU; `steer()` is the context both backends
  take, registering per-request on vLLM rather than installing a global hook. The methods are named
  once, in `steer_specs.SteerMethod`: the eager `SteerSpec.method` and the worker dict's `op` both
  read from it, so a method has one spelling on either backend. A block's
  `position_mask` and `generated=False` are placed by `forward_from` on eager, which every engine
  loop declares, and travel with the request on vLLM (`worker_register_steering`'s
  `skip_positions` / `steer_generated`); `tests/test_steer_scope.py` checks the rows on eager, in
  closed form, and `tests/test_vllm_capture_gpu.py` holds vLLM to them.
- `directions.py` — `project`'s arithmetic: a `DirectionSet` is `nonlinearity(rows @ vectors.T +
  bias)` at one point, and `apply_directions` is the one copy of it (none, ReLU, and SAELens's JumpReLU
  and TopK), run by eager after a capture and by the vLLM worker on its own rows
  (`vllm_capture/project.py`), so only `[n, k]` values cross `collective_rpc`. A generation sends
  its sets to the worker once (`register_projection`) and drains values per step; `StepPairer`
  pairs those values with the sampled ids into `project_generation_stream`'s per-position steps.
  Eager's stream pairs the same way from inside `steer.eager_steps`, whose `forward` is a cached-step
  `capture._capture_eager` (`use_cache=True`); `tests/test_project_generation_eager.py` holds it to
  the read-after `project_generation`, plain and steered. `project_top` adds `top_of`, the one copy
  of its per-row selection: the worker runs it when a wired set carries `top_n` and sends the values
  plus `"{i}.ids"`. `tests/test_directions.py` holds both vLLM halves to the same arithmetic on CPU;
  `tests/test_project_top_gpu.py` holds a real engine, hooked and static, to selecting client-side.
- `probes.py` — builders for `DirectionSet`s: `linear_probe` (with a standardization folded in),
  `sae_encoder` (`b_dec` folded into the bias), `load_sae` for SAELens-format files without SAELens,
  and `from_saelens` / `load_saelens`, which import SAELens lazily — it is never a dependency. Each
  folds exactly or refuses; `tests/test_probes.py` checks each against the original's arithmetic.
- `mappers.py` — translation between canonical points and other frameworks' names:
  TransformerLens hook strings and nnsight/nnterp accessors, both directions, and an SAE's
  `hook_name` (`sae_hook_to_point`), which is the same TransformerLens string. See [Porting from
  TransformerLens, nnsight or nnterp](PORTING.md#porting-from-transformerlens-nnsight-or-nnterp).
- `autograd_support.py` — the `GradSupport` verdict: whether a model can give you gradients, and
  which specific thing is blocking it. Pure config arithmetic, so it is safe to call before
  `warmup()`. See [Gradients](GRADIENTS.md#gradients).
- `cuda_preflight.py` — `check_cuda_driver`: compares the host CUDA driver against the CUDA
  version torch was built for and raises with the forward-compat fix (`cuda-compat-<major>-<minor>`
  - `LD_LIBRARY_PATH`) before the first CUDA call, instead of failing ten frames deep in
    `torch.cuda._lazy_init`. Lives here because every app on the engine inherits the same CUDA
    floor — the `[vllm]` wheels link `libcudart.so.13` directly. `check_flashinfer`: refuses, before
    the vLLM engine is built, a box where vLLM would disable FlashInfer (no `nvcc` on PATH, no
    `flashinfer-cubin` + `flashinfer-jit-cache`) or where a prebuilt package is not
    `flashinfer-python`'s version; an error on Blackwell, a warning elsewhere. `load_model` calls it
    on the vLLM path. Reads the GPU through NVML so it creates no CUDA context in the parent.
- `notebook_stdout.py` — `ensure_stdout_descriptor`: gives a notebook kernel's `sys.stdout` the file
  descriptor vLLM's engine start needs. vLLM silences C-level output by dup'ing over one and forks
  its EngineCore child, so under ipykernel — whose stream writes to a socket and has none — the
  child dies before it loads anything, and the caller is told to see a root cause that is in another
  process. Called from `_ensure_engine`; a no-op in a script, a server, or a kernel that captured
  the real descriptors itself.
- `vllm_seq_fit.py` — fits `max_num_seqs` to the Mamba state cache on a hybrid trunk. With full
  decode CUDA graphs, vLLM needs one Mamba block per sequence, and it knows the block count only
  inside its EngineCore child, after it measures memory. The worker plugin wraps vLLM's check to
  write that count to a temporary file; `VLLMModel._start_engine` reads it after the failed start
  and starts once more with `max_num_seqs` set to it. A caller's explicit `max_num_seqs` gets no
  retry. `tests/test_vllm_seq_fit.py` covers both halves on CPU.

## Correctness

The engine's job is to hand back the tensor a module actually produced, so most of what can go wrong
is quiet: a point resolves to a plausible neighbour, the shapes agree, and the numbers are wrong.
The test suite is built around checks that a shape-correct guess cannot pass. The cross-engine half
of the story — the same points scored against TransformerLens, nnsight/nnterp, vLLM and SGLang on
50+ real checkpoints — is [`validator/`](../validator/README.md).

**Golden parity.** `tests/test_parity_gpt2.py` pins every capture point on gpt2 against
TransformerLens, from a committed golden file. It is the one place another framework is loaded, and
CI treats a skip as a failure (`IE_REQUIRE_PARITY=1`) so a missing dependency or a cold cache cannot
quietly retire the gate.

**Invariants over attribute names.** Three identities hold on any model of a family, so they catch a
misresolved point without needing a reference implementation: `probs @ value == z` for the per-head
value and DFA (`tests/test_qkv_layout.py`, which also asserts the _wrong_ layout fails — otherwise
the test would pass on a single-head model), `resid_pre + attn_out_post + mlp_out_post == resid_post`
for sandwich norms and residual multipliers, and `down_proj(mlp_act) == mlp_out` for the neuron
basis. Where a point genuinely does not exist — a Mamba block's attention, a latent-attention model's
`value`, the residual between the sublayers of a parallel block — it is refused with an explanation
rather than returned as a plausible tensor.

**Self-consistency on real weights.** `tests/test_new_models_gpu.py` decodes the last layer's
residual through the real `final_norm` + `lm_head` and requires the model's true next-token argmax
back, which validates the whole arch map end-to-end without a second framework.
`tests/test_sliding_window_attn.py` pins the vLLM attention recompute's band and sink terms, and
`tests/test_vllm_only_families.py` checks the spellings for families `transformers` has no class for
against a synthetic tree in the shape their own modeling file describes.

**The two backends against each other.** `tests/test_vllm_capture_gpu.py` runs a real vLLM engine and
requires each captured point to match the eager backend's — including that vLLM's positional layer
index names the layer HF's does, which nothing checked before and which would fail silently rather
than raise. It needs `interp-engine[vllm]`, so it self-skips elsewhere; note that running it via
`.venv-vllm/bin/python` needs that directory on `PATH` too, because vLLM shells out to `ninja` to
build a sampler kernel at startup. `tests/test_vllm_wire_grammar.py` covers the same process
boundary on CPU, over a synthetic demux. vLLM's Transformers backend hands each hook `[1, tokens, d]`;
`tests/test_vllm_batch_axis.py` pins how the demux reads that on CPU, and
`tests/test_vllm_transformers_backend_gpu.py` runs OLMo-2 on that backend against eager. `tests/test_multigpu.py` (`-m multigpu`, two CUDA cards)
repeats the comparison at `num_gpus=2`: eager under accelerate's layer placement and vLLM under
tensor parallelism, where `vllm_capture/_tp.py` gathers the head- and neuron-sharded points across
ranks, against the one-card eager reference — captures, attention, steering, decode and the lens.
One rule follows from tensor parallelism: a worker RPC refuses by *returning* a reason, never by
raising. Under vLLM's multiprocess executor a raise inside `collective_rpc` is read from one rank
while the others' replies stay queued, and the next RPC consumes those — so a single refused layer
took every point of a TP=8 cell with it. `resolvable_points` and `resolvable_attn` are the ask-first
calls; `tests/test_vllm_new_points.py` pins that they install nothing.

**Static writes inside a recorded graph.** vLLM's V2 runner records FULL decode graphs with plain
`torch.cuda.graph`, so a static write that Python decides at record time is replayed as "no write"
on every decode step. `vllm_capture/static_program.py` makes the write data instead: one Triton
kernel per write site reads which writer owns each row, and that writer's ops, from fixed-address
tables that the host refills between steps. `tests/test_static_program.py` checks the tables on CPU,
`tests/test_steer_math_parity.py` holds the kernel's single op form to the worker modifiers,
`tests/test_static_program_gpu.py` replays a graph recorded with nothing registered, and
`tests/test_static_decode_writes_gpu.py` requires static decode rows to match hooked vLLM for every
method, with and without `generated`.

**The docs are parsed, not maintained.** The point table in
[SUPPORTED_POINTS.md](SUPPORTED_POINTS.md) and the footnote markers in
[ENGINE_HOOK_MAPPINGS.md](ENGINE_HOOK_MAPPINGS.md) are read back and compared against `points.py` by
`tests/test_points_registry.py`, and every `interp_engine` name in a doc code fence has to still
import and still be in `__all__` (`tests/test_doc_code_fences.py`). A point that quietly became
servable while the tick stayed put is a claim the engine does not make.

**How CI is split.** Two jobs, both on every non-Markdown change: a CPU job
(`-m "not gpu and not xl"`) that owns the golden gate, the lint/format/type gates and the small
models eagerly, and a managed-L4 GPU job (`-m "gpu and not xl"`) running the same models on
CUDA/bf16. The `xl` models are tens of GB and run nowhere automatically — `pytest -m xl` on a big
box. Locally the GPU tests self-skip without CUDA and model loads skip when weights aren't cached, so
a plain `pytest tests` on a laptop runs the fast suite.

[← back to the interp-engine README](../README.md)
