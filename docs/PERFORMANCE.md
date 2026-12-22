# Performance and quantization

Both knobs are vLLM-side: what you trade away for speed, and which quantized
checkpoints load. Neither affects the eager backend.

## Performance configuration (vLLM)

The vLLM backend exists to get vLLM's throughput — continuous batching, paged attention, fused
kernels — and it keeps all of that. But **one engine flag is defaulted for correctness, not speed,
and it is paid on every request even by a pod that never captures anything.** If you are comparing
against stock vLLM and the numbers look disappointing, that is why; it is not the interp machinery.

| flag | default | why | cost when left on |
| --- | --- | --- | --- |
| `enforce_eager` | `True` | CUDA-graph replay does **not** re-execute the Python forward, so `register_forward_hook` never fires and capture returns nothing. | vLLM bundles CUDA graphs *and* inductor compile under non-eager, so you lose both — **4x to 11x** of decode throughput, measured below. It is the only correctness default left, and `backend="vllm-static"` recovers most of it without giving up capture. |

`enable_prefix_caching` **used** to be the second row, and is now on. The hazard was real — a cache
hit means the cached positions are never forwarded, so a capture comes back short and a steered
request inherits un-steered KV — but it is a property of individual requests, not of the engine.
`VLLMModel._prompt` now opts each intervening request out with a unique vLLM `cache_salt`, which
makes its block hashes unique and so isolates it in both directions, while plain generation shares
the cache normally. Worth ~1.75x on time-to-first-token for a repeated long prefix (48ms → 27ms on a
2862-token shared prefix, gemma-3-1b) — i.e. the chat/system-prompt case. `tests/test_vllm_kv_isolation.py`
pins which requests opt out; `tests/test_vllm_capture_gpu.py` pins the effect on a real engine,
including a control that reproduces the short capture when the salt is removed. Pass
`extra_vllm_kwargs={"enable_prefix_caching": False}` to get the old engine-wide behaviour back.
An engine with `enable_prompt_embeds=True` (LoRA reads, NLA) keeps it on too: vLLM hashes each
block's embeds rows into its key, and embeds requests take the same global-intervention salt.

One further flag is set for you, and only on the architectures that cannot boot without it.
`kv_cache_dtype` is left to vLLM everywhere else, but a few families serve attention through a KV
layout that exists in one dtype only — DeepSeek-V4 stores its compressed KV in `fp8_ds_mla`, which
has no 16-bit form — and vLLM's own `auto` means "match the model dtype", so it resolves to something
the layout does not implement and the model class asserts: *DeepseekV4 fp8_ds_mla layout only supports
fp8 kv-cache, got auto*. The engine therefore derives the dtype from the architecture
(`facts.mandatory_kv_cache_dtype`) rather than expecting every caller to know. Note it is a numerics
choice as well as a boot requirement, since an FP8 cache quantizes what decode reads back; the
alternative on these architectures is not a bf16 cache but no engine.

Anything else you pass as `extra_vllm_kwargs` is applied **last**, over the engine's own defaults, so
a caller can override any of this — including the correctness defaults above. That is deliberate:
there are legitimate reasons to want stock vLLM behaviour, and the alternative (an allowlist) turns
every new upstream flag into an engine change.

### The vLLM version is an exact pin

`interp-engine[vllm]` declares `vllm==0.28.0` on Linux. One engine release runs on one vLLM:

- **The engine patches vLLM internals.** `vllm_capture/` walks worker attributes and replaces
  kernels by name (`mhc.py`), so a vLLM the engine has not run on is a risk, not a feature. A drift
  now fails at install, from the resolver, rather than on a pod after the weights load.
- **A vLLM release fixes the whole CUDA stack.** Each one requires one exact `flashinfer-python`,
  one `torch` and so one CUDA build. With vLLM pinned, those are known constants per engine release.
- **Why 0.28.0.** 0.27.x cannot run a head_dim=256 model on Blackwell (sm_100+): the FA4 kernel rejects
  the `seqused_q/k` vLLM's decoder attention supplies, fixed by vllm-project/vllm#52050 in 0.28.0 and
  confirmed on a B200 with google/gemma-3-12b-pt. `vllm_capture/mhc.py` needs
  `mhc_pre_broadcast_tilelang`, present from 0.26.0. The performance sweep in
  [`benchmarks/results-latest.md`](../benchmarks/results-latest.md) ran on 0.26.0 and the validator's
  registry snapshot (`tests/vllm_supported_archs.json`) tracks 0.26.0; neither is a bug.
- **To bump:** change the pin, run a capture on a GPU (Blackwell if available), relock the root and
  `validator/`, and say in the commit what was run. The usual breakage on a new vLLM is a
  `LogitsProcessor` change (see
  [vLLM `compute_logits` is not a bare unembed](ARCHITECTURE_QUIRKS.md#vllm-compute_logits-is-not-a-bare-unembed))
  or a worker-attribute rename that `_walk_trunk` no longer finds; both surface as a loud refusal
  rather than a wrong number.

### FlashInfer needs a compiler on PATH, or the prebuilt kernels

On Blackwell GPUs (compute capability 10.0 and up) vLLM selects FlashInfer as the attention backend,
and FlashInfer compiles its kernels on first use. vLLM enables it only when `nvcc` is on PATH or the
`flashinfer-cubin` package is installed; with neither, the engine fails after the weights load with
`RuntimeError: FlashInfer backend is not available`, from a stub that names no cause.

The usual cause is not a missing compiler but a missing PATH entry. The compiler sits at
`/usr/local/cuda/bin/nvcc`, the image puts that directory on PATH, and the operator's interactive
shell has it, but the process that launches the server does not: a non-interactive `ssh host cmd`
never runs `.bashrc` (where RunPod images source `/etc/rp_environment`), a tmux server keeps the
PATH it was started with, and a service manager gives its children its own. Everything under that
launcher, vLLM's engine core included, inherits the stripped PATH.

`load_model` runs `check_flashinfer` before the engine is built, so this is refused in milliseconds
rather than after a 27B load. The message prints the PATH the process has and both fixes:

```bash
export PATH=/usr/local/cuda/bin:$PATH   # in whatever launches the server, not only in your shell
```

or, for a box with no compiler at all, the prebuilt kernels (both at the exact `flashinfer-python`
version vLLM pins, from FlashInfer's index rather than PyPI; the `cu` suffix follows the CUDA build
of the torch wheel, `cu130` for torch 2.13):

```bash
pip install flashinfer-cubin==0.6.16.post3 flashinfer-jit-cache==0.6.16.post3 \
  --extra-index-url https://flashinfer.ai/whl --extra-index-url https://flashinfer.ai/whl/cu130
```

A prebuilt package at another version is refused on every GPU, because FlashInfer itself raises on
that pair at import. On pre-Blackwell GPUs FlashInfer is opt-in, so a missing kernel source is a
warning. `VLLM_HAS_FLASHINFER_CUBIN=1` skips the check, as it does in vLLM.

What is genuinely **free** — do not attribute slowness to these:

- **Attention pattern / DFA recompute** runs only on the attention endpoint, never on generation.
- **Capture hooks** are installed per request and reference-counted (`_ensure_hook` /
  `_release_hook`), then removed. No capture request means no hooks are attached at all.
- **Native hidden-state extraction** (`enable_extraction`) is **off** by default. It adds a
  speculative draft plus a KV connector, i.e. extra forwards; worker-hook capture serves every
  point without it.

### Trading interp features for speed

`enforce_eager` is required *while capturing*, not permanently, so a generation-only instance
should turn it off — preferably as `backend="vllm-generate"`, which is the same engine configuration
reached through a name that says what it gives up. There is already a precedent in-tree:
Neuronpedia's `apps/nla/verbalizer.py` loads `backend="vllm-generate"` (CUDA graphs + inductor on)
precisely because the verbalizer installs no hooks, with `NLA_VERBALIZER_ENFORCE_EAGER=1` as a
debug escape hatch back to the hooked engine. It also passes
`compilation_config.cudagraph_capture_sizes` to match graph capture to its expected fan-out.

What it costs, measured (`benchmarks/results-latest.md`, and gpt2 separately for the graph modes).
Three configurations: the hooked default, `backend="vllm-static"`, and vanilla graphs with no
capture at all — which is `backend="vllm-generate"`. Multipliers are against the default in the first column.

Single-stream decode (tok/s):

| | `backend="vllm"` | `backend="vllm-static"` | `backend="vllm-generate"` |
| --- | --- | --- | --- |
| `gemma-2-2b` | 37.5 | 212 (5.7x) | 399 (10.6x) |
| `qwen3-4b` | 51.0 | 317 (6.2x) | 362 (7.1x) |
| `llama-3.1-8b` | 64.7 | 262 (4.0x) | 278 (4.3x) |

At concurrency 8 (tok/s):

| | `backend="vllm"` | `backend="vllm-static"` | `backend="vllm-generate"` |
| --- | --- | --- | --- |
| `gemma-2-2b` | 283 | 1,202 (4.2x) | 2,131 (7.5x) |
| `qwen3-4b` | 391 | 1,831 (4.7x) | 2,035 (5.2x) |
| `llama-3.1-8b` | 433 | 1,520 (3.5x) | 1,751 (4.0x) |

**The default costs 4x to 11x, not the couple of percent an earlier revision of this file claimed
from a smaller card — worth re-checking any capacity estimate made on that number.** Graph replay,
not compilation, is where nearly all of it sits; see the gpt2 modes below.

The important column is the middle one. Static recovers most of the graph win *while still
capturing*: at 4B and 8B it lands within 5-8% of vanilla (317 against 362, 262 against 278), so a
capture-serving pod gives up single digits rather than a factor of four. On `gemma-2-2b` it recovers
about half. A dedicated generation-only pod is still the fastest thing available, but it is no longer
the only way to get graph replay.

### The middle ground: `backend="vllm-static"`

There *is* a middle ground, which was an open question in this file and is now a shipped backend: a
preallocated buffer plus a `copy_` that graph capture records, so replay re-executes the tap instead
of skipping it. That is `backend="vllm-static"`, and it is opt-in:

```python
model = load_model("Qwen/Qwen3-8B", backend="vllm-static")  # resid_post at every layer, read and write, under graphs
```

The three vLLM backends are three engines, not three settings, and the tap set is what separates
them:

- **`backend="vllm"`** — hooked vLLM, the default. Keeps the Python forward, chooses its points per
  request, and is the only configuration that serves every point.
- **`backend="vllm-static"`** — CUDA-graph replay over the taps named by `static_points`, which
  defaults to `"auto"`: `resid_post` at every layer, to read *and* to write, via static `copy_`
  taps. Turns Dynamo off (`VLLM_USE_BREAKABLE_CUDAGRAPH=1`), so the win is replay without compile.
  Because breakable `add_eager` keeps the wrap as ordinary PyTorch on the live tensor, the write path
  is not limited to additive — `orthogonal`, `projection_cap` and the lens's
  `norm_scaled_add`/`ablate`/`swap` ops and `subspace_patch` all ride the same wrap, per-request and with `position_mask`
  and `generated=False` honoured (`register_static_write`). An op outside that set is refused rather than silently skipped. Auto
  covers the write because the two halves are one decision: a read tap alone serves the lens
  read-out and refuses every steer, ablation and swap derived from it, at an address already tapped.
  Pass `static_writes=[]` for the reads without the write sites, and an explicit `static_points`
  list to name both halves yourself — neither is filled in for a caller who said something.
  `static_points=[]` is refused, because an engine with no taps is the next one under another name.
- **`backend="vllm-generate"`** — no taps, graphs and inductor both on. Generation only: every
  capture, steer and lens entry point refuses rather than returning plausible unsteered text. This
  is the configuration a dedicated completion pod wants, reached through a name that says so rather
  than through `enforce_eager=False`.

`static_points` and `static_writes` are only accepted on `backend="vllm-static"`. Passing either
anywhere else is an error naming the backend, rather than a flag that quietly turns graphs on.

What the static backend does not do, which is why `backend="vllm"` is still the default:

- **Not every point.** `embeddings` and `final_norm` are refused by name
  (`static_unsupported_reason`) because they hang off the trunk rather than a decoder layer, and
  `attn_scores` / `attn_probs` because they are rebuilt off-kernel — static `Address("attn", layer)`
  instead and let `capture_attention` recompute the matrix. The hyper-connection points are NOT in
  that set: `resid_streams` and the stream collapse / write / mix taps static through
  `_install_mhc_static`, and `"auto"` resolves to `resid_streams` at every layer on such a trunk
  (`tests/test_static_dsv4_gpu.py`) rather than refusing it. The static set is fixed at engine
  build — a request's `points=` can only filter it, and a miss is refused on the client rather than
  served short.
- **A narrower batch.** Static *read* buffers are `max_num_batched_tokens` rows tall and have to fit
  alongside the graphs, so the batch is stepped down (16384 → 1024) to make room, and refuses rather
  than OOM-ing in graph capture. Only the reads: a write is the same constant vector on every token,
  so since 1.6.0 its delta is one row and broadcasts. That halves what a read-and-write set costs and
  is why `static_writes=[]` is now a capability switch rather than a way to buy batch width back.
- **Four times the buffer on a hyper-connection trunk.** `deepseek-v4-flash-0731`'s block carries
  four parallel residual streams, so `"auto"` declares `resid_streams` — the whole stack per layer,
  four times the width and so four times the buffer. That is what its static row in the sweep prices.
- **Graphs for decode only on an unmeasured recurrent trunk.** A trunk with a recurrent mixer whose
  static prefill nobody has measured (Mamba v1, RecurrentGemma's `recurrent`), or a block kind the
  engine cannot classify, runs prefill eagerly and keeps the decode graphs
  (`static.decode_only_graphs_reason`). Breakable graphs turn `torch.compile` off, and a recurrent op
  that vLLM does not run as an eager break replays its capture-time state: before vLLM 0.35 that made
  a gated-delta prefill (`qwen3.8-27b`, Qwen3.5) a whole wrong forward, reproducible on plain
  `vllm.LLM`. vLLM 0.35 breaks around every Qwen GDN op, and static prefill on Qwen3.5-0.8B matches
  the hooked one at 1-300 tokens, so gated-delta trunks (Qwen3-Next, Qwen3.5/3.6/3.8) keep vLLM's
  graphs; `tests/test_linear_attention_static_gpu.py` fails if that regresses. vLLM 0.35 also breaks
  `mamba_mixer2` and `short_conv`, and with the pin forced off, static `resid_post` on recurrent and
  softmax layers is the hooked step padded to the same rows **bit for bit at every prompt length
  1-300** on all five hybrids measured (RTX 5090, `tests/test_hybrid_static_gpu.py`), so they keep
  vLLM's graphs too:

  | Family | Checkpoint | Recurrent blocks (`layer_types`) | Static prefill, unpinned |
  |---|---|---|---|
  | LFM2 | `LiquidAI/LFM2-350M` | short conv (`conv`) | bit for bit, 1-300 |
  | Falcon-H1 | `tiiuae/Falcon-H1-0.5B-Base` | Mamba2 beside attention in every layer (`hybrid`) | bit for bit, 1-300 |
  | Granite-4.0-H | `ibm-granite/granite-4.0-h-350m` | Mamba2 (`linear_attention`) | bit for bit, 1-300 |
  | Nemotron-H | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | Mamba2 (`linear_attention`), MLP-only (`mlp`) | bit for bit, 1-300 |
  | OLMo-hybrid | `allenai/Olmo-Hybrid-7B` | OLMo GatedDeltaNet (`linear_attention`) | bit for bit, 1-300 |

  Decode agrees to bf16 noise (≤1.1e-2 relative at the last layer, against a hooked reference whose
  prompt step ran unpadded). Mamba v1 stays pinned by architecture (Jamba, Mamba, FalconMamba), because
  transformers 5 names its blocks `linear_attention` like the measured mixers; vLLM 0.35 does not serve
  it at all, nor Bamba (`BambaForCausalLM`, removed in vLLM 0.23). Eager prefill on the trunks still
  pinned costs little, since the wraps are ordinary PyTorch and replay's win is in decode.
- **One engine per process.** `VLLM_USE_BREAKABLE_CUDAGRAPH` is process-global, so a static engine
  and a compiled engine cannot share a process.
- **Measured for throughput, not yet for capture latency.** The sweep runs `generate` and
  `generate_x8` on the static variant, and the tables above compare only the three conventional
  trunks; its capture, steering and lens cells are unmeasured. Capture *correctness* under static is covered separately —
  `tests/test_static_parity_gpu.py` holds the harvest to cosine ≥ 0.999 and greedy token-id parity
  against hooked capture, across concurrent requests, chunked prefill and decode rows — and the
  backend self-tests each tap at startup, refusing to serve if a `copy_` produced a non-finite or
  all-zero harvest rather than returning a plausible wrong tensor.

The gpt2 graph modes are what ruled out the *other* candidate middle ground, and they still hold:

| mode | decode | capture |
| --- | --- | --- |
| `enforce_eager=True` | 608 tok/s | works |
| vLLM default graphs | 2,224 tok/s | returns nothing |
| `cudagraph_mode=NONE` (inductor compile, no replay) | 630 tok/s | returns nothing |
| `cudagraph_mode=PIECEWISE` | 1,147 tok/s | returns nothing |

Piecewise does **not** let hooks fire on the tapped modules; Dynamo traces the module forwards away
whether or not attention is split out — so piecewise is no help, and static deliberately takes the
breakable-CUDA-graph path rather than a Dynamo one. And compiling without graph replay buys 1.04x
while still breaking capture, so the entire win is graph replay rather than compilation. That is the
finding static is built on: keeping replay and dropping compile costs almost nothing, which is why
`backend="vllm-static"` turns inductor off and still lands near vanilla above.

What a Python hook cannot do is be traced — it appends to a list — which is why the tap had to become
a preallocated buffer plus a `copy_` that graph capture records, roughly what vLLM's own
`enable_extraction` does. That was the redesign `backend="vllm-static"` required, and it is why static is a
different mechanism from the hook path rather than the same hooks under graphs.

#### What it actually turns off, and how that is enforced

"Generation-only" is not a figure of speech. CUDA graph replay skips the Python `forward` that
*every* hook is attached to, so the same switch removes capture, steering, DFA/attention and the lens
interventions in one go. Steering is the dangerous one: a capture that returns nothing is at least
noticeable, but a steering hook that never fires writes nothing and reports nothing, so the request
returns fluent, **unsteered** text under a steered label. Nothing downstream can tell.

So `VLLMModel.hooks_available` is False on such an engine, and `_require_hooks` refuses every
hook-dependent entry point — `capture`, `capture_generation`(`_stream`), `capture_attention`,
`set_steering`, `set_lens_intervention`, and `generate_steered` *when* it was given a spec or capture
points — before any work is done. Plain generation, `clear_steering` and `capture_resid_post` are
deliberately not gated: the first is the point of the mode, the second must stay callable from a
`finally`, and the third rides vLLM's native extraction rather than hooks.

`_assert_points_captured` remains as a backstop for anything that gets past the front door, but it is
no longer the first line of defence — a serving pod should read `hooks_available` at startup and
advertise the endpoints it can actually serve. `apps/inference` does exactly that behind
`GENERATION_ONLY=true`: it refuses to start if SAE sets are configured (an SAE read *is* a capture)
or if the pod resolved to the eager backend (where the flag would cost the endpoints and buy nothing),
reports `hooks_available: false` plus an empty `capture_points` from `/capabilities`, and returns a
400 naming the flag for the steered completion types.

### Moving captures out of the worker

A capture is copied off the GPU in the vLLM worker, crosses the process boundary as bytes, and is
rebuilt on your side. For 8 prompts × 512 tokens × 4 points of a 2304-wide model (75 MB of bf16) on an
RTX 5090, the worker's copy is ~7.5 ms; msgpack and the client's decode add roughly 10 ms each.

The worker copies through a reused pinned buffer, with one device sync per collect, and fills each
payload's buffer from a few threads so the fresh memory is faulted in in parallel (~13.8 ms before,
~7.5 ms after; one 311 MB tensor: ~60 ms before, ~35 ms after). The pinned buffer is capped at 128 MiB
per process; a larger tensor streams through it in pieces. `IE_PAYLOAD_PINNED_MIB` in the worker's
environment sets the cap, and `IE_PAYLOAD_PINNED_MIB=0` turns staging off.

Sending less beats sending it faster. `project` sends `[n, k]` values instead of activations, and
`project_top` sends only each token's `top_n` largest values and their ids
([USAGE.md](USAGE.md#only-the-strongest-features)). For a 24576-feature SAE, `top_n=32` is 384 bytes
a token against 98 KB of dense values.

## Quantization support

Because hooks read/write *activations* (which `transformers` dequantizes to a compute dtype at
module boundaries), everything the engine serves is quantization-agnostic down to 4-bit. Serving
takes no gradients at all — `EagerModel` calls `requires_grad_(False)`, and the Jacobian lens applies
a *precomputed* matrix rather than differentiating — so a forward-only quantized load
(GPTQ/AWQ/FP8/native-MXFP4) costs no endpoint. Gradients only matter for *fitting* a lens offline,
which wants fp16/bf16 or bitsandbytes (4/8-bit).

Install the backend that matches the checkpoint's quantization (all optional + CUDA-only, so the
base install stays CPU-friendly):

- **MXFP4** (e.g. gpt-oss): `uv pip install -e '.[quant]'` (the `kernels` Triton loader).
  Included in `apps/inference`. Watch for a silent downgrade here: `transformers` needs `kernels`,
  Triton >= 3.4, and compute capability >= 7.5, and if any is missing it *warns* and dequantizes to
  bf16 instead of failing — gpt-oss-20b goes from 12.9 GiB of weights to ~42 GiB, which is the
  difference between fitting on a 48 GiB card and needing an 80 GiB one. The native path also
  fetches `kernels-community/gpt-oss-triton-kernels` from the Hub on first load, so an offline pod
  needs that pre-cached (a failed fetch raises rather than falling back).
- **Block-FP8** (e.g. DeepSeek-V4-Flash): the same `'.[quant]'`, and the same Hub fetch — the kernel is
  `kernels-community/finegrained-fp8`, and a missing or out-of-window `kernels` raises from the first
  attention matmul rather than downgrading. Note that transformers moves that window between minor
  releases (5.14 wants `kernels>=0.15.2,<0.16.0`, 5.15 wants `>=0.16.0,<0.17.0`) and the windows do not
  overlap, so the extra's range spans both and the venv's transformers picks the end.

  These weights are also the one case where the engine chooses *where* to load rather than loading and
  moving: a quantized checkpoint is placed on the target device by `device_map` at load time, because a
  quantizer with no kernels for the initial device dequantizes to the compute dtype to have something
  runnable — and CPU is such a device for every FP8 scheme. Loading DeepSeek-V4-Flash to CPU first
  materializes ~285 GiB of bf16 on the way to a card that holds its 156 GiB of FP8 with room to spare.
- **AWQ / GPTQ** (e.g. `casperhansen/*-awq`, quantized Llama-70B): `uv pip install -e '.[awq]'`.
  On transformers v5 these load via the `gptqmodel` backend (it replaced the deprecated `autoawq`,
  which pinned `transformers<=4.47.1`); `accelerate` (included) also enables `device_map` multi-GPU
  sharding needed to fit a 70B AWQ. AWQ CUDA kernels run fp16 (bf16 is auto-downcast).
- **bitsandbytes** 4/8-bit: `uv pip install bitsandbytes` (differentiable, so the Jacobian lens fit
  works on these).

That last distinction is not just prose: `grad_support` encodes it, so a forward-only scheme refuses a
differentiable load with a sentence naming the scheme rather than raising from inside a quantized
matmul. See [GRADIENTS.md](GRADIENTS.md#quantization-capture-does-not-care-the-backward-does).

New quantized model? Validate `eager` against an independent implementation before wiring it in — a
quantized load that returns plausible logits is not evidence that the captured activations are right.

## MoE expert neurons

What the rebuilt MoE points ([USAGE.md](USAGE.md#moe-expert-neurons)) cost, and how close they come
to the kernel they stand in for. The harness is `benchmarks/moe_expert_neurons.py`.

**Closure** recombines the rebuilt activations (down projection, then routing weights) and compares
the result with the fused kernel's own output on the same engine. The table gives relative Frobenius
error per layer.

| model | weights | layers | closure |
|---|---|---|---|
| OLMoE-1B-7B | bf16 | 0 / 7 / 15 | 0.31 / 0.44 / 0.38% |
| gpt-oss-20b | MXFP4 | 0 / 5 / 12 / 23 | 0.32 / 0.39 / 0.38 / 0.32% |
| Qwen3-30B-A3B-GPTQ-Int4 | GPTQ | 3 / 24 | 0.016 / 0.064% |
| Qwen3-30B-A3B-AWQ (QuixiAI) | AWQ | 3 / 24 | 0.015 / 0.053% |
| Qwen3-30B-A3B-Instruct-2507 w4a16 (RedHatAI) | compressed-tensors int4 | 3 / 24 | 0.24 / 0.52% |
| Qwen3-30B-A3B-FP8-dynamic (RedHatAI) | compressed-tensors FP8, channel | 3 / 24 | 0.075 / 3.5% |
| Qwen3-30B-A3B-FP8 (Qwen, and RedHatAI's FP8-block) | block FP8 | 3 / 24 | 3.3 / 5.2% |
| Qwen3-30B-A3B-NVFP4 (RedHatAI) | compressed-tensors NVFP4 | 3 / 24 | 12 / 17% |
| Qwen1.5-MoE-A2.7B int4 AutoRound (weiweiz1), RTX 5090 | AutoRound `auto_gptq` | 3 / 12 / 23 | 0.61 / 0.61 / 0.39% |
| Inkling-2-Mini | NVFP4 / MXFP8 | visits 0 / 6 / 18 / 30 / 47 | 7.0 / 9.2 / 10.4 / 10.3 / 3.0% |

Weight-only formats close to bf16 rounding. The FP8, NVFP4 and Inkling kernels also quantize the
activations, which the rebuild keeps in bf16. On Inkling, emulating that rounding brings closure to
0.8–3.2%. So `expert_act` is the unquantized activation of the quantized weights, not the exact value
the down GEMM consumed.

The decoders were also checked against independent code:
* OLMoE: transformers on the same input agrees to 0.29%, with identical routing.
* Inkling: transformers' own dequantization, on a 96 GB card.
* AWQ: vLLM's AWQ dequantization kernel.
* compressed-tensors NVFP4: the library's own dequantization.
* bitsandbytes 4-bit (NF4 / FP4, single and double quantization) and HQQ (every packing, both axes,
  `view_as_float`): exact against each library's dequantizer.

Qwen1.5-MoE runs on vLLM's Transformers backend, whose MoE runner also runs the gated shared expert;
its closure adds that expert, decoded from the same file (`test_autoround_experts_close_against_the_kernel`).

Some formats have CPU tests but never ran on a GPU here. INT8 W8A8 has no vLLM kernel on SM120. The
per-expert ModelOpt NVFP4 kernel needed a build the test image could not do. vLLM 0.35 cannot load
bitsandbytes, HQQ or GGUF checkpoints at all (GGUF only through the separate `vllm-gguf-plugin`). The
per-expert MXFP4 / MXFP8 layouts (compressed-tensors, AutoRound) have no MoE checkpoint small enough for
a 32 GB card.

**Tensor and expert parallel** (2 × RTX PRO 6000, closure at two layers) match one GPU:

| model | TP=1 | TP=2 | TP=2 + EP |
|---|---|---|---|
| OLMoE-1B-7B | 0.34 / 0.40% | 0.17 / 0.40% | 0.36 / 0.43% |
| gpt-oss-20b | 0.39 / 0.36% | 0.42 / 0.41% | 0.42 / 0.40% |
| Qwen3-30B-A3B-FP8 | 3.3 / 5.2% | 3.3 / 5.2% | 3.3 / 5.2% |

**`vllm-static` against hooked.** Each test ran the same prompt plus four greedy decode steps.
* Inkling: static keeps vLLM's own graphs, as on other softmax trunks, and matches the hooked engine
  bit for bit once both run the prompt in a step of the same row count: `resid_post` and the expert
  points, for the prompt and for decode steps. Against a single-request hooked prompt it differs at
  about half the prompt lengths 1–64 (9–15, 25–31, 33–36, 41–47, 57–63), by 3.5–8.5% on `resid_post`
  at the last visit. Plain `vllm.LLM` with its default graphs differs from `enforce_eager=True` at the
  same lengths, digit for digit: Inkling's prefill is not batch-invariant. A graph pads the step to
  its captured row count, some of Inkling's GEMMs round differently with the row count, and the
  looped trunk amplifies it. Eager with a second prompt filling the step to the same row count
  matches the graphed run bit for bit
  ([vllm#75497](https://github.com/vllm-project/vllm/issues/75497)). The same happens to any prompt
  that shares a step with others, graphs or not. Results independent of the batch need
  `VLLM_BATCH_INVARIANT=1` (SM120 support is in the open
  [vllm#70529](https://github.com/vllm-project/vllm/pull/70529) and
  [vllm#70471](https://github.com/vllm-project/vllm/pull/70471)).
* gpt-oss: matches exactly at layer 0. At layers 12 and 23 the residual stream already differs
  before the block (2.7–3.3%), because graph and eager vLLM run different kernels.

**Generation.** Inkling-2-Mini on one RTX PRO 6000, batch 1, a 67-token prompt and 128 generated
tokens, 4 visits, ms per decode step:

| backend | no capture | `resid_post` × 4 | `expert_act` × 4 |
|---|---|---|---|
| `vllm` (hooked, eager) | 29.1 | 32.3 | 35.1 |
| `vllm-static` (graphs) | 6.3 | 6.4 | 9.6 |

Static keeps vLLM's graphs on Inkling (it used to pin decode-only graphs, which left expert reads
prompt only and ran every prompt eagerly), so a static prompt is a graphed one too: a 512-token
prompt, 4 visits, takes 44 ms static against 76 ms hooked with `resid_post`, and 89 ms static
against 218 ms hooked with `expert_act`.

**Prefill.** 8 × 512 tokens, 4 hooked layers, RTX 5090. Capture adds 16% on Inkling-2-Mini and 12% on
gpt-oss-20b. Three things keep the cost down:

* **Sorting by expert.** The rebuild sorts the routed `(token, slot)` pairs by expert, then runs one
  GEMM per expert used.
* **A fused activation.** The activation runs as one compiled kernel.
* **A cache of decoded weights.** A quantized layer's decoded `w13` is kept on the GPU wherever it
  fits: 1.27 GiB per Inkling physical layer, 1.06 GiB per gpt-oss layer. The decision waits until
  vLLM has allocated its KV cache, so the cache never takes from it.
  `INTERP_ENGINE_EXPERT_WEIGHT_CACHE=1` or `=0` forces the cache on or off. Without it, gpt-oss pays
  the MXFP4 decode on every call (+116% instead of +12%).

When every request at a layer asks for only a few `(expert, unit)` neurons (`capture_expert_neurons`),
the worker rebuilds just those. Three neurons on Inkling cost 0.4–0.7 ms per call, against 5–10 ms for
the whole layer.

[← back to the interp-engine README](../README.md)
