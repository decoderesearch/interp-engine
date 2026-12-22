# Usage

Install, load a model, read an activation out of it. Everything here runs on either backend unless
it says otherwise.

- [Install](#install)
- [Load a model](#load-a-model)
- [Your first capture](#your-first-capture)
- [Naming a point](#naming-a-point)
- [Generate](#generate)
- [Capture while generating](#capture-while-generating)
- [Probes and SAE encoders](#probes-and-sae-encoders)
- [Steer](#steer)
- [MoE expert neurons](#moe-expert-neurons)
- [Read the residual out through the unembed](#read-the-residual-out-through-the-unembed)
- [Lifecycle](#lifecycle)
- [Without an event loop](#without-an-event-loop)

## Install

```bash
pip install interp-engine          # eager backend, runs on CPU/CUDA/MPS
pip install 'interp-engine[vllm]'  # + the vLLM backend (Linux/CUDA only)
```

The base install is deliberately light — `torch`, `transformers`, `einops`, `numpy` — and the vLLM
backend is an extra because vLLM is Linux/CUDA-only and heavy. The engine imports it lazily, so an
eager-only box never pays for it. The other extras are `quant` (MXFP4, e.g. gpt-oss), `awq`
(AWQ/GPTQ checkpoints), `dev` (test and lint tooling) and `parity` (TransformerLens, for the golden
parity test). See [PERFORMANCE.md](PERFORMANCE.md#quantization-support) for which one a quantized
checkpoint needs.

Python 3.11–3.13.

### Installing vLLM best-effort

There is no way to declare a dependency that installs where it can and is skipped with a warning
where it cannot: markers see `sys_platform` and `python_version`, never whether the box has a GPU,
and a dependency that does not resolve fails the entire install. So best effort is two commands,
with the second allowed to fail — in a Dockerfile, a CI step or a setup script:

```bash
pip install interp-engine && pip install 'interp-engine[vllm]' \
  || echo "WARNING: vLLM is unavailable here; interp-engine will run on the eager backend."
```

The base install has already succeeded by then, so a missing wheel costs you the vLLM backend rather
than the package. Two things this does *not* do, both because pip cannot see a GPU: it still installs
vLLM (and several GB of CUDA wheels) on a GPU-less Linux machine, and it succeeds while installing
nothing at all on macOS, where the extra's `sys_platform == 'linux'` marker excludes it.

Which install you ended up with is then a runtime question, and the engine answers it three ways:

```python
from interp_engine import load_model, vllm_installed

vllm_installed()                                       # False on an eager-only install
model = load_model("Qwen/Qwen3-0.6B")                  # warns if it falls back to eager on CUDA
model = load_model("Qwen/Qwen3-0.6B", backend="vllm")  # RuntimeError naming the extra and eager
```

The last line is the case worth knowing about: `backend="vllm"` (and constructing `VLLMModel`
directly) refuses up front with a message naming both the extra to install and the eager fallback,
rather than failing later with a bare `ModuleNotFoundError` from inside the first request.

`load_model` on the vLLM backend also runs `check_flashinfer` before the engine is built. On a
Blackwell GPU, a process with no `nvcc` on PATH and no prebuilt FlashInfer packages would get
`FlashInfer backend is not available` from vLLM only after the weights load; the check refuses in
milliseconds, prints the PATH the process has, and names the fixes (see
[PERFORMANCE.md](PERFORMANCE.md#flashinfer-needs-a-compiler-on-path-or-the-prebuilt-kernels)).
Servers that want the answer before they do anything else can call `interp_engine.check_flashinfer()`
at startup, next to `check_cuda_driver()`.

## Load a model

There is one entry point, and it takes a raw HuggingFace repo id. The engine has no model-name
aliasing of its own: `google/gemma-2-2b-it` is the identifier.

```python
import asyncio

from interp_engine import load_model


async def main():
    model = load_model("google/gemma-2-2b-it")
    await model.warmup()
    print(model.hf_model_id, model.n_layers, model.d_model)
    await model.shutdown()


asyncio.run(main())
```

`backend="auto"` (the default) runs a ladder: the vLLM backend on CUDA when the architecture is one
vLLM supports, otherwise eager on CUDA, MPS or CPU. Force it either way with `backend="eager"` or
`backend="vllm"`, and pass `device=`/`dtype=` when you do not want the ladder to choose. Any other
keyword goes verbatim to the backend constructor, which is how backend-specific knobs stay reachable:

```python
from interp_engine import load_model

eager = load_model("google/gemma-2-2b-it", backend="eager", device="cuda", dtype="bfloat16")
served = load_model("meta-llama/Llama-3.1-8B", backend="vllm", gpu_memory_utilization=0.85)
```

Two knobs narrow a bf16 checkpoint on load, with no calibration and no other repo:
`quantization=` applies `"fp8"` (vLLM backends), `"bnb-4bit"` or `"bnb-8bit"` (eager; vLLM 0.35
has no bitsandbytes) to every linear layer, and `kv_cache_dtype="fp8"` halves vLLM's paged cache. Both take the
same name on both backends and are refused, naming the alternative, where a backend cannot apply
them. The [GPU sizer](../gpu-sizer/INPUTS.md) prices both and prints the argument it priced.

```python
narrow = load_model("meta-llama/Llama-3.3-70B-Instruct", backend="vllm", quantization="fp8", kv_cache_dtype="fp8")
```

**Construction is cheap and lazy on both backends; `warmup()` is where the cost lands.** On vLLM
almost the entire load happens there, so call it before you time anything or a first request pays
for the engine.

**Everything that touches the model is `async`,** including on eager where the work underneath is
synchronous. See [Without an event loop](#without-an-event-loop) if that is inconvenient.

## Your first capture

`capture` takes prompt token ids and a list of points, and returns one row per prompt token:

```python
from interp_engine import load_model


async def first_capture():
    model = load_model("google/gemma-2-2b-it", backend="eager")
    await model.warmup()

    token_ids = model.to_tokens("The capital of France is")[0].tolist()
    acts = await model.capture(token_ids, ["resid_post.10"])

    for address, tensor in acts.items():
        print(address, tuple(tensor.shape))  # resid_post.10 (6, 2304)
    await model.shutdown()
```

Three things to know about what comes back:

- **Keys are `Address` objects, not strings.** You may *ask* with an `Address`, its canonical string
  form, or the `(name, layer)` tuple the API used to take, but the keys are always addresses, since
  that is the only form that can carry every coordinate. This is a plain dict, so a string you asked
  with is **not** a valid key on the way back out: convert with `to_address("resid_post.10")` to look
  one up, or `format_address(key)` to print one. (The eager `Cache` from `capture` is the
  exception — it accepts either form on lookup.)
- **Shape is `[n_prompt_tokens, width]`, on CPU, with no batch dimension** — on either backend.
  `width` is `d_model` for the residual and sublayer-boundary points, `d_mlp` for `mlp_act`, and
  `n_heads * head_dim` for `z`, which is *not* `d_model` on every family.
- **Rows are prompt positions in order**, so `acts[address][3]` is the activation at token 3.

## Naming a point

The canonical string form is the point name, then the layer, then any extra coordinates:

```python
from interp_engine import parse_address, to_address

parse_address("resid_post.10")           # Address(name="resid_post", layer=10)
to_address(("mlp_out", 3))               # the tuple form still works
```

Points every backend serves: `resid_pre`, `resid_mid`, `resid_post`, `mlp_in`, `mlp_out`,
`attn_out`, `mlp_out_post`, `attn_out_post`, `z`. [SUPPORTED_POINTS.md](SUPPORTED_POINTS.md) is the
full list, with the width and the per-backend verdict for each.

Eager-only, because they are formed inside a fused kernel vLLM never unfolds: the MLP input branches
(`mlp_pre`, `mlp_pre_linear`, which vLLM fuses into one `gate_up_proj`). The neuron basis `mlp_act` is
the down projection's input, and `router_logits` comes from the gate before any kernel takes over, so
both are served on both. The MoE *selection* (`expert_weights`, `expert_indices`) and each picked
expert's neurons (`expert_act`, `[tokens, top_k, d_expert]`) are served on both too: vLLM's fused
kernel never returns them, so the worker rebuilds them at the MoE block from the block's own input and
weights, and so are the two halves its activation is computed from (`expert_gate`, `expert_up`).
`expert_act` is also steerable on vLLM, one expert neuron at a time
(`interp_engine.expert_neurons.expert_neuron_steering`); see
[MoE expert neurons](#moe-expert-neurons).

The attention matrix (`attn_scores`, `attn_probs`) is served on both, but not as a point on vLLM:
no module boundary holds a score matrix the paged kernel never forms, so both backends reconstruct
it. Ask for it with `capture_attention`, which returns the same `{layer: {"scores", "probs",
"value"}}` either way — see [Without an event loop](#without-an-event-loop). The raw `value` point
is an ordinary capture point on both.

The `*_post` pair deserves attention: `mlp_out` is the raw module output and `mlp_out_post` is that
sublayer's *contribution to the residual stream*. They differ only on post-norm architectures
(Gemma-2/3/4, OLMo-2/3) and alias each other everywhere else — which is exactly the kind of
distinction that makes a name-level translation from another framework wrong on some models and right
on others. [ENGINE_HOOK_MAPPINGS.md](ENGINE_HOOK_MAPPINGS.md) maps every point across
interp-engine, TransformerLens and nnsight; [PORTING.md](PORTING.md) is the migration guide.

## Generate

```python
from interp_engine import load_model


async def generate():
    model = load_model("google/gemma-2-2b-it")
    await model.warmup()
    token_ids = model.to_tokens("The capital of France is")[0].tolist()

    text = await model.generate_text(token_ids, max_tokens=32, temperature=0.0)

    async for delta in model.generate_stream(token_ids, max_tokens=32, temperature=0.0):
        print(delta, end="", flush=True)
    await model.shutdown()
```

The stream yields decoded text deltas that concatenate to exactly what `generate_text` would have
returned.

### Sampling knobs

Every generation method takes `temperature`, `top_k`, `top_p` and `presence_penalty`, and decides
each one the same way on every backend: a knob you pass is used as passed; a knob you leave `None`
takes the checkpoint's own `generation_config.json`; a knob neither states is neutral (temperature
1, no filtering, no penalty). This is what `transformers.generate` and `vllm serve` do, so a
checkpoint samples here the way its authors tuned it to, and `temperature=0.0` is greedy
everywhere. To turn a recommended filter off, say so in `transformers`' terms: `top_k=0`,
`top_p=1.0`.

`model.sampling_settings(...)` answers what a call with those arguments runs with, and
`model.recommended_sampling` is the file as read (`None` where it says nothing; Qwen3.5 ships no
file at all, so everything is neutral there unless you pass it):

```python
from interp_engine import load_model

model = load_model("google/gemma-3-270m-it")
model.recommended_sampling  # temperature 1.0, top_k 64, top_p 0.95
model.sampling_settings(temperature=0.3)  # SamplingSettings(temperature=0.3, top_k=64, top_p=0.95, presence_penalty=0.0)
text = await model.generate_text(token_ids, max_tokens=64, temperature=0.3, presence_penalty=1.5)
```

The presence penalty is the one repetition control: a flat subtraction from the logit of every
token the generation has produced so far, applied before the temperature and before a greedy
argmax, as vLLM orders it. It breaks a loop without scaling with the loop's length, which is what a
frequency penalty does and why that one punishes function words in a long reply. The file cannot
state a presence penalty (it is not a `transformers` field), so unset means 0; a card that
recommends one (Qwen3.5: 1.5) is for the caller to read. `transformers`' multiplicative
`repetition_penalty` is read but never applied.

Code that generates through `transformers.generate` directly gets the same decision with
`hf_generate_kwargs(model.sampling_settings(...), prompt_len=n)`: every knob stated, the file's
own `repetition_penalty` off, and the presence penalty as a logits processor.

For a chat model, build the prompt with the tokenizer's own template rather than by hand.
Both backends carry a `Tokenize` helper on `.tok` for this:

```python
from interp_engine import load_model

model = load_model("google/gemma-2-2b-it", backend="eager")
prompt = model.tok.apply_chat_template([{"role": "user", "content": "Hi"}])
token_ids = model.tok.apply_chat_template([{"role": "user", "content": "Hi"}], tokenize=True)
```

`apply_chat_template` raises `NoChatTemplateError` when the model has no chat format at all, rather
than inventing one it was never trained on; `model.tok.has_chat_template()` asks first.

A few checkpoints ship no Jinja `chat_template` because they define their format in Python instead —
DeepSeek-V4 carries an `encoding/encoding_dsv4.py` in the repo, beside the weights, and a Jinja
template could not express its other half (`parse_message_from_completion_text`). The engine
downloads and imports that file rather than vendoring a copy of it, so those models render chat
through the same three calls above, and `has_chat_template()` says yes. Reading
`tokenizer.chat_template` directly is what gets this wrong: it is `None` for a model that renders
chat perfectly well. Loading the file is remote code execution, so it needs `trust_remote_code=True`;
without it the model still loads and chat is simply unavailable.

`model.tok.accepted_template_kwargs([...])` reports which optional controls (`enable_thinking`,
`reasoning_effort`) this model actually reads, whichever of the two renders it. Adding a family means
one entry in `chat_formatters.CODE_CHAT_FORMATS`.

To attribute *tokens* to messages there are two methods, and the difference matters. `message_spans`
gives per-token role, channel and section (`header` / `content` / `footer`), leaving the trailing
generation scaffold owned by no message — use it to read or display structure. A system turn the
template injects on its own (Llama's knowledge-cutoff preamble, Qwen2.5's default persona) is
tagged `role="system"` with `message_index=None`, so it can be shown as its own turn. `message_partition`
gives one contiguous `[start, end)` span per message that together cover every token, which is what
mean-pooling activations per turn needs:

```python
token_ids, spans = model.tok.message_partition([{"role": "user", "content": "Hi"}])
per_turn = [acts[start:end].mean(0) for start, end in spans]
```

Only `message_partition` is correct for a code-rendered model. Computing the same spans by rendering
growing message prefixes and taking length deltas assumes appending a message only appends tokens;
DeepSeek-V4 rewrites earlier turns once a later user turn exists (it drops their reasoning), so the
deltas land in the wrong places and still look like a partition.

## Capture while generating

`capture_generation` runs a generation and captures at prompt *and* generated positions:

```python
from interp_engine import load_model


async def capture_generation():
    model = load_model("google/gemma-2-2b-it")
    await model.warmup()
    token_ids = model.to_tokens("The capital of France is")[0].tolist()

    completion, acts = await model.capture_generation(token_ids, ["resid_post.10"], max_tokens=8)
    print(completion.text, completion.token_ids)
    await model.shutdown()
```

The captured row count is `len(prompt) + len(generated) - 1`, one short of the total, because the
final sampled token is never fed back through the model. That is autoregression, not a backend quirk.

`capture_generation_stream` is the same call as a stream of `(new_rows, token_ids)`: the rows
captured since the last yield, and every id sampled so far. Concatenating the rows gives
`capture_generation`'s tensors. How often it yields is the backend's — vLLM yields as its decode-time
capture drains, so a read-out can follow the generation token by token; eager yields once, at the
end. A consumer pairs a position with its id itself, and has both only once each has arrived.

```python
async for new_rows, token_ids in model.capture_generation_stream(token_ids, ["resid_post.10"], max_tokens=8):
    ...
```

## Probes and SAE encoders

A probe or an SAE encoder is a set of directions read at one point: `nonlinearity(rows @ vectors.T +
bias)`. `DirectionSet` holds exactly that, and `project` reads any number of them in one forward, on
either backend. On vLLM the worker projects its own rows, so what crosses the process boundary is
`[n, k]` values rather than `[n, d_model]` activations. For a wide SAE, `project_top` (below) sends
only each token's strongest features.

```python
from interp_engine import linear_probe, load_model, load_sae, sae_encoder


async def read_probes(clf, scaler):
    model = load_model("google/gemma-2-2b-it")
    await model.warmup()
    token_ids = model.to_tokens("The capital of France is")[0].tolist()

    # A scikit-learn LogisticRegression trained on StandardScaler'd resid_post.10 rows. The scaler is
    # folded into the vectors and bias, so the set reads raw rows and gives decision_function's logit.
    probe = linear_probe("resid_post.10", clf.coef_, clf.intercept_, mean=scaler.mean_, scale=scaler.scale_)
    # An SAE saved in SAELens's format (cfg.json + sae_weights.safetensors), from the Hub or a directory.
    sae = load_sae("some-org/some-saes", "blocks.10.hook_resid_post", model=model)

    logit, features = await model.project(token_ids, [probe, sae])
    print(logit.shape, features.shape)  # [6, 1], [6, d_sae]: float32, one row per prompt token
    await model.shutdown()
```

What each builder folds in, so the set reads what the original reads:

| Builder | Takes | Reads |
| --- | --- | --- |
| `linear_probe(point, weight, bias, mean=, scale=)` | `[width]` or `[k, width]` weights, numpy or torch | `((x - mean) / scale) @ weight.T + bias`, the logit; pass `nonlinearity="relu"` for a ReLU probe |
| `sae_encoder(point, W_enc, b_enc, b_dec=, threshold=, k=)` | `W_enc` as `[width, d_sae]` | `act((x - b_dec) @ W_enc + b_enc)`: ReLU, JumpReLU with `threshold`, TopK with `k` |
| `load_sae(path_or_repo, folder, model=)` | a SAELens-format directory or Hub repo | a standard, JumpReLU or TopK SAE, at the point its `hook_name` names |
| `from_saelens(sae, model=)` / `load_saelens(release, sae_id, model=)` | an SAE SAELens loaded, or a release it can load | the same, through SAELens; needs `pip install sae-lens` |

The activations are SAELens's own: JumpReLU is `relu(pre) * (pre > threshold)`, and TopK keeps each
row's `k` largest pre-activations through a ReLU and zeroes the rest. A TopK SAE trained with
`rescale_acts_by_decoder_norm` has its decoder norms folded in. An encoder no single matrix can hold —
gated, per-row `layer_norm` or `constant_norm_rescale` input normalization, a single-head `hook_z` —
is refused with the reason rather than approximated.

**Pass `model=` when loading an SAE.** The SAE names its point with a TransformerLens hook string, and
`sae_hook_to_point` translates it; two of those names mean different tensors on sandwich-norm
families, and only the model can say which (see [AGENT_INTEGRATION.md](AGENT_INTEGRATION.md#migration-recipes)).
Or say where it reads yourself with `point=`.

Several sets at one point share one capture, and the values come back in the order the sets were
given. Steering applies as it does to `capture`: pass `steering_spec=`, or call inside a `steer()`
block, and every set reads the steered forward.

### Only the strongest features

An SAE's `[n, d_sae]` float32 values can outweigh the activations they came from: 16k features
are 64 KB a token, against 4.6 KB for a 2304-wide bf16 row. A feature dashboard needs only the few
features that fire on each token, so `project_top` returns those: per set, a `TopProjection` of
`ids` (int64, which directions) and `values` (float32), each `[n_prompt_tokens, min(top_n, k)]`,
largest first. On vLLM the worker projects and selects, so only `top_n` values and ids per token
cross the process boundary.

```python
async def top_features(model, sae, token_ids):
    (top,) = await model.project_top(token_ids, [sae], top_n=32)
    for position, (ids, values) in enumerate(zip(top.ids, top.values)):
        print(position, [(int(i), round(float(v), 2)) for i, v in zip(ids, values) if v > 0])
```

Rows with fewer than `top_n` nonzero values come back with zeros at the end; ties are ordered as
`torch.topk` orders them. It covers one prompt's forward; over a generation, use
`project_generation` and select on your side.

### Over a generation

`project_generation` is `capture_generation` with the projection applied, and returns a
`ProjectedGeneration`: the generated `token_ids`, and per set `[len(prompt) + len(generated) - 1, k]`
values — one short of the total, for the same reason as above.

```python
got = await model.project_generation(token_ids, [probe, sae], max_tokens=16)
print(model.to_string(got.token_ids), got.values[0][:, 0])
```

`project_generation_stream` yields one `ProjectionStep` per position, in order: `token_id` is the
token at that position, `next_token_id` the one after it — which is how each generated token arrives —
`is_generated`, and per set a `[k]` tensor. On vLLM the sets are sent to the worker once and each step
is yielded as soon as its rows and its next token have both landed, so a probe can be watched token
by token. Eager does the same inside its own decode loop: each forward reads the sets' points for its
new rows and projects them there, so it never holds the full activations either.

```python
async for step in model.project_generation_stream(token_ids, [probe], max_tokens=32):
    if step.position >= len(token_ids) - 1:  # this position's forward sampled next_token_id
        print(model.to_string([step.next_token_id]), float(step.values[0][0]))
```

The server serves both: `POST /v1/project` for a prompt, and `POST /v1/project/generate` for a
generation, as an NDJSON stream of steps or, with `"stream": false`, the whole thing at once. A set on
the wire is `{point, vectors, bias, nonlinearity, threshold, k_active}`, tensors as payloads or lists.

## Capture through a LoRA adapter

On the vLLM backends, a request can run through a PEFT LoRA adapter, so every point it captures
reads the adapted model. Build the engine with `max_lora_rank=` (at least the adapter's rank), then
pass the adapter's local directory as `lora_path=`:

```python
from huggingface_hub import snapshot_download

from interp_engine import load_model


async def adapted_capture():
    model = load_model("Qwen/Qwen3-8B", backend="vllm", max_lora_rank=64)
    await model.warmup()
    adapter = snapshot_download("adamkarvonen/Qwen3-8B-taboo-gold_50_mix")
    token_ids = model.to_tokens("What is the secret word?")[0].tolist()

    adapted = await model.capture(token_ids, ["resid_post.24"], lora_path=adapter)
    base = await model.capture(token_ids, ["resid_post.24"])  # same engine, base weights
    await model.shutdown()
```

- `capture`, `capture_resid_post`, `capture_generation`, `capture_generation_stream`,
  `generate_steps` and `generate_full` all take `lora_path`. A request without it runs the base
  weights, exactly as on an engine with no adapters.
- `max_loras=` (default 1) is how many different adapters one batch may hold. Requests for other
  adapters wait their turn, so raise it when one engine serves several adapters at once.
- An engine built without `max_lora_rank` refuses `lora_path` with a `ValueError` before it sends
  anything.
- The eager backend does not take `lora_path`. Merge the adapter into the weights with PEFT instead.

[`benchmarks/lora_capture_parity.py`](../benchmarks/lora_capture_parity.py) checks these reads against
HF transformers with the adapter merged by PEFT.

## Steer

A steering spec is backend-agnostic: build one and either backend can apply it.

```python
import torch

from interp_engine import AddSpec, LayerSteeringSpec, SteeringSpec, load_model


async def steer_generation():
    model = load_model("google/gemma-2-2b-it")
    await model.warmup()

    vector = torch.randn(model.d_model)
    vector /= vector.norm()
    spec = SteeringSpec(layers={10: LayerSteeringSpec(operations=[AddSpec(vector=vector, scale=4.0)])})

    token_ids = model.to_tokens("The capital of France is")[0].tolist()
    _, acts = await model.capture_generation(token_ids, ["resid_post.10"], steering_spec=spec)
    await model.shutdown()
```

Steering is applied at each named layer's `resid_post`. `AddSpec` adds `scale * vector`; with
`normalize=True` the vector is made unit length first, so `scale` is the length added;
`OrthogonalDecompSpec` rescales only the component along `vector`, keeping the orthogonal part. Note
that passing `steering_spec=` to a capture means the activations come from the *steered* forward —
not from a second, unsteered one.

`SteeringSpec(point=...)` writes somewhere other than `resid_post`, which a hyper-connection trunk
needs rather than merely allows: DeepSeek-V4 carries four parallel residual streams, so `resid_post`
there names a stack no sublayer reads and the engine refuses it. What a steering vector wants on such
a trunk is `attn_stream_collapse` or `mlp_stream_collapse` — the one `d_model` vector each sublayer is
actually handed — or `resid_streams` with `stream=k` to write one row of the stack. A point that cannot
be written is refused on this side of the wire, with the reason: the mHC write and mix coefficients are
the hyper-connection's parameters rather than activations, and an additive edit to a doubly stochastic
matrix leaves it neither stochastic nor a mixture of anything.

A spec names one point. To steer several points, give a list of specs wherever a spec is taken:
`steering_spec=`, `steer()`, and the server's `steering` field. `SteeringSpec.at` makes a spec from an
address:

```python
from interp_engine import AddSpec, ProjectionCapSpec, SteeringSpec

specs = [
    SteeringSpec.at("resid_post.10", AddSpec(vector=vector, scale=4.0)),
    SteeringSpec.at("mlp_out.12", ProjectionCapSpec(vector=other, max=2.0)),
]
_, acts = await model.capture_generation(token_ids, ["resid_post.10"], steering_spec=specs)
```

The ops apply in list order. Two ops at the same site compose: each reads what the one before it
wrote. Each op checks its vector when it is made. It refuses inf or nan, and it refuses a zero vector
if the op uses only the direction or normalizes it.

Three more ops are the lens's interventions: `NormScaledAddSpec` adds `strength * ‖h‖ * vector`
(`normalize=True` makes `vector` unit length), capped at `max_fraction * ‖h‖`, so one strength
means the same fraction of the residual at every layer; `AblateSpec` removes the component along `vector`; `SwapSpec` moves that component onto
`target`. `SubspacePatchSpec` takes a `(2, d_model)` pair of directions and exchanges the residual's
two coordinates in their span — oblique coordinates `V⁺h`, so the pair need not be orthogonal —
leaving everything orthogonal to the span alone; `coeff` scales the exchanged coordinates (1 is the
plain swap). All seven ops are applied by every backend from the same arithmetic — `steer_delta` is one
function per method, and the vLLM worker computes it too.

The same spec also works as a **context**, which is the form the sync free functions pick up. Every
forward inside the block is steered, on either backend:

```python
from interp_engine import capture_generation, generate_stream, load_model, steer

model = load_model("google/gemma-2-2b-it")
tokens = model.to_tokens("The capital of France is")

with steer(model, spec):
    completion, acts = capture_generation(model, tokens, ["resid_post.10"], max_tokens=8)
    for step in generate_stream(model, tokens, max_tokens=8):
        print(step.token_str, end="")
```

On vLLM the block registers the steer against each request it opens rather than installing a global
hook, so a request co-batched with yours is unaffected. (`set_steering` is the global form, and is
single-request use only for exactly that reason.)

The block can leave positions alone. `position_mask=[0]` (or `SteerMask.SPECIAL_TOKENS`) skips those
prompt positions; `generated=False` confines the steer to the prompt, so generated tokens show what a
steered prompt does downstream without being written themselves. Eager needs `prompt_token_ids` for
the second, since its hooks see rows rather than tokens. Both scopes reach every capture and
generation on every backend; on vLLM the request carries them to the worker, which skips the masked
prompt rows on the prefill and leaves decode steps alone under `generated=False`.

```python
with steer(model, spec, prompt_token_ids=ids, position_mask=[0], generated=False):
    completion, acts = await model.capture_generation(ids, ["resid_post.10"], max_tokens=8)
```

The eager backend also takes the lower-level `SteerSpec` list the spec compiles to, which the block
refuses on vLLM — a list of those carries no layer grouping for the worker to register:

```python
import torch

from interp_engine import SteerSpec, load_model, steer

model = load_model("google/gemma-2-2b-it", backend="eager")
with steer(model, [SteerSpec(vector=torch.zeros(model.d_model), layer=10, coeff=1.0)]):
    pass  # any forward inside here is steered
```

## MoE expert neurons

Five points describe what a mixture-of-experts block did with each token: `expert_indices` and
`expert_weights` (the router's top-k), `expert_act` (each picked expert's hidden neurons, one row
per routing slot, `[tokens, top_k, d_expert]`), and the two projections that activation is computed
from, `expert_gate` and `expert_up` (same shape). vLLM's fused kernel never returns any of them, so the
worker rebuilds them at the MoE block from the block's own input and weights.

| | eager | vLLM (`enforce_eager`) | `vllm-static` (graphs) |
|---|---|---|---|
| `expert_indices`, `expert_weights` | read off the router | rebuilt at the block | rebuilt in an eager break |
| `expert_act` capture | rebuilt at the experts module | rebuilt at the block | rebuilt in an eager break |
| `expert_gate`, `expert_up` capture | rebuilt at the experts module | from `expert_act`'s rebuild | from `expert_act`'s rebuild |
| `expert_act` steering | correction at the experts' output | correction at the block's output, per request or global (`set_steering`) | refused (steer on `vllm`) |
| `expert_gate`, `expert_up` steering | refused (capture-only) | refused | refused |
| looped trunks (Inkling 2) | per visit | per visit | per visit |

```python
from interp_engine import load_model
from interp_engine.expert_neurons import (
    capture_expert_neurons, capture_experts, expert_neuron_steering, expert_shape, flat_neuron_ids, neuron,
)

model = load_model("thinkingmachines/Inkling-2-Mini", backend="vllm", enforce_eager=True)
layers = capture_experts(model, token_ids, [6, 18, 30])   # visits: layer 6 on passes 0, 1, 2
d = layers[30]
d.indices.shape, d.acts.shape    # [T, 8], [T, 8, 1152]
neuron(d, expert=17, unit=301)   # [T], 0 where the token did not route to expert 17
flat_neuron_ids(d.indices, 1152) # [T, 8, 1152] flat ids (expert * d_expert + unit) aligned with d.acts

# Only the neurons a dashboard shows: selected on the worker, [T, 2] per layer.
picked = capture_expert_neurons(model, token_ids, {30: [(17, 301), (90, 5)]})

# Ablate one neuron and read what it changes downstream.
spec = expert_neuron_steering(30, expert=17, unit=301, shape=expert_shape(model, 30), scale=0.0)
cache = model.capture(token_ids, ["resid_post.31"], steering_spec=spec)
```

The points are ordinary addresses too: `capture(model, tokens, ["expert_act.12"])` returns
`[batch, pos, top_k, d_expert]` on either backend. On a looped trunk the layer is the *visit*. On
vLLM, use `enforce_eager=True` for `backend="vllm"` (as for every hooked capture), or declare the
points in `static_points` on `backend="vllm-static"`.

**The dense layout.** A neuron dashboard that numbers one layer's neurons flat reads `expert_act` as
`[T, n_experts * d_expert]`: neuron `expert * d_expert + unit`, zero for every expert the token was not
routed to (`to_dense(d, n_experts)` builds it; 147,456 columns per layer on Inkling-2-Mini, 128 × 1152).
The value is the expert's activation *before* the routing weight: the block's output is
`Σ_s w[t,s] · W2[e_s] @ act[t,s]`, so `expert_weights` is applied after, not folded in. On a looped
trunk the layer index is the visit (Inkling-2-Mini: 0-47), the same numbering every other point uses.

**Gate and up.** `expert_gate` and `expert_up` are the two halves of the experts' first GEMM, split by
the family's own layout (gate rows then up rows, or interleaved on gpt-oss and Inkling 2), before any
clamp or softcap: `expert_act = act(expert_gate, expert_up)` with the family's activation, `act(g) * u`
for SiLU / GELU, gpt-oss's clamped SwiGLU, Inkling's `softcap(g, 4) * sigmoid(g) * softcap(u, 25)`. In
each of those the activation is positive exactly where the gate is, so a dashboard that counts a neuron
only "where its gate is open" filters on `expert_gate > 0`:

```python
cache = model.capture(token_ids, ["expert_indices.24", "expert_act.24", "expert_gate.24"])
open_acts = cache["expert_act", 24] * (cache["expert_gate", 24] > 0)
```

They come from the same rebuild as `expert_act` (one GEMM per routed expert, whichever of the three are
asked for) and cost its memory again each. They are the unsteered pre-activations: a steer of
`expert_act` acts after them, and they cannot be steered themselves.

**Steering.** `expert_act` is written through the down projection rather than in place. The block's
output is linear in each slot's activation, so an edit `act → act + δ` adds exactly
`scale · Σ_s w[t,s] · W2[e_s] @ δ[t,s]`, which a hook adds to the block's output. The edit is any steer
method on the flat `n_experts × d_expert` basis: `scale=c` (0 ablates), `add=v`, `clamp=(lo, hi)`.
Only tokens routed to that expert change. The routing points cannot be steered, because the kernel
reads the routing after any hook could edit it. Steering a neuron matches editing its column of the
down projection in the checkpoint, to 1e-2 on vLLM (TF32) and 1e-4 on eager.

On vLLM the same spec also installs globally, for every request until `clear_steering`:

```python
from interp_engine import steering_spec_to_worker_specs


async def ablated_everywhere(model, spec, token_ids):  # the async VLLMModel
    await model.set_steering(steering_spec_to_worker_specs(spec))
    try:
        return await model.generate_text(token_ids, max_tokens=32, temperature=0.0)
    finally:
        await model.clear_steering()
```

It is the per-request write applied to every row: the same ops, limits and refusals. A capture of
`expert_act` there reads the steered activation, and a per-request steer at the same layer reads that
and adds its own change on top.

**Which checkpoints.** The rebuild reads the experts' weights from the block when they are
unquantized, and from the checkpoint's safetensors otherwise. Each format has its own decoder
(`vllm_capture/expert_weights.py`):

* ModelOpt NVFP4 and MXFP8 (Inkling 2)
* MXFP4 (gpt-oss)
* block FP8 (`weight_scale_inv`)
* GPTQ v1 / v2, with act-order, at the width each layer's shapes say (mixed-precision exports)
* AWQ
* AutoRound (`quant_method: auto-round`): its `auto_gptq` and `auto_awq` packings through the GPTQ and
  AWQ decoders, its MX exports through the compressed-tensors ones
* compressed-tensors: int4 / int8 packed, FP8 / INT8 with any scale shape, NVFP4, MXFP4 and MXFP8
* per-expert ModelOpt NVFP4
* bitsandbytes NF4 / FP4 (with or without double quantization) and LLM.int8, and HQQ (1-8 bit, either
  axis), as transformers saves them
* bf16

The quantization method vLLM picked, its kernel and the GPU do not matter. vLLM 0.35 itself loads
none of bitsandbytes, HQQ or GGUF, so those decoders matter only to a build that does; they are
tested against the libraries' own dequantizers on CPU. GGUF is refused by name, and any other format
before a request is sent, with the tensors found. `model.points()` lists a point only where the loaded
checkpoint serves it.

**Limits.**

* **Parallelism.** Tensor and expert parallel are served: each rank reads every expert. Data, context
  and sequence parallel MoE are refused, because a rank sees only some tokens. Inkling 2 is served on
  one GPU.
* **Precision.** The activation is the bf16 activation of the deployed weights. Kernels that also
  quantize activations (FP8, NVFP4, Inkling 2 on Blackwell) are not matched bit for bit. On Ada and
  Hopper, Inkling 2's kernels keep activations in bf16 and the rebuild matches to bf16 rounding:
  [PERFORMANCE.md](PERFORMANCE.md#moe-expert-neurons) has the numbers.
* **`vllm-static` steering** of `expert_act` is refused; steer on `backend="vllm"`. Static reads use
  `cudagraph_mode=PIECEWISE`, which the engine sets. On a trunk the engine pins to decode-only graphs
  (an unmeasured recurrent mixer -- Mamba v1, RecurrentGemma -- or an unclassified block kind;
  GatedDeltaNet, Mamba2 and LFM2's short-conv trunks are measured and keep their graphs) they are **prompt only**: prefill runs eagerly there, so
  `capture()` reads the expert points as the hooked engine does, but a decode step replays a full
  graph without the rebuild and its expert rows are refused. Capture generated tokens' expert points
  on `backend="vllm"`.
* **Activations** outside SiLU, GELU, GELU-tanh, gpt-oss's SwiGLU and Inkling's SiTU are refused.
* **Shared experts** (Qwen2-MoE, DeepSeek) are not in the decomposition. They are an ordinary dense
  MLP.
* **Prefix caching** must be off for the request (the client does this), or cached prompt tokens never
  reach the block.

## Read the residual out through the unembed

`decode_residuals` sends `[n_rows, d_model]` through the model's real `final_norm` and `lm_head`:

```python
from interp_engine import load_model


async def logit_lens():
    model = load_model("google/gemma-2-2b-it")
    await model.warmup()
    token_ids = model.to_tokens("The capital of France is")[0].tolist()

    acts = await model.capture(token_ids, ["resid_post.10"])
    residuals = next(iter(acts.values()))
    logits = await model.decode_residuals(residuals)  # [n_rows, vocab]
    print(model.to_string(logits[-1].argmax().item()))
    await model.shutdown()
```

The **method** normalizes across backends: it applies the model's configured
`final_logit_softcapping` when it has one, so do not apply it yourself. The sync **free function**
`interp_engine.decode_residuals` is the eager-only one and returns raw logits, taking `softcap`
explicitly. Two different contracts, deliberately — see
[ARCHITECTURE_QUIRKS.md](ARCHITECTURE_QUIRKS.md#vllm-compute_logits-is-not-a-bare-unembed) for why
the vLLM path can never hand back a bare unembed.

## What a direction does to the logits

An SAE feature's decoder row, a probe or a steering vector is a *direction*, not a residual, and the
question for it is which tokens it pushes up and down. `direction_logits` answers that through the
**folded unembed**: the final norm's gain folded into the head, as TransformerLens folds it into
`W_U` at load.

```python
sync = sync_model(model)
weights = sync.direction_logits(sae_decoder_rows)  # [k, vocab] float32, on the CPU
ends = sync.direction_logits_topk(sae_decoder_rows, 10, center_vocab=True)
ends.top_ids, ends.top_values  # [k, 10] each, largest first; bottom_ids / bottom_values likewise
```

It computes `(center(d) * gain) @ W_U^T`. `gain` is the final norm's effective per-dimension scale
(`1 + weight` on the offset RMSNorms of Gemma and Qwen 3.5), and `center` removes the mean on a
LayerNorm, which the norm would. Nothing else is applied: no bias, no softcap or logit scale, and no
`1 / rms`, which depends on the residual a direction is added to and is the same for every token. So
these are logit *weights*, for ranking and comparing tokens; `decode_residuals` is what gives the
logits of an actual residual.

Leaving the gain out (`d @ W_U^T` on the raw head) ranks tokens by the wrong dimensions wherever the
gain is uneven. On GPT-2 it puts `" the"`, `","` and `" and"` at the bottom of almost every SAE
feature. `final_norm_fold()` returns the gain and whether the norm centers, for a caller that holds
`W_U` itself. On vLLM the norm is in the worker, and `direction_logits_topk` reduces there, so only
`[k, top_n]` crosses back; `direction_logits` sends the whole `[k, vocab]`.

## Lifecycle

`await model.shutdown()` releases device memory and is idempotent. **It is required before loading a
second model in the same process on vLLM**, whose KV cache lives in a child process that dropping a
Python reference does not reap.

Capability questions are answerable before `warmup()`, because they read configuration rather than
running anything:

```python
from interp_engine import load_model

model = load_model("google/gemma-2-2b-it", backend="eager")
print(model.grad_support.through_forward)   # can gradients cross the forward?
print(model.residual_basis.n_streams)       # how many residual streams this trunk carries
```

## Without an event loop

The async surface exists so one caller can hold either backend, but a notebook or a script does not
want it. The sync free functions are the same call on both backends — they dispatch on the model you
hand them, so switching backend is the `backend=` argument and nothing else:

```python
from interp_engine import capture, capture_attention, capture_generation, generate_stream, load_model

model = load_model("openai-community/gpt2", backend="eager")  # or backend="vllm"
tokens = model.to_tokens("The capital of France is")

cache = capture(model, tokens, ["resid_post.5"])
completion, gen_cache = capture_generation(model, tokens, ["resid_post.5"], max_tokens=8)
attn = capture_attention(model, tokens, [5])                  # {5: {"scores", "probs", "value"}}
for step in generate_stream(model, tokens, max_tokens=8, n_logprobs=5):
    print(step.token_str, step.logprobs, end="")
```

`capture` and `capture_generation` return a `Cache`, which keeps the batch dimension and
accepts either an `Address` or its string form on lookup. `generate_stream` yields a `GenStep` per
token, which is richer than the text deltas the protocol's streaming method gives you.

`capture` also takes a padded batch with its `attention_mask`, on both backends. Each row
counts its positions from 0 at its first real token, as HF `generate` does, so a left-padded row
gives the same values as the prompt alone. `position_ids_from_mask(mask)` returns those positions.
Do not read values at masked positions: eager computes them from pad tokens, and vLLM fills them
with zeros. On vLLM each row is a separate request, and `position_ids` is refused unless it equals
those positions.

`capture(..., stop_early=True)` on eager ends the forward once the last requested point is read:
the layers after the deepest point, the final norm and the LM head never run, and every captured
tensor is the full pass's bit for bit. Use it when you want activations and not logits (an SAE
dashboard, a probe dataset): read at the middle layer of Llama-3.2-1B, a 32x128 batch takes 84 ms
instead of 182 ms on an RTX 5090.
`cache.output` is then `None`. On a looped trunk (Inkling 2) it stops after the last requested
*visit*. It is refused with `attn_probs` and `attn_scores`, which are not read off a module
boundary; vLLM ignores it, since a vLLM step computes the whole model for every request it batches.

`load_model` on eager still returns a model whose *methods* are async, and calling one from sync code
is the thing these functions save you from. When you want a method rather than a free function, wrap
the model once:

```python
from interp_engine import load_model, sync_model

sync = sync_model(load_model("meta-llama/Llama-3.1-8B", backend="vllm"))
sync.warmup()
logits = sync.decode_residuals(sync.capture(token_ids, ["resid_post.10"])["resid_post.10"])
sync.shutdown()
```

`sync_model` mirrors every method on the protocol, runs them on one background event loop per model,
and is cached, so calling it twice on the same model hands back the same facade. It refuses rather
than deadlocks if you call it from inside a running loop — in that case `await` the method directly.

### One vLLM model, one event loop

A vLLM model is bound to whichever loop first built its engine, because that is where `AsyncLLM`
keeps its output handler and its per-request futures. Awaiting it from a second loop raises
`ForeignEventLoop`. This matters most to servers: initialize on the loop that will serve requests,
not on a throwaway one. In particular `asyncio.run(startup())` closes its loop on the way out, so an
engine built inside it is unusable by the time the first request arrives — and before this refusal
existed, that request simply never returned. `sync_model` is the other safe answer, since it holds
one loop for the model's whole life. `shutdown()` is exempt and can be called from anywhere, so
teardown always has a way to reap the child process.

### Two things are not portable, and both say so

- **`GenStep.logits`** is filled in on eager and `None` on vLLM, whose sampler runs in a worker that
  never ships the tensor out. Ask for `n_logprobs=k` instead, which both backends honor.
- **The free `decode_residuals`** is eager-only, because it returns *raw* logits and vLLM's unembed
  applies the family's softcapping inside the worker. `sync_model(model).decode_residuals(...)` is the
  portable one; it applies the softcapping on both, so the two are comparable.

Everything else either works on both or raises `CapabilityUnsupported` naming the capability, why
this backend cannot serve it, and what to call instead. `interp_engine.CAPABILITIES` is that table if
you want to read it up front.

---

Next: [PORTING.md](PORTING.md) if you are coming from TransformerLens, nnsight or nnterp;
[AGENT_INTEGRATION.md](AGENT_INTEGRATION.md) for the rules an automated migration needs;
[PERFORMANCE.md](PERFORMANCE.md) for the vLLM speed/feature tradeoffs.

[← back to the interp-engine README](../README.md)
