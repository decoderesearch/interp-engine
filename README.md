# interp-engine

<p align="center">
  <img src="https://neuronpedia.s3.amazonaws.com/site-assets/ielogo.png" alt="interp-engine logo, a magnifying glass where the handle is a rocket" width="160">
</p>
<p align="center">
  🔗 <a href="https://interp-engine.org"><strong>interp-engine.org</strong></a>
</p>
<p align="center">
  <a href="https://github.com/decoderesearch/interp-engine/actions/workflows/engine-tests.yml"><img src="https://github.com/decoderesearch/interp-engine/actions/workflows/engine-tests.yml/badge.svg?branch=main" alt="CI status"></a>
  <a href="https://pypi.org/project/interp-engine/"><img src="https://img.shields.io/pypi/v/interp-engine.svg" alt="PyPI version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/pypi/l/interp-engine.svg" alt="Apache-2.0 license"></a>
  <a href="https://join.slack.com/t/opensourcemechanistic/shared_invite/zt-3z9o0hxjl-MDX9pbATO2qESOazNDLpdQ"><img src="https://img.shields.io/badge/Slack-Open%20Source%20Mechanistic%20Interpretability-4A154B?logo=slack&logoColor=white" alt="Join the Slack"></a>
</p>

`interp-engine` is an interpretability engine that is fast, standardized (41 'points'/addresses across architectures), and easy to use and debug. It powers all of [Neuronpedia](https://neuronpedia.org)'s inference and is checked for accuracy against HF Transformers and other engines.

<p align="center">
  <img src="https://neuronpedia.s3.amazonaws.com/site-assets/ie-benchmark.gif" alt="benchmark between ie and transformers" width="100%">
</p>
<p align="center">
  <img src="https://neuronpedia.s3.amazonaws.com/site-assets/toks.png" alt="Tokens per second while capturing and generating: eager against IE-vLLM and IE-vLLM-static on qwen3.8-27b and deepseek-v4-flash-0731, 8 requests in flight" width="100%">
</p>
<p align="center">
  <img src="https://neuronpedia.s3.amazonaws.com/site-assets/interp-engine-demo.gif" alt="interp-engine demo gif" width="100%">
</p>

This repo contains:

1. [`validator/`](validator/), which compares/validates it against TransformerLens, and nnsight/nnterp on real architectures.
2. [`visualizer-web/`](visualizer-web/), a "cheat sheet" hosted at [interp-engine.org](https://interp-engine.org) of each 'point' (eg `resid_post.16`), standardized across architectures.
3. [`gpu-sizer/`](gpu-sizer/), which finds the GPU/config you need to fit an interp-engine model (and what performance you'll get), to avoid OOMing while working. [docs](https://interp-engine.org/docs/gpu-sizer) | [API](https://interp-engine.org/docs/gpu-sizer-api)

## Installation

```bash
pip install 'interp-engine[vllm]'  # preferred install: includes vLLM support (CUDA required)
pip install interp-engine          # eager backend only
```

## Simple Usage

```python
from interp_engine import Address, capture, load_model

# VLLM (default): low VRAM, medium speed, every point, chosen per request
model = load_model("Qwen/Qwen3-8B")

# VLLM-STATIC: high VRAM, high speed, only the points you declare (default resid_post)
# model = load_model("Qwen/Qwen3-8B", backend="vllm-static")

# VLLM-GENERATE: fastest, generation only -- no capture, no steering
# model = load_model("Qwen/Qwen3-8B", backend="vllm-generate")

# EAGER: low VRAM, low speed
# model = load_model("Qwen/Qwen3-8B", backend="eager")

point = Address("resid_post", 10)      # or string: "resid_post.10"
cache = capture(model, model.to_tokens("Hello, world"), [point])
cache[point]  # [batch, pos, ...]
```

### Also supported

- **Looped models** (Inkling 2 Mini): each pass through a looped layer gets its own layer index, so `resid_post.20` is layer 8 on its second pass. `model.visit(layer, pass_)` converts. [Details](docs/SUPPORTED_POINTS.md#the-last-seven-rows-need-a-looped-trunk).
- **LoRA adapters** (vLLM): load with `max_lora_rank=` and pass `lora_path=` to a capture or generation call to read the adapted model.
- **Probes and SAE encoders**: `model.project(ids, [probe, sae])` reads linear probes and SAE encoders (ReLU, JumpReLU, TopK) in one forward; `project_generation_stream` gives their values token by token as the model generates. On vLLM the worker applies them, so only the values come back. Load SAEs in SAELens's format with `load_sae`, without installing SAELens. [Details](docs/USAGE.md#probes-and-sae-encoders).

### AI Agents

Add "use interp-engine" to your prompt and let your agent figure it out - everything is fully documented in this repo and open source.

## Supported Points ("Addresses")

`interp-engine` supports 41 standardized points ("Addresses") across architectures: every one of them on the eager backend, 35 of them on vLLM. Check [interp-engine.org](https://interp-engine.org) for the "cheat sheet", or [SUPPORTED_POINTS.md](docs/SUPPORTED_POINTS.md) for a markdown version with the per-backend detail.

## Performance / Speed

vLLM gives `interp-engine` high throughput via concurrency, and `backend="vllm-static"` gives even higher throughput at the cost of higher VRAM usage. Every column below is capture-capable.

<!-- THROUGHPUT:START -->

<!-- Generated by `python -m benchmarks.report_bench`. Do not edit: rerun the sweep. -->

Measured on NVIDIA B200, 512-token prompt, 128 new tokens.

One stream (tok/s):

| model                    | weights | eager | vLLM       | vLLM + static taps |
| ------------------------ | ------- | ----- | ---------- | ------------------ |
| `gemma-2-2b`             | bf16    | 75    | 88 (1.2x)  | **220 (2.9x)**     |
| `qwen3-4b`               | bf16    | 60    | 136 (2.3x) | **313 (5.2x)**     |
| `llama-3.1-8b`           | bf16    | 84    | 163 (1.9x) | **258 (3.1x)**     |
| `qwen3.8-27b`            | bf16    | 25    | 35 (1.4x)  | **63 (2.5x)**      |
| `deepseek-v4-flash-0731` | fp8     | 5.3   | 15 (2.9x)  | **132 (25x)**      |

8 concurrent requests (aggregate tok/s):

| model                    | weights | eager | vLLM          | vLLM + static taps |
| ------------------------ | ------- | ----- | ------------- | ------------------ |
| `gemma-2-2b`             | bf16    | 75    | 675 (9.0x)    | **1,436 (19.2x)**  |
| `qwen3-4b`               | bf16    | 61    | 973 (15.9x)   | **2,219 (36x)**    |
| `llama-3.1-8b`           | bf16    | 81    | 1,187 (14.6x) | **1,755 (22x)**    |
| `qwen3.8-27b`            | bf16    | 24    | 246 (10.3x)   | **408 (17.0x)**    |
| `deepseek-v4-flash-0731` | fp8     | 5.4   | 117 (22x)     | **631 (116x)**     |

<!-- THROUGHPUT:END -->

`backend="vllm-static"` is opt-in, and serves only the tap set it declared — `static_points="auto"` by default, or a list you name. [PERFORMANCE.md](docs/PERFORMANCE.md) has how it works and what it trades; [benchmarks/results-latest.md](benchmarks/results-latest.md) has every figure at full precision, including capture, steering and lens latencies; [benchmarks/README.md](benchmarks/README.md) has how the tables above are rounded.

## Correctness

We verify correctness in two main ways:

1. A test suite that checks results across several models - what each check is designed to catch is in [INTERNALS.md](docs/INTERNALS.md#correctness).
2. A full `validator` comparison engine that checks most hook points across 50+ models, at early, middle and late layers - fully reproducible, with detailed results saved in the git repo at [`validator/`](validator/).

## GPU-Sizer

<p align="center">
  <img src="https://neuronpedia.s3.amazonaws.com/site-assets/gpu-sizer.gif" alt="interp-engine demo gif" width="100%">
</p>

[docs](https://interp-engine.org/docs/gpu-sizer) | [API](https://interp-engine.org/docs/gpu-sizer-api)

Never OOM again - `interp-engine` includes gpu-sizer, an intuitive UI which tells you what GPU(s) and configs you need to get the best performance out of your selected model. For example, [interp-engine.org/sizer/Qwen/Qwen3.6-27B](https://interp-engine.org/sizer/Qwen/Qwen3.6-27B) shows that you can run `Qwen3.6-27B` with interp-engine's vllm-static backend for max speed while keeping it in a single 80GB A100, and have ~160k tokens for the KV Cache.

## Why use an Interpretability Engine instead of building from scratch?

1. **Speed**: Get performance without sacrificing correctness.
2. **Standardization + Verification**: Eliminate ambiguity when referring to points, plus a full test suite included.
3. **Faster Dev / Fewer Tokens Used**: You could spend ten million tokens and have your AI write, test, and make production-ready an interpretability engine. Or you could just `pip install interp-engine[vllm]`.

## Caveats

- **DeepSeek-V2 on transformers older than 5.15.0** captures a wrong attention temperature — the engine warns at load, and upgrading is the fix ([COMPATIBILITY.md](docs/COMPATIBILITY.md)).
- **DeepSeek-V4 on the eager backend needs two flags outside Hopper.** Its FP8 paths reach for `kernels-community/deep-gemm`, which declares a `9.0a` build, and with `kernels` >= 0.16.1 the arch refusal escapes transformers' Triton fallback and kills the first forward. Load with `TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR=1` and `experts_implementation="grouped_mm"`, which transformers [already recommends on B200](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/integrations/finegrained_fp8.py#L252-L254) for an unrelated DeepGEMM accuracy problem. The engine raises `HubKernelUnsupported` naming both; vLLM is unaffected.
- **MXFP4 checkpoints (gpt-oss) need `interp-engine[quant]`**, which the `[vllm]` extra does not include; without it transformers dequantizes them to bf16 at roughly 3x the weights, which can turn a model that fits into one that does not.
- **`gemma-4-26B-A4B-it` on the static vLLM backend needs `VLLM_BATCH_INVARIANT=1` on B200/B300.** On compute capability 10.x, vLLM's own greedy output moves by up to 6.8 nats under the CUDA-graph replay a static set requires, so the taps would report a forward pass vLLM itself gets wrong ([vllm#55238](https://github.com/vllm-project/vllm/issues/55238)). The engine refuses this combination at load and names the flag; capability 9.x and 12.x are bit-identical and unaffected.

Per-architecture structural quirks — which points a family serves and why — are not caveats but facts about the architecture, and live in [ARCHITECTURE_QUIRKS.md](docs/ARCHITECTURE_QUIRKS.md).

## Development / Contributing

Activate the shared git hooks once per clone — they format staged Python, rebuild the generated files, and run CI's static checks before a push. Details in [CONTRIBUTING.md](CONTRIBUTING.md).

```bash
make hooks    # or: git config core.hooksPath .githooks
```

## Contact

Bugs and feature requests belong in [issues](https://github.com/decoderesearch/interp-engine/issues). For anything else: [johnny@neuronpedia.org](mailto:johnny@neuronpedia.org).

## License

Apache 2.0
