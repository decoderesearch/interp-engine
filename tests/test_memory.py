"""Tests for the VRAM estimator.

Weight-free and network-free by design: every model here is a hand-built :class:`ModelMemoryFacts`, so
the whole file runs on a CPU box with no Hub access and no checkpoints. What it cannot check is whether
the arithmetic matches a real card -- that is ``gpu-sizer/verify.py``'s job, and the numbers it
measured are quoted in the assertions that were calibrated against them.
"""

from __future__ import annotations

import dataclasses
import math
import types

import pytest

from interp_engine import memory as mem

GIB = mem.GIB


def facts(
    *,
    n_layers: int = 32,
    d_model: int = 4096,
    n_heads: int = 32,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    vocab_size: int = 128256,
    param_count: int = 8_000_000_000,
    stored_dtype: str = "bfloat16",
    quant_method: str = "",
    on_disk_bytes: int | None = None,
    layer_types: tuple[str, ...] | None = None,
    sliding_window: int | None = None,
    n_residual_streams: int = 1,
    max_position_embeddings: int = 8192,
    intermediate_size: int = 0,
    n_experts: int = 0,
    tied_embeddings: bool = False,
    architecture: str = "TestForCausalLM",
    kv_latent_width: int = 0,
) -> mem.ModelMemoryFacts:
    """A plausible dense GQA model, with knobs for the shapes that behave differently."""
    return mem.ModelMemoryFacts(
        model_id="test/model",
        weights=mem.WeightBytes(
            param_count=param_count,
            on_disk_bytes=on_disk_bytes if on_disk_bytes is not None else param_count * 2,
            stored_dtype=stored_dtype,
            quant_method=quant_method,
            source="test",
        ),
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        v_head_dim=0,
        vocab_size=vocab_size,
        intermediate_size=intermediate_size or d_model * 4,
        kv_latent_width=kv_latent_width,
        n_experts=n_experts,
        layer_types=layer_types,
        sliding_window=sliding_window,
        n_residual_streams=n_residual_streams,
        max_position_embeddings=max_position_embeddings,
        architecture=architecture,
        tied_embeddings=tied_embeddings,
    )


A40 = mem.GPUS["NVIDIA A40"]
H100 = mem.GPUS["NVIDIA H100 80GB HBM3"]


# ------------------------------------------------------------- agreement with the engine


def test_backends_match_load_module():
    """A new backend must be priced, not silently absent.

    `memory` restates `load.BACKENDS` rather than importing it, so that sizing needs neither torch nor
    a model class. This is the check that keeps the copy honest.
    """
    from interp_engine.load import BACKENDS

    assert tuple(mem.BACKENDS) == tuple(BACKENDS)


def test_capture_sizes_match_the_static_ladder():
    """`fit` steps down the same ladder the engine itself steps down, or it recommends a size the engine will reject."""
    from interp_engine.vllm_capture.static import _CAPTURE_SIZES

    assert tuple(mem.CAPTURE_SIZES) == tuple(_CAPTURE_SIZES)


def test_kv_cache_width_matches_the_engine_copy():
    from interp_engine.vllm_capture import static

    for kwargs in (
        {"n_kv_heads": 8, "head_dim": 128},
        {"n_kv_heads": 8, "head_dim": 128, "v_head_dim": 64},
        {"n_kv_heads": 1, "head_dim": 256},
        {"d_model": 4096},
        {"n_kv_heads": 64, "head_dim": 64, "v_head_dim": 128, "latent_width": 576},
    ):
        assert mem.kv_cache_width(**kwargs) == static.kv_cache_width(**kwargs), kwargs


def test_static_dtype_table_is_shared():
    """`static.py` delegates to this module's table; two copies would be a silent 2x."""
    from interp_engine.vllm_capture.static import _dtype_bytes_from_name

    for name in ("bfloat16", "float32", "fp8", "mxfp4", "nonsense", ""):
        assert _dtype_bytes_from_name(name) == mem.dtype_bytes_or_none(name)


# ---------------------------------------------------------------------------- dtypes


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("float32", 4.0),
        ("fp32", 4.0),
        ("bfloat16", 2.0),
        ("float16", 2.0),
        ("fp8", 1.0),
        ("e4m3", 1.0),
        ("mxfp4", 0.5),
        ("nvfp4", 0.5),
        ("int4", 0.5),
    ],
)
def test_dtype_widths(name, expected):
    assert mem.dtype_bytes_or_none(name) == expected


def test_fp4_is_tested_before_fp8():
    """`mxfp4` contains neither `fp8` nor a digit ordering that saves us: order in the table matters."""
    assert mem.dtype_bytes_or_none("mxfp4") == 0.5
    assert mem.dtype_bytes_or_none("nvfp4") == 0.5


def test_unknown_dtype_is_none_not_a_guess():
    assert mem.dtype_bytes_or_none("something-new") is None
    assert mem.dtype_bytes_or_none("") is None
    assert mem.dtype_bytes("something-new") == 2.0


# --------------------------------------------------------------------- weight bytes


def test_eager_float32_default_doubles_a_bf16_checkpoint():
    """The 2x that made the old estimator say a 12B model fits a 24 GiB card."""
    weights = mem.WeightBytes(param_count=12_000_000_000, on_disk_bytes=24_000_000_000, stored_dtype="bfloat16")
    assert weights.bytes_for_load("auto") == 24_000_000_000
    assert weights.bytes_for_load("float32") == 48_000_000_000
    assert weights.bytes_for_load("bfloat16") == 24_000_000_000


def test_mxfp4_logical_param_count_unpacks_the_containers():
    """gpt-oss-20b's real header counts, block scales aside. U8 at one a byte under-states it by 46%."""
    elements = {"BF16": 1_804_459_584, "U8": 9_555_148_800}
    assert mem.logical_param_count(elements, "") == 11_359_608_384
    # To the parameter, what the same model holds as an unquantized bf16 checkpoint.
    assert mem.logical_param_count(elements, "mxfp4") == 20_914_757_184


def _hub_repo(monkeypatch, tensors: dict[str, tuple[str, list[int]]], on_disk: int) -> None:
    """Serve one single-shard repo's header and size, with no network."""
    import huggingface_hub

    infos = {name: types.SimpleNamespace(dtype=tag, parameter_count=math.prod(s)) for name, (tag, s) in tensors.items()}
    counts: dict[str, int] = {}
    for info in infos.values():
        counts[info.dtype] = counts.get(info.dtype, 0) + info.parameter_count
    repo = types.SimpleNamespace(
        parameter_count=counts, files_metadata={"model.safetensors": types.SimpleNamespace(tensors=infos)}
    )
    shard = types.SimpleNamespace(rfilename="model.safetensors", size=on_disk)

    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(huggingface_hub, "get_safetensors_metadata", lambda *a, **k: repo)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", missing)
    monkeypatch.setattr(
        huggingface_hub,
        "HfApi",
        lambda: types.SimpleNamespace(model_info=lambda *a, **k: types.SimpleNamespace(siblings=[shard])),
    )


@pytest.mark.parametrize(
    ("quantization_config", "packed", "params"),
    [
        pytest.param(
            {"quant_method": "compressed-tensors", "config_groups": {"g": {"weights": {"num_bits": 4, "type": "int"}}}},
            {
                "q_proj.weight_packed": ("I32", [64, 8]),
                "q_proj.weight_scale": ("BF16", [64, 2]),
                "q_proj.weight_zero_point": ("I8", [64, 2]),
                "q_proj.weight_shape": ("I64", [2]),
            },
            64 * 64,
            id="compressed-tensors",
        ),
        pytest.param(
            {"quant_method": "nvfp4"},
            {
                "q_proj.weight": ("U8", [64, 32]),
                "q_proj.weight_scale": ("F8_E4M3", [64, 4]),
                "q_proj.weight_scale_2": ("F32", []),
                "q_proj.input_scale": ("F32", []),
                "k_proj.k_scale": ("F32", []),
            },
            64 * 64,
            id="nvfp4",
        ),
        pytest.param(
            {"quant_method": "fp8"},
            {"q_proj.weight": ("F8_E4M3", [64, 64]), "q_proj.weight_scale_inv": ("F32", [1, 1])},
            64 * 64,
            id="fp8",
        ),
        pytest.param(
            {"quant_method": "nvfp4"},
            {
                "experts.w1_weight": ("U8", [4, 64, 32]),
                "experts.w1_weight.scale": ("F8_E4M3", [4, 64, 4]),
                "experts.w1_weight.scale2": ("F32", [4]),
                "experts.w1_weight.original_shape": ("I64", [3]),
                "experts.w1_weight.input_amax": ("BF16", [1]),
            },
            4 * 64 * 64,
            id="nvfp4-nested-under-the-weight",
        ),
        pytest.param(
            {"quant_method": "mxfp4"},
            {"experts.up_proj_blocks": ("U8", [64, 2, 16]), "experts.up_proj_scales": ("U8", [64, 2])},
            64 * 64,
            id="mxfp4",
        ),
        pytest.param(
            {"quant_method": "gptq"},
            {
                "q_proj.qweight": ("I32", [8, 64]),
                "q_proj.qzeros": ("I32", [1, 8]),
                "q_proj.scales": ("F16", [1, 64]),
                "q_proj.g_idx": ("I32", [64]),
            },
            64 * 64,
            id="gptq",
        ),
    ],
)
def test_quantization_metadata_is_not_counted_as_parameters(monkeypatch, quantization_config, packed, params):
    """Scales, zero points and shapes take disk space but are not parameters.

    The dense tensors are real parameters whose names merely contain "scale", and all of them count.
    """
    dense = {
        "embed_tokens.weight": ("BF16", [100, 64]),
        "logit_scale": ("BF16", []),
        "audio.self_attn.per_dim_scale": ("BF16", [128]),
        "layers.0.hc_attn_scale": ("F32", [3]),
        "attn.q_l2_clip.scale": ("BF16", [24, 128]),
        "vision.token_scales": ("BF16", [7]),
        "vision.pool.scales": ("BF16", [5]),
    }
    _hub_repo(monkeypatch, {**dense, **packed}, on_disk=12_345)
    config = types.SimpleNamespace(quantization_config=quantization_config, dtype="bfloat16")
    weights = mem.weight_bytes(config=config, hf_model_id="test/quantized")
    assert weights.param_count == params + 100 * 64 + 1 + 128 + 3 + 24 * 128 + 7 + 5
    # The raw header counts and the bytes on disk still include the metadata.
    assert weights.stored_elements == sum(math.prod(s) for _, s in {**dense, **packed}.values())
    assert weights.on_disk_bytes == 12_345


@pytest.mark.parametrize(
    ("quantization_config", "sidecar", "method", "params"),
    [
        pytest.param({"quant_algo": "NVFP4"}, "", "modelopt nvfp4", 3 * 64 * 64, id="quant_algo"),
        pytest.param(
            {"config_groups": {"g": {"weights": {"num_bits": 4, "type": "float"}}}},
            "",
            "modelopt fp4",
            3 * 64 * 64,
            id="config_groups",
        ),
        pytest.param({}, "nvfp4", "modelopt nvfp4", 3 * 64 * 64, id="sidecar"),
        # Nothing names a width, so the bytes stay counted one each rather than unpacked on a guess.
        pytest.param({"quant_algo": "SOMETHING_NEW"}, "something_new", "modelopt", 2 * 64 * 64, id="unrecognized"),
    ],
)
def test_modelopt_takes_its_width_from_the_algorithm(monkeypatch, quantization_config, sidecar, method, params):
    """`modelopt` is an exporter; `quant_algo` is the format. Mixed precision, as Inkling 2 ships it.

    Two of the three matrices are NVFP4 packed two to a byte, and the third is MXFP8 at one a byte
    with its scales in `U8`, which must not be unpacked as if they were weights.
    """
    packed = {
        "a.w_weight": ("U8", [64, 32]),
        "a.w_weight_scale": ("F8_E4M3", [64, 4]),
        "b.w_weight": ("U8", [32, 64]),
        "b.w_weight_scale": ("F8_E4M3", [32, 8]),
        "c.w_weight": ("F8_E4M3", [64, 64]),
        "c.w_weight_scale": ("U8", [64, 2]),
        "c.w_weight_amax": ("F32", [1]),
    }
    _hub_repo(monkeypatch, {"embed.weight": ("BF16", [10, 64]), **packed}, on_disk=9_999)
    monkeypatch.setattr(mem, "_hub_quant_method", lambda *a, **k: sidecar)
    config = types.SimpleNamespace(
        quantization_config={"quant_method": "modelopt", **quantization_config}, dtype="bfloat16"
    )
    weights = mem.weight_bytes(config=config, hf_model_id="test/modelopt")
    assert weights.quant_method == method
    assert weights.param_count == params + 10 * 64
    # Served as stored, it costs the file size either way.
    assert weights.bytes_for_load("auto") == weights.bytes_for_load("bfloat16", dequantizes=False) == 9_999


def test_modelopt_fp8_already_counted_right_and_still_does(monkeypatch):
    """One parameter a byte is what a bare `modelopt` was read as, so naming fp8 changes no count."""
    _hub_repo(monkeypatch, {"q_proj.weight": ("F8_E4M3", [64, 64]), "q_proj.weight_scale": ("F32", [])}, on_disk=4_100)
    config = types.SimpleNamespace(
        quantization_config={"quant_method": "modelopt", "quant_algo": "FP8"}, dtype="bfloat16"
    )
    weights = mem.weight_bytes(config=config, hf_model_id="test/modelopt-fp8")
    assert weights.param_count == 64 * 64
    assert weights.quant_family() == "fp8"


def test_a_dense_checkpoint_counts_every_tensor(monkeypatch):
    """Without a scheme there is no quantization metadata, whatever a tensor is called."""
    _hub_repo(monkeypatch, {"proj.weight": ("BF16", [8, 8]), "proj.weight_scale": ("BF16", [8])}, on_disk=144)
    config = types.SimpleNamespace(quantization_config=None, dtype="bfloat16")
    assert mem.weight_bytes(config=config, hf_model_id="test/dense").param_count == 72


def test_quantized_checkpoint_prices_both_native_and_dequantized():
    """The MXFP4 trap as arithmetic: 12.8 GiB served natively, ~39 GiB if the kernels are missing."""
    weights = mem.WeightBytes(
        param_count=20_914_757_184,
        on_disk_bytes=int(12.82 * GIB),
        stored_dtype="bfloat16",
        quant_method="mxfp4",
    )
    assert weights.bytes_for_load("auto") == int(12.82 * GIB)
    assert weights.bytes_for_load("bfloat16") / GIB == pytest.approx(38.96, abs=0.01)
    assert (weights.dequantized_bytes() or 0) / GIB == pytest.approx(38.96, abs=0.01)


def test_fp8_scales_beside_a_packed_payload_are_not_unpacked_as_weights():
    """Llama-3.3-70B-FP4's real header counts. Its F8_E4M3 tensors are per-block scales, not weights.

    Unpacking them two-to-a-byte along with the U8 payload invents 4.3e9 parameters that do not
    exist, turning a 70.5e9 model into 79e9. Counted once each it lands at 74.8e9 -- still above the
    truth, which is the safe side for a dequantization estimate, but by 6% rather than 12%.
    """
    elements = {"F32": 960, "BF16": 2_102_665_536, "F8_E4M3": 4_278_190_080, "U8": 34_225_520_640}
    logical = mem.logical_param_count(elements, "nvfp4")
    assert logical == pytest.approx(74.8e9, rel=0.01)
    # An fp8 checkpoint is the other case: there the same tag IS the payload, so it is not doubled.
    assert mem.logical_param_count({"F8_E4M3": 8_000_000_000}, "fp8") == 8_000_000_000


#: DeepSeek-V4-Flash's real header counts, read from its 46 shards. `I8` is the fp4 routed experts
#: packed two to a byte, `F8_E4M3` is the fp8 attention and dense payload, and `F8_E8M0` is the
#: ue8m0 block scales -- every tensor carrying that tag is named `.scale`.
_DSV4_ELEMENTS = {
    "I8": 141_733_920_768,
    "F8_E8M0": 8_858_370_048,
    "F8_E4M3": 6_023_020_544,
    "BF16": 1_415_259_264,
    "F32": 36_168_018,
    "I64": 2_327_040,
}

#: What the Hub reports for the same repo, to the parameter. Reached by a different route -- the Hub
#: unpacks and drops the scales itself -- so agreeing with it is real corroboration.
_DSV4_PARAMS = 290_944_616_402


def test_mixed_precision_experts_unpack_at_their_own_dtype_not_the_schemes():
    """DeepSeek V4 declares `quant_method: fp8` and stores its experts at fp4. Both halves are true.

    Sizing the unpacking off the scheme leaves the byte containers at one parameter each, which reads
    141.7e9 parameters off a 290.9e9 model and halves the figure that prices a dequantizing load.
    """
    assert mem.logical_param_count(_DSV4_ELEMENTS, "fp8", "fp4") == _DSV4_PARAMS
    # Without the field the containers stay packed, which is the bug this pins.
    assert mem.logical_param_count(_DSV4_ELEMENTS, "fp8") < _DSV4_PARAMS / 1.8


def test_compressed_tensors_takes_its_width_from_the_config_groups():
    """`compressed-tensors` is a container; `config_groups.*.weights` says what it packs at.

    Kimi-K2.6 stores 1T of W4A16 experts as 127e9 int32 words. Read as a bare `compressed-tensors`
    they are priced at one byte a parameter, which halves the dequantized size an eager load would
    need and says a node fits that does not.
    """
    kimi = types.SimpleNamespace(
        quantization_config={
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "int", "group_size": 32}}},
        },
        dtype="bfloat16",
    )
    method, _ = mem._quant_method(kimi)
    assert method == "compressed-tensors int4"
    assert mem.scheme_width(method) == 0.5
    elements = {"BF16": 43_902_267_888, "I32": 126_835_891_200}
    assert mem.logical_param_count(elements, method) == 43_902_267_888 + 126_835_891_200 * 8
    assert mem.WeightBytes(param_count=1, on_disk_bytes=1, quant_method=method).quant_family() == "int4"

    fp8 = types.SimpleNamespace(
        quantization_config={
            "quant_method": "compressed-tensors",
            "config_groups": {"group_0": {"weights": {"num_bits": 8, "type": "float"}}},
        }
    )
    assert mem._quant_method(fp8)[0] == "compressed-tensors fp8"
    assert mem.scheme_width("compressed-tensors fp8") == 1.0
    # No groups: the bare container name, at the one-byte width it always had.
    bare = types.SimpleNamespace(quantization_config={"quant_method": "compressed-tensors"})
    assert mem._quant_method(bare)[0] == "compressed-tensors"


def test_ue8m0_block_scales_are_never_counted_as_parameters():
    """`F8_E8M0` is eight bits of exponent and no mantissa, so no weight is stored in one."""
    assert mem.logical_param_count({"F8_E8M0": 8_858_370_048}, "fp8", "fp4") == 0
    assert mem.logical_param_count({"BF16": 1_000, "F8_E8M0": 500}, "") == 1_000


def test_sixty_four_bit_index_tables_are_not_unpacked_as_packed_weights():
    """An `I64` bucket is a rope table or an MTP map, and a 4-bit scheme would multiply it by 16."""
    assert mem.logical_param_count({"I64": 2_327_040}, "fp8", "fp4") == 2_327_040


def test_undeclared_packed_checkpoint_is_recognized_from_its_tensor_dtypes():
    """A checkpoint whose scheme is in no config at all is still legible from its headers.

    nvidia's FP4 exports put the scheme in `hf_quant_config.json` and leave `config.json` with no
    `quantization_config`, so a config-only reader prices a 4-bit 70B as a dense bf16 one.
    """
    packed = {"BF16": 2_102_665_536, "F8_E4M3": 4_278_190_080, "U8": 34_225_520_640}
    assert mem._scheme_from_headers(packed) == "nvfp4"
    assert mem._scheme_from_headers({"F8_E4M3": 8_000_000_000, "BF16": 500_000_000}) == "fp8"
    # A dense checkpoint with a small integer side-table stays dense: the majority rule is the guard.
    assert mem._scheme_from_headers({"BF16": 8_000_000_000, "U8": 1_000_000}) == ""
    assert mem._scheme_from_headers({}) == ""


def test_quant_family_resolves_container_formats_by_evidence_not_by_name():
    """`compressed-tensors` names no width, so the tag it matched on was the repo's own name."""
    fp8 = mem.WeightBytes(
        param_count=8_000_000_000,
        on_disk_bytes=8_000_000_000,
        quant_method="compressed-tensors",
        elements_by_dtype={"F8_E4M3": 8_000_000_000, "BF16": 500_000_000},
    )
    assert fp8.quant_family() == "fp8"
    # MXFP4 stays distinct from NVFP4: it has a dequantize fallback on old cards and NVFP4 does not,
    # so an Ampere card can give real ground truth for one and not the other.
    assert mem.WeightBytes(param_count=1, on_disk_bytes=1, quant_method="mxfp4").quant_family() == "mxfp4"
    assert mem.WeightBytes(param_count=1, on_disk_bytes=1, quant_method="nvfp4").quant_family() == "nvfp4"
    assert mem.WeightBytes(param_count=1, on_disk_bytes=1).quant_family() == ""


def test_vllm_reads_dtype_as_an_activation_dtype_and_keeps_quantized_weights_packed():
    """The same argument means different things to the two loaders, and the gap is 3x.

    To transformers `dtype` is what the weights are materialized in; to vLLM it is the activation
    dtype, and a quantized checkpoint stays packed. Four Neuronpedia pods pass
    `--model_dtype bfloat16` against MXFP4 and FP8 checkpoints for that reason. Pricing them as
    dequantized put gpt-oss-20b at 39.0 GiB rather than 12.8 -- "does not fit an A40" for a
    configuration that fits comfortably.
    """
    gpt_oss = mem.WeightBytes(
        param_count=20_914_757_184, on_disk_bytes=int(12.82 * GIB), quant_method="mxfp4", stored_dtype="bfloat16"
    )
    assert gpt_oss.bytes_for_load("bfloat16", dequantizes=False) == int(12.82 * GIB)
    assert gpt_oss.bytes_for_load("bfloat16", dequantizes=True) / GIB == pytest.approx(38.96, abs=0.01)

    # And the estimator picks the reading by backend rather than making the caller remember.
    model = facts(param_count=20_914_757_184, quant_method="mxfp4", on_disk_bytes=int(12.82 * GIB))
    vllm = mem.estimate(model, A40, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", max_model_len=4096))
    eager = mem.estimate(model, A40, mem.WorkloadSpec(backend="eager", dtype="bfloat16", seq_len=1024))
    vllm_weights, eager_weights = vllm.term("weights"), eager.term("weights")
    assert vllm_weights is not None and eager_weights is not None
    assert vllm_weights.bytes == int(12.82 * GIB)
    assert eager_weights.bytes / GIB == pytest.approx(38.96, abs=0.01)

    # An unquantized checkpoint is unaffected: there the dtype really does set the weight width.
    dense = mem.WeightBytes(param_count=8_000_000_000, on_disk_bytes=16_000_000_000, stored_dtype="bfloat16")
    assert dense.bytes_for_load("float32", dequantizes=False) == 32_000_000_000


def test_asking_for_a_narrower_dtype_than_stored_keeps_the_file_size():
    """A caller asking fp8 of an already-4-bit checkpoint does not get a smaller file."""
    weights = mem.WeightBytes(param_count=20e9, on_disk_bytes=int(12 * GIB), quant_method="mxfp4")
    assert weights.bytes_for_load("mxfp4") == int(12 * GIB)


# ------------------------------------------------------------- quantize on load


def test_every_on_load_scheme_names_its_backends_and_its_refusals():
    """A scheme is one ``load_model`` argument, so each backend either applies it or says why not."""
    for name, scheme in mem.QUANTIZATIONS.items():
        assert scheme.name == name
        assert 0 < scheme.width < 2
        assert scheme.backends
        # The backends the sizer prices; ``auto`` is resolved to one of them before anything is priced.
        for backend in (*mem.VLLM_BACKENDS, "eager"):
            refusal = mem.quantization_refusal(name, backend)
            assert (refusal == "") == scheme.applies_to(backend)
            if refusal:
                # Every refusal names a way forward: another scheme, another backend or another repo.
                assert "quantization=" in refusal or "backend" in refusal or "checkpoint" in refusal
    assert mem.quantization_refusal("", "eager") == ""
    assert "unknown" in mem.quantization_refusal("int3", "vllm")


def test_fp8_on_load_halves_the_linear_layers_and_leaves_the_embeddings_wide():
    """Neither vLLM nor bitsandbytes quantizes the embedding or the unembed.

    On Llama-3.3-70B that pair is 2 x 1.05B parameters, 3.9 GiB that "halve the weights" would count
    away -- and RedHatAI's FP8 export shows the same shape from disk: 67.7 GiB for 70.6B parameters,
    not 65.7.
    """
    llama = facts(param_count=70_553_706_496, vocab_size=128256, d_model=8192)
    stored = llama.weights.bytes_for_load("bfloat16", dequantizes=False)
    fp8 = mem.on_load_weight_bytes(llama, "bfloat16", "fp8", dequantizes=False)
    embeddings = 2 * 128256 * 8192  # two matrices, at two bytes each
    linear = llama.weights.param_count - embeddings
    assert fp8 == linear * 1 + embeddings * 2
    assert fp8 / GIB == pytest.approx(67.7, abs=0.1)
    assert stored - fp8 == linear  # one byte back per linear weight, and nothing per embedding


def test_a_tied_unembed_is_one_matrix_and_is_kept_wide_once():
    """gpt2 and gemma share the unembed with the embedding; counting it twice is 30% of gpt2."""
    untied = facts(param_count=124_439_808, vocab_size=50257, d_model=768, tied_embeddings=False)
    tied = facts(param_count=124_439_808, vocab_size=50257, d_model=768, tied_embeddings=True)
    assert (
        mem.on_load_weight_bytes(untied, "bfloat16", "fp8", dequantizes=False)
        - mem.on_load_weight_bytes(tied, "bfloat16", "fp8", dequantizes=False)
        == 50257 * 768
    )


def test_nf4_carries_its_block_scales():
    """bitsandbytes stores one fp32 absmax per 64 weights: 0.5625 bytes a weight, not 0.5."""
    assert mem.QUANTIZATIONS["bnb-4bit"].width == 0.5 + 4 / 64
    model = facts(param_count=8_000_000_000, vocab_size=128256, d_model=4096)
    nf4 = mem.on_load_weight_bytes(model, "bfloat16", "bnb-4bit", dequantizes=True)
    fp8 = mem.on_load_weight_bytes(model, "bfloat16", "fp8", dequantizes=False)
    assert nf4 < fp8


def test_a_scheme_no_narrower_than_the_checkpoint_changes_nothing():
    """The direction that OOMs: ``fp8`` on a bf16 load halves, on an fp8 or int4 load it must not."""
    shipped = facts(param_count=8e9, quant_method="fp8", on_disk_bytes=8_500_000_000)
    assert mem.on_load_weight_bytes(shipped, "auto", "fp8", dequantizes=False) == 8_500_000_000
    est = mem.estimate(shipped, A40, mem.WorkloadSpec(backend="vllm", dtype="auto", quantization="fp8"))
    assert any("changes nothing" in line for line in est.warnings)
    assert est.term("weights").bytes == 8_500_000_000
    # And a scheme applied to a wider load than it narrows to is priced at the wider width.
    dense = facts(param_count=8e9)
    assert mem.narrow_linear_weights(1000, narrow=1.0, stored=1.0, embedding_params=0) == 1000
    assert mem.on_load_weight_bytes(dense, "bfloat16", "", dequantizes=False) == 16_000_000_000


def test_a_refused_scheme_is_a_configuration_that_cannot_start():
    """eager has no on-load FP8, so the estimate does not fit and ``fit`` walks no ladder."""
    model = facts(param_count=2_000_000_000)
    est = mem.estimate(model, A40, mem.WorkloadSpec(backend="eager", dtype="bfloat16", quantization="fp8"))
    assert not est.fits
    assert any("refused" in line and "vLLM" in line for line in est.warnings)
    # Priced as the plain load, so the reader sees what the argument would have narrowed.
    assert est.term("weights").bytes == 4_000_000_000
    assert mem.fit(model, A40, backend="eager", quantization="fp8") is None
    # The same model and scheme on a backend that applies it walks the ladder as usual.
    assert mem.fit(model, A40, backend="vllm", quantization="fp8") is not None


def test_fp8_without_fp8_tensor_cores_is_a_speed_warning_not_a_memory_one():
    """Below compute 8.9 vLLM runs fp8 weights through Marlin: the same bytes, slower."""
    model = facts(param_count=8_000_000_000)
    ampere = mem.estimate(model, A40, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", quantization="fp8"))
    hopper = mem.estimate(model, H100, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", quantization="fp8"))
    assert any("FP8 tensor cores" in line for line in ampere.warnings)
    assert not any("FP8 tensor cores" in line for line in hopper.warnings)
    assert ampere.term("weights").bytes == hopper.term("weights").bytes
    assert "fp8 on load" in ampere.term("weights").note


def test_kv_cache_dtype_halves_the_cache_and_touches_nothing_else():
    """The other half of the memory story: on a 70B the cache is what decides two cards or four."""
    model = facts()
    auto = mem.estimate(model, A40, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", max_model_len=8192))
    fp8 = mem.estimate(
        model, A40, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", max_model_len=8192, kv_cache_dtype="fp8")
    )
    assert fp8.term("kv_cache_floor").bytes * 2 == auto.term("kv_cache_floor").bytes
    assert fp8.term("weights").bytes == auto.term("weights").bytes
    assert fp8.kv_capacity_tokens > auto.kv_capacity_tokens
    # A checkpoint that already declares an fp8 cache is served that way under ``auto``.
    declared = mem.ModelMemoryFacts(**{**vars(model), "kv_quant_algo": "fp8"})
    declared_auto = mem.estimate(declared, A40, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", max_model_len=8192))
    assert declared_auto.term("kv_cache_floor").bytes == fp8.term("kv_cache_floor").bytes


def test_quantizing_at_load_costs_a_fixed_charge_inside_the_pool():
    """vLLM's 'weights' figure ran 0.30 GiB past the fp8 tensors on a 4B and an 8B alike, and the KV
    cache came out 0.98x of predicted until that was charged. It is a term of its own, inside the pool,
    and only when a scheme took effect: a quantized checkpoint or a refused scheme pays nothing."""
    model = facts()
    plain = mem.estimate(model, A40, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", max_model_len=8192))
    fp8 = mem.estimate(
        model, A40, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", max_model_len=8192, quantization="fp8")
    )
    assert plain.term("quant_on_load") is None
    charge = fp8.term("quant_on_load")
    assert charge is not None and charge.side == "pool"
    assert charge.bytes == int(mem.CALIBRATION["quant_on_load_gib"].value * GIB)
    # It comes out of the cache's share: the weights saved, less the charge, is the room the cache gains.
    saved = plain.term("weights").bytes - fp8.term("weights").bytes - charge.bytes
    per_token = plain.term("kv_cache_floor").bytes / 8192
    assert fp8.kv_capacity_tokens - plain.kv_capacity_tokens == pytest.approx(saved / per_token, abs=1)
    shipped = mem.ModelMemoryFacts(
        **{**vars(model), "weights": mem.WeightBytes(**{**vars(model.weights), "quant_method": "fp8"})}
    )
    already = mem.estimate(
        shipped, A40, mem.WorkloadSpec(backend="vllm", dtype="auto", max_model_len=8192, quantization="fp8")
    )
    assert already.term("quant_on_load") is None
    refused = mem.estimate(
        model, A40, mem.WorkloadSpec(backend="eager", dtype="bfloat16", seq_len=1024, quantization="fp8")
    )
    assert refused.term("quant_on_load") is None


def test_a_drafter_on_vllm_comes_out_of_the_cache_inside_the_pool():
    """vLLM loads the drafter with the model, before it sizes the cache: the pool is the same, the cache
    is smaller by exactly the drafter's share of it, and TP shards it with the target."""
    model = facts()
    spec = mem.WorkloadSpec(backend="vllm", dtype="bfloat16", max_model_len=8192)
    plain = mem.estimate(model, A40, spec)
    drafted = mem.estimate(model, A40, mem.WorkloadSpec(**{**vars(spec), "drafter_bytes": 2 * GIB}))
    term = drafted.term("drafter")
    assert term is not None and term.side == "pool" and term.bytes == 2 * GIB
    assert plain.term("drafter") is None
    per_token = plain.term("kv_cache_floor").bytes / 8192
    assert plain.kv_capacity_tokens - drafted.kv_capacity_tokens == pytest.approx(2 * GIB / per_token, abs=1)
    sharded = mem.estimate(model, A40, mem.WorkloadSpec(**{**vars(spec), "drafter_bytes": 2 * GIB, "num_gpus": 2}))
    assert sharded.term("drafter").bytes == GIB


def test_a_drafter_where_none_runs_is_warned_about_and_not_priced():
    spec = mem.WorkloadSpec(backend="eager", dtype="bfloat16", seq_len=1024, drafter_bytes=GIB)
    est = mem.estimate(facts(), A40, spec)
    assert est.term("drafter") is None
    assert any("runs no speculative drafter" in warning for warning in est.warnings)


def test_the_snippet_arguments_for_precision_are_in_the_spec():
    """What the sizer prints has to be what it priced: both knobs ride on the spec."""
    spec = mem.WorkloadSpec(backend="vllm", dtype="bfloat16", quantization="fp8", kv_cache_dtype="fp8")
    assert spec.quantization == "fp8"
    assert spec.kv_cache_dtype == "fp8"
    eager = mem.WorkloadSpec(backend="eager", dtype="bfloat16")
    assert eager.quantization == ""
    assert eager.kv_cache_dtype == "auto"


def test_fp16_on_eager_warns_for_the_architectures_that_overflow():
    """GPT-NeoX and Phi's eager attention reaches inf at half precision; sdpa and bf16 do not."""
    pythia = facts(param_count=70e6, architecture="GPTNeoXForCausalLM")
    fp16 = mem.estimate(pythia, A40, mem.WorkloadSpec(backend="eager", dtype="float16", attn_implementation="eager"))
    bf16 = mem.estimate(pythia, A40, mem.WorkloadSpec(backend="eager", dtype="bfloat16", attn_implementation="eager"))
    assert any("float16" in line and "NaN" in line for line in fp16.warnings)
    assert not any("NaN" in line for line in bf16.warnings)
    llama = facts(param_count=70e6, architecture="LlamaForCausalLM")
    llama_fp16 = mem.estimate(
        llama, A40, mem.WorkloadSpec(backend="eager", dtype="float16", attn_implementation="eager")
    )
    assert not any("NaN" in line for line in llama_fp16.warnings)


def test_advice_on_a_wide_checkpoint_that_does_not_fit_names_the_quantizer():
    """The knob most likely to make it fit, before "buy another card"."""
    est = mem.estimate(facts(param_count=70_000_000_000), A40, mem.WorkloadSpec(backend="vllm", dtype="bfloat16"))
    assert not est.fits
    assert any("quantization='fp8'" in line for line in est.advice)
    shipped = facts(param_count=70e9, quant_method="fp8", on_disk_bytes=int(68 * GIB))
    est = mem.estimate(shipped, A40, mem.WorkloadSpec(backend="vllm", dtype="auto"))
    assert not any("quantization='fp8'" in line for line in est.advice)


# --------------------------------------------------------------------- the two sides


def test_cuda_context_is_charged_inside_the_vllm_pool():
    """Measured: gpt2/vllm on an A40 overflowed the pool by 0.34 GiB, less than a context costs.

    So vLLM charges the context against its own budget. Putting it outside would make the estimate
    optimistic about the KV cache, which is the direction that refuses requests at run time.
    """
    est = mem.estimate(facts(), A40, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", max_model_len=4096))
    context = est.term("cuda_context")
    assert context is not None
    assert context.side == "pool"


def test_utilization_moves_headroom_between_the_two_sides():
    model = facts(param_count=2_000_000_000)
    low = mem.estimate(facts=model, gpu=A40, spec=mem.WorkloadSpec(backend="vllm", gpu_memory_utilization=0.5))
    high = mem.estimate(facts=model, gpu=A40, spec=mem.WorkloadSpec(backend="vllm", gpu_memory_utilization=0.9))
    # Raising utilization grows the pool and shrinks what is left outside it.
    assert high.kv_capacity_tokens > low.kv_capacity_tokens
    assert high.headroom_bytes < low.headroom_bytes


def test_a_model_that_does_not_fit_says_which_side_is_binding():
    est = mem.estimate(facts(param_count=70_000_000_000), A40, mem.WorkloadSpec(backend="vllm", dtype="bfloat16"))
    assert not est.fits
    assert est.advice
    assert any("num_gpus" in line or "quantized" in line for line in est.advice)


def test_reservations_after_the_engine_eat_the_margin_not_the_cache():
    """The ordering that OOMs a process whose startup log looked healthy."""
    model = facts(param_count=2_000_000_000)
    spec = mem.WorkloadSpec(backend="vllm", dtype="bfloat16", gpu_memory_utilization=0.9)
    after = mem.estimate(model, A40, spec, mem.Reservations(host_bytes=8 * GIB, before_engine=False))
    before = mem.estimate(model, A40, spec, mem.Reservations(host_bytes=8 * GIB, before_engine=True))
    assert after.term("reserved").side == "outside"
    assert before.term("reserved").side == "pool"
    # Charged before startup, the reservation comes out of the cache instead.
    assert before.kv_capacity_tokens < after.kv_capacity_tokens


def test_jacobian_lens_is_per_rank_not_host_wide():
    """A lens is paid on every card. Treating it as host-wide halves the memory a TP=2 pod needs."""
    model = facts(n_layers=80, d_model=8192)
    res = mem.Reservations.for_jacobian_lens(model, dtype="float32")
    assert res.per_rank_bytes / GIB == pytest.approx(80 * 8192 * 8192 * 4 / GIB, rel=0.01)
    assert res.host_bytes == 0
    assert res.for_rank(1) == res.for_rank(0)


# ------------------------------------------------------------------------ KV cache


def test_sliding_window_layers_get_no_discount():
    """Measured on gemma-3-1b: crediting the window was 4.2x optimistic against what vLLM built."""
    hybrid = facts(
        n_layers=26,
        n_kv_heads=1,
        head_dim=256,
        layer_types=tuple(["sliding_attention"] * 5 + ["full_attention"]) * 4 + ("sliding_attention",) * 2,
        sliding_window=512,
    )
    flat = mem.kv_bytes_per_token(hybrid, model_dtype="bfloat16") * 4096
    charged = mem.kv_bytes_for_context(hybrid, 4096, model_dtype="bfloat16")
    # At most the hybrid overhead above flat, and never below it.
    assert charged >= flat
    assert charged / flat == pytest.approx(mem.CALIBRATION["hybrid_kv_overhead"].value, rel=0.001)


def test_uniform_trunk_pays_no_hybrid_overhead():
    """gpt2 came in at 1.01x and Qwen3-4B at 1.00x against the flat figure: no correction is warranted."""
    uniform = facts()
    flat = mem.kv_bytes_per_token(uniform, model_dtype="bfloat16") * 4096
    assert mem.kv_bytes_for_context(uniform, 4096, model_dtype="bfloat16") == flat


def test_recurrent_layers_cache_no_tokens_and_are_not_charged():
    """The gemma-3 result is about layers that cache a *shorter* context, not about layers with no cache.

    Qwen3.6-27B's shape: three gated-delta layers to every softmax one. Charging all 64 quoted a KV
    floor four times the real one and a quarter of the real capacity.
    """
    hybrid = facts(
        n_layers=64,
        n_kv_heads=4,
        head_dim=256,
        layer_types=tuple(["linear_attention"] * 3 + ["full_attention"]) * 16,
    )
    assert hybrid.recurrent_layers == 48
    assert hybrid.kv_caching_layers == 16
    per_token = mem.kv_bytes_per_token(hybrid, model_dtype="bfloat16")
    assert per_token == 16 * (4 * 512) * 2
    # A sliding trunk of the same shape keeps every layer: it holds a real cache, only a shorter one.
    sliding = facts(
        n_layers=64,
        n_kv_heads=4,
        head_dim=256,
        layer_types=tuple(["sliding_attention"] * 3 + ["full_attention"]) * 16,
        sliding_window=512,
    )
    assert mem.kv_bytes_per_token(sliding, model_dtype="bfloat16") == 4 * per_token


@pytest.mark.parametrize("kind", ["mamba", "mamba2", "recurrent", "conv", "short_conv", "mlp", "moe"])
def test_non_attention_blocks_are_discounted_without_the_word_linear(kind: str):
    """Jamba, RecurrentGemma, LFM2 and Nemotron-H: every one charged a full cache under `"linear" in kind`."""
    trunk = facts(n_layers=4, n_kv_heads=4, head_dim=128, layer_types=(kind, kind, kind, "full_attention"))
    assert trunk.kv_caching_layers == 1


def test_a_layer_types_shorter_than_the_trunk_discounts_nothing_it_did_not_describe():
    """Undercounting the caching layers is the optimistic direction, so a partial table gets no credit."""
    trunk = facts(n_layers=64, layer_types=("linear_attention", "full_attention"))
    assert trunk.recurrent_layers == 1
    assert trunk.kv_caching_layers == 63


def test_an_all_recurrent_trunk_is_refused_rather_than_called_free():
    """Zero KV bytes is this module's word for "unknown", and a pure Mamba trunk reaches it honestly.

    Either way it must not read as room to spare -- the state pool that replaces the cache is real
    memory nothing here prices.
    """
    mamba = facts(n_layers=8, layer_types=("mamba",) * 8)
    assert mem.kv_bytes_per_token(mamba, model_dtype="bfloat16") == 0
    est = mem.estimate(mamba, H100, mem.WorkloadSpec(backend="vllm", dtype="bfloat16"))
    assert not est.fits
    assert any("recurrent" in warning for warning in est.warnings)


def test_a_hybrid_linear_trunk_says_its_state_pool_is_unpriced():
    """The discount trades a 4x over-charge for an omission, and the omission is optimistic."""
    hybrid = facts(n_layers=64, n_kv_heads=4, head_dim=256, layer_types=tuple(["mamba"] * 3 + ["full_attention"]) * 16)
    est = mem.estimate(hybrid, H100, mem.WorkloadSpec(backend="vllm", dtype="bfloat16"))
    assert any("NOT priced" in warning for warning in est.warnings)


def test_gqa_is_not_approximated_by_d_model():
    """`2 x d_model` overstates a GQA trunk 8x, which is the difference between fitting and refusing."""
    gqa = mem.kv_cache_width(n_kv_heads=8, head_dim=128)
    naive = mem.kv_cache_width(d_model=4096)
    assert gqa == 2048
    assert naive == 8192


def test_an_mla_trunk_is_priced_at_its_latent_row_not_its_heads():
    """Kimi-K2.6 at TP=8 built 2.5x the tokens the head-dim figure predicted: vLLM caches the 576-wide
    latent (plus RoPE key part) once per token, not 64 heads of K and V. The latent wins when set."""
    heads = mem.kv_cache_width(n_kv_heads=64, head_dim=64, v_head_dim=128)
    assert heads == 64 * (64 + 128)
    assert mem.kv_cache_width(n_kv_heads=64, head_dim=64, v_head_dim=128, latent_width=576) == 576
    kimi = facts(n_layers=61, n_kv_heads=64, head_dim=64, kv_latent_width=576)
    assert kimi.kv_width == 576
    assert mem.kv_bytes_per_token(kimi) == 61 * 576 * 2


def test_an_mla_cache_is_never_sharded():
    """One latent row has no heads to split across ranks; vLLM replicates it, so more cards buy no context."""
    assert mem.kv_shards(facts(n_kv_heads=64, head_dim=64, kv_latent_width=576), 8) == 1


def test_kv_floor_is_linear_in_context():
    model = facts()
    spec = mem.WorkloadSpec(backend="vllm", dtype="bfloat16")
    small = mem.estimate(model, H100, mem.WorkloadSpec(**{**vars(spec), "max_model_len": 4096}))
    large = mem.estimate(model, H100, mem.WorkloadSpec(**{**vars(spec), "max_model_len": 8192}))
    assert large.term("kv_cache_floor").bytes == 2 * small.term("kv_cache_floor").bytes


# ------------------------------------------------------------------ static buffers


def test_static_buffers_count_reads_and_writes():
    """`static_points='auto'` is read AND write at every layer, so a 48-layer model declares 96 sites."""
    model = facts(n_layers=48)
    spec = mem.WorkloadSpec(backend="vllm-static")
    assert spec.resolved_static_sites(model) == 96


def test_auto_resolves_to_the_residual_point_the_trunk_carries():
    dense = facts()
    hyper = facts(n_residual_streams=4)
    assert mem.WorkloadSpec(backend="vllm-static").resolved_static_points(dense) == ("resid_post",)
    assert mem.WorkloadSpec(backend="vllm-static").resolved_static_points(hyper) == ("resid_streams",)
    # Not a static backend, so there are no buffers to name whatever the caller asked for.
    assert mem.WorkloadSpec(backend="vllm", static_points=("mlp_act",)).resolved_static_points(dense) == ()


def test_a_point_this_trunk_refuses_falls_back_rather_than_raising():
    """Someone who chose `resid_post` on Qwen3 and then typed a DeepSeek id gets the stream stack."""
    hyper = facts(n_residual_streams=4)
    spec = mem.WorkloadSpec(backend="vllm-static", static_points=("resid_post", "mlp_out"))
    assert spec.resolved_static_points(hyper) == ("mlp_out",)
    assert mem.WorkloadSpec(backend="vllm-static", static_points=("resid_post",)).resolved_static_points(hyper) == (
        "resid_streams",
    )


def test_naming_a_point_twice_prices_it_once():
    """A tap is per `(point, layer)`, so a repeat is the same buffer and not a second one.

    Both consumers of the resolved tuple sum over it, so a repeat that survived resolution charged
    the model twice for memory the engine allocates once -- and quietly, since nothing downstream
    could tell a doubled figure from an honest one. Reached through `estimate` as well as through the
    resolver, because the sum is where the double landed.
    """
    model = facts(n_layers=48, intermediate_size=14336)
    once = mem.WorkloadSpec(backend="vllm-static", dtype="bfloat16", static_points=("mlp_act",))
    twice = mem.WorkloadSpec(backend="vllm-static", dtype="bfloat16", static_points=("mlp_act", "mlp_act"))
    assert twice.resolved_static_points(model) == ("mlp_act",)
    assert twice.resolved_static_sites(model) == once.resolved_static_sites(model)
    assert twice.static_elements(model) == once.static_elements(model)
    assert (
        mem.estimate(model, H100, twice).term("static_buffers").bytes
        == mem.estimate(model, H100, once).term("static_buffers").bytes
    )
    # Order is the forward order and survives de-duplication, because `snippet` prints it.
    mixed = mem.WorkloadSpec(backend="vllm-static", static_points=("mlp_act", "attn", "mlp_act", "attn"))
    assert mixed.resolved_static_points(model) == ("mlp_act", "attn")


def test_a_sparse_trunk_trades_the_mlp_activation_for_the_router():
    """`mlp_act` is the down_proj's input, and a fused MoE kernel has no down_proj to hook."""
    assert "mlp_act" in mem.offered_static_points(facts())
    assert "router_logits" not in mem.offered_static_points(facts())
    sparse = mem.offered_static_points(facts(n_experts=128))
    assert "mlp_act" not in sparse
    assert "router_logits" in sparse


def test_each_point_is_priced_at_its_own_width_not_at_d_model():
    """The whole reason the term is a sum over points rather than a count times one width."""
    model = facts(d_model=4096, n_heads=32, n_kv_heads=8, head_dim=128, intermediate_size=14336)
    # The read buffer, once: the write beside it is one row and is priced separately.
    assert mem.static_point_elements("resid_post", model) == 4096
    assert mem.static_point_elements("mlp_act", model) == 14336
    assert mem.static_point_elements("z", model) == 32 * 128
    # Three buffers at q/k/v widths, and capture-only: there is no meaning to steering a copy of the
    # kernel's own inputs, so the engine refuses the write and no delta is allocated.
    assert mem.static_point_elements("attn", model) == (32 + 2 * 8) * 128
    assert mem.static_point_buffers("attn") == 3
    assert mem.static_point_buffers("resid_post") == 2


def test_only_the_read_half_of_a_point_is_charged_per_token():
    """A write delta is one constant vector, so the engine allocates `[1, width]` and broadcasts.

    Two tensors are still allocated at a read/write point -- `static_point_buffers` says 2 -- but
    only one of them grows with the batch, and pricing both at `max_num_batched_tokens` doubled the
    single largest term a static engine has.
    """
    model = facts(d_model=4096, n_heads=32, n_kv_heads=8, head_dim=128)
    assert mem.static_point_row_buffers("resid_post") == 1
    assert mem.static_point_row_buffers("attn") == 3
    assert mem.static_point_write_elements("resid_post", model) == 4096
    # Capture-only, so there is no delta to charge for.
    assert mem.static_point_write_elements("attn", model) == 0


def test_the_write_deltas_are_a_rounding_error_beside_the_read_buffers():
    """The claim the shape change rests on, in bytes rather than in prose."""
    model = facts(n_layers=48, d_model=4096)
    spec = mem.WorkloadSpec(backend="vllm-static", dtype="bfloat16", max_num_batched_tokens=8192)
    assert spec.resolved_static_sites(model) == 96  # 48 reads + 48 writes, as before
    assert spec.static_row_buffers(model) == 48  # of which 48 are per-token
    reads = mem.static_tap_bytes(spec.static_elements(model), spec.max_num_batched_tokens)
    writes = mem.static_tap_bytes(spec.static_write_elements(model), 1)
    assert writes * spec.max_num_batched_tokens == reads
    assert mem.estimate(model, H100, spec).term("static_buffers").bytes == reads + writes


def test_the_router_logits_buffer_is_as_wide_as_the_expert_bank():
    model = facts(n_experts=256)
    assert mem.static_point_elements("router_logits", model) == 256


def test_a_stream_stack_buffer_is_as_wide_as_the_streams_it_holds():
    model = facts(d_model=4096, n_residual_streams=4)
    assert mem.static_point_elements("resid_streams", model) == 4 * 4096


def test_naming_the_default_point_prices_exactly_what_auto_priced():
    """The parity the verified records rest on: naming `resid_post` must not move a byte."""
    model = facts(n_layers=48)
    auto = mem.estimate(model, H100, mem.WorkloadSpec(backend="vllm-static", dtype="bfloat16"))
    named = mem.estimate(
        model,
        H100,
        mem.WorkloadSpec(backend="vllm-static", dtype="bfloat16", static_points=("resid_post",)),
    )
    assert named.term("static_buffers").bytes == auto.term("static_buffers").bytes


def test_a_wider_point_set_costs_more_and_leaves_less_cache():
    """The selector has to reach the answer, not just the note beside it."""
    model = facts(n_layers=32, intermediate_size=14336)
    thin = mem.estimate(model, H100, mem.WorkloadSpec(backend="vllm-static", dtype="bfloat16"))
    fat = mem.estimate(
        model,
        H100,
        mem.WorkloadSpec(backend="vllm-static", dtype="bfloat16", static_points=("resid_post", "mlp_act")),
    )
    assert fat.term("static_buffers").bytes > thin.term("static_buffers").bytes
    assert fat.kv_capacity_tokens < thin.kv_capacity_tokens


def test_a_raw_site_count_still_prices_at_the_residual_width():
    """The older knob, kept: a count has no points to read widths from, so it uses the one width."""
    model = facts(n_layers=32, d_model=4096)
    spec = mem.WorkloadSpec(backend="vllm-static", static_sites=10)
    assert spec.resolved_static_sites(model) == 10
    assert spec.static_elements(model) == 10 * 4096
    # A bare count cannot say which of the ten are cheap write deltas, so all ten are charged as
    # full-height buffers and none as a delta. The conservative reading, and the only one available.
    assert spec.static_row_buffers(model) == 10
    assert spec.static_write_elements(model) == 0


def test_the_kv_cache_shards_by_kv_head_rather_than_by_rank():
    """8 KV heads over 4 ranks is 2 a card, and the cache on each card is a quarter.

    Charging every rank the whole model's cache -- which this did until the browser sizer's
    multi-GPU rows were read against `gpu-sizer/INPUTS.md`, which already documented the sharding --
    understates concurrency by the rank count and sends people to buy cards they do not need.
    """
    model = facts(n_kv_heads=8, head_dim=128)
    one = mem.estimate(model, H100, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", num_gpus=1))
    four = mem.estimate(model, H100, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", num_gpus=4))
    assert four.term("kv_cache_floor").bytes * 4 == pytest.approx(one.term("kv_cache_floor").bytes, rel=1e-9)


def test_an_mla_trunk_replicates_its_latent_cache_on_every_rank():
    """One 512-wide latent head cannot be cut four ways, so four cards hold four copies.

    The case that makes the divisor the head count rather than the rank count: DeepSeek-V4 gets no
    cache relief at all from more cards, and an estimate that promised it would size a pod that
    cannot hold the context it advertises.
    """
    model = facts(n_kv_heads=1, head_dim=512)
    one = mem.estimate(model, H100, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", num_gpus=1))
    four = mem.estimate(model, H100, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", num_gpus=4))
    assert four.term("kv_cache_floor").bytes == one.term("kv_cache_floor").bytes
    assert "replicated on every rank" in four.term("kv_cache_floor").note


def test_more_ranks_than_kv_heads_stop_dividing():
    """vLLM pads the head count up to the rank count by duplicating heads, so the saving stops."""
    model = facts(n_kv_heads=8, head_dim=128)
    assert mem.kv_shards(model, 4) == 4
    assert mem.kv_shards(model, 8) == 8
    assert mem.kv_shards(model, 16) == 8


def test_a_trunk_with_no_head_dims_is_never_sharded():
    """`kv_cache_width`'s `2 * d_model` fallback is a worst case, and a worst case does not divide."""
    assert mem.kv_shards(facts(n_kv_heads=0, head_dim=0), 8) == 1


def test_static_buffers_do_not_shard_with_tensor_parallelism():
    model = facts(n_layers=32, param_count=8_000_000_000)
    one = mem.estimate(model, H100, mem.WorkloadSpec(backend="vllm-static", dtype="bfloat16", num_gpus=1))
    two = mem.estimate(model, H100, mem.WorkloadSpec(backend="vllm-static", dtype="bfloat16", num_gpus=2))
    assert one.term("static_buffers").bytes == two.term("static_buffers").bytes
    # Weights do shard, which is the whole point of asking for two cards.
    assert two.term("weights").bytes * 2 == one.term("weights").bytes


def test_hyper_connection_trunk_widens_every_buffer():
    """`n_residual_streams=4` is DeepSeek-V4's block; `auto` declares the whole stack."""
    single = facts(n_residual_streams=1)
    quad = facts(n_residual_streams=4)
    spec = mem.WorkloadSpec(backend="vllm-static", dtype="bfloat16")
    assert (
        mem.estimate(quad, H100, spec).term("static_buffers").bytes
        == 4 * mem.estimate(single, H100, spec).term("static_buffers").bytes
    )


def test_plain_vllm_has_neither_graph_pool_nor_buffers():
    """Which is why it is the cheapest backend, and the fix when a static set will not fit."""
    est = mem.estimate(facts(), H100, mem.WorkloadSpec(backend="vllm", dtype="bfloat16"))
    assert est.term("graph_pool") is None
    assert est.term("static_buffers") is None


# ------------------------------------------------------------------------- eager


def test_eager_logits_dominate_a_large_vocab():
    """The term behind 'it worked on a short prompt'."""
    terms = mem.eager_activation_bytes(facts(vocab_size=262208), seq_len=8192, dtype="bfloat16")
    assert terms["logits"] > 8 * GIB
    assert terms["logits"] > terms["mlp_intermediate"]


def test_eager_attention_is_quadratic_in_the_prompt():
    model = facts()
    short = mem.eager_activation_bytes(model, seq_len=1024, dtype="bfloat16", attn_implementation="eager")
    long = mem.eager_activation_bytes(model, seq_len=2048, dtype="bfloat16", attn_implementation="eager")
    assert long["attention"] == 4 * short["attention"]


def test_eager_attention_on_a_pure_sliding_trunk_is_bounded_by_the_window():
    """A sliding layer's matrix is `seq x window`, and the mask is what decides the shape PyTorch allocates.

    Unlike the KV cache -- where crediting the window was measured to be 4.2x optimistic about vLLM --
    this is plain PyTorch with no allocator to second-guess.
    """
    sliding_only = facts(n_layers=24, layer_types=("sliding_attention",) * 24, sliding_window=1024)
    terms = mem.eager_activation_bytes(sliding_only, seq_len=16384, dtype="bfloat16", attn_implementation="eager")
    square = facts(n_layers=24)
    full = mem.eager_activation_bytes(square, seq_len=16384, dtype="bfloat16", attn_implementation="eager")
    assert terms["attention"] * 16 == full["attention"]


def test_a_trunk_with_any_full_attention_layer_pays_the_square():
    """The peak is set by the widest single layer, so eight global layers out of 48 still cost `seq^2`."""
    hybrid = facts(
        n_layers=48,
        layer_types=(("sliding_attention",) * 5 + ("full_attention",)) * 8,
        sliding_window=1024,
    )
    hybrid_terms = mem.eager_activation_bytes(hybrid, seq_len=8192, dtype="bfloat16", attn_implementation="eager")
    uniform = mem.eager_activation_bytes(
        facts(n_layers=48), seq_len=8192, dtype="bfloat16", attn_implementation="eager"
    )
    assert hybrid_terms["attention"] == uniform["attention"]


def test_sdpa_removes_the_attention_term():
    model = facts()
    assert mem.eager_activation_bytes(model, seq_len=4096, attn_implementation="sdpa")["attention"] == 0
    assert mem.eager_activation_bytes(model, seq_len=4096, attn_implementation="eager")["attention"] > 0


def test_requires_grad_multiplies_by_depth():
    model = facts(n_layers=32)
    plain = mem.eager_activation_bytes(model, seq_len=512, requires_grad=False)
    grads = mem.eager_activation_bytes(model, seq_len=512, requires_grad=True)
    assert grads["hidden_states"] == 32 * plain["hidden_states"]


def test_eager_advice_names_the_cheapest_fix_first():
    model = facts(param_count=12_000_000_000, vocab_size=262208)
    est = mem.estimate(
        model, A40, mem.WorkloadSpec(backend="eager", dtype="float32", seq_len=8192, attn_implementation="eager")
    )
    assert not est.fits
    joined = " ".join(est.advice)
    assert "sdpa" in joined
    assert "bfloat16" in joined


def test_eager_spec_carries_no_vllm_arguments():
    """A snippet built from an eager spec must not mention settings that backend never sees."""
    spec = mem.WorkloadSpec(backend="eager").with_defaults(facts())
    assert spec.gpu_memory_utilization == 0
    assert spec.max_num_batched_tokens == 0


def test_eager_prices_the_whole_prompt_it_was_asked_about():
    """`max_model_len` on eager is the longest prompt, and the prompt is where the risk is."""
    spec = mem.WorkloadSpec(backend="eager", max_model_len=8192).with_defaults(facts())
    assert spec.seq_len == 8192


# --------------------------------------------------------------------------- fit


def test_fit_never_exceeds_the_calibrated_utilization_ceiling():
    for gpu in mem.GPUS.values():
        result = mem.fit(facts(param_count=1_000_000_000), gpu, backend="vllm", dtype="bfloat16")
        if result is not None:
            assert result[0].gpu_memory_utilization <= mem.CALIBRATION["max_util"].value


def test_fit_truncates_utilization_rather_than_rounding():
    """One step of 0.01 is ~0.44 GiB on an A40, and the estimate has more error than that."""
    result = mem.fit(facts(param_count=1_000_000_000), A40, backend="vllm", dtype="bfloat16")
    assert result is not None
    util = result[0].gpu_memory_utilization
    assert util == pytest.approx(round(util, 2), abs=1e-9)


def test_fit_lowers_context_until_it_fits():
    """The A40 cannot hold gemma-3-12b's advertised 131k context, but it can hold a smaller one.

    A sizer that reported 'nothing fits' here, while a 32k context works on a card the user already
    owns, would be worse than useless.
    """
    model = facts(n_layers=48, d_model=3840, n_kv_heads=8, head_dim=256, param_count=12_187_325_040)
    model = mem.ModelMemoryFacts(**{**vars(model), "max_position_embeddings": 131072})
    result = mem.fit(model, A40, backend="vllm", dtype="bfloat16")
    assert result is not None
    spec, est = result
    assert spec.max_model_len < 131072
    assert est.fits


def test_fit_honours_a_pinned_context():
    """A sizer that quietly serves less context than asked for is answering a different question."""
    model = facts(n_layers=48, d_model=3840, n_kv_heads=8, head_dim=256, param_count=12_187_325_040)
    result = mem.fit(model, A40, backend="vllm", dtype="bfloat16", max_model_len=8192)
    assert result is not None
    assert result[0].max_model_len == 8192


def test_fit_refuses_rather_than_returning_a_useless_cache():
    """A cache holding fewer than two full-length sequences serves one request and stalls the rest."""
    model = facts(n_layers=48, d_model=3840, n_kv_heads=8, head_dim=256, param_count=12_187_325_040)
    assert mem.fit(model, A40, backend="vllm", dtype="bfloat16", max_model_len=8192, min_kv_sequences=10000) is None


def test_fit_returns_none_rather_than_a_configuration_that_cannot_work():
    assert mem.fit(facts(param_count=700_000_000_000), A40, backend="vllm", dtype="bfloat16") is None


def test_fit_across_prefers_fewer_cards_and_smaller_cards():
    model = facts(param_count=8_000_000_000)
    options = mem.fit_across(model, list(mem.GPUS.values()), backend="vllm", dtype="bfloat16")
    assert options
    totals = [gpu.total_bytes for gpu, _count, _spec, _est in options]
    assert totals == sorted(totals)
    for _gpu, count, _spec, _est in options:
        assert count in (1, 2, 4, 8)


def test_fit_shards_a_model_too_big_for_one_card():
    result = mem.fit_across(
        facts(param_count=70_000_000_000), [A40], backend="vllm", dtype="bfloat16", max_model_len=4096
    )
    assert result
    _gpu, count, spec, _est = result[0]
    assert count >= 4
    assert spec.num_gpus == count


# ---------------------------------------------------------------------- GPU catalog


def test_catalog_keys_match_their_names():
    for key, spec in mem.GPUS.items():
        assert key == spec.name


def test_aliases_are_unique_across_the_catalog():
    seen: dict[str, str] = {}
    for spec in mem.GPUS.values():
        for alias in spec.aliases:
            assert alias not in seen, f"{alias} claimed by {seen.get(alias)} and {spec.name}"
            seen[alias] = spec.name


def test_every_row_round_trips_through_find_gpu():
    for name, spec in mem.GPUS.items():
        assert mem.find_gpu(name) is spec
        for alias in spec.aliases:
            assert mem.find_gpu(alias) is spec


def test_find_gpu_is_forgiving_about_spelling():
    assert mem.find_gpu("h200 nvl") is mem.GPUS["NVIDIA H200 NVL"]
    assert mem.find_gpu("H200-NVL") is mem.GPUS["NVIDIA H200 NVL"]
    assert mem.find_gpu("not-a-gpu") is None


def test_every_row_states_its_provenance():
    """A measured capacity and a spec-sheet one deserve different amounts of trust."""
    for spec in mem.GPUS.values():
        assert spec.provenance


def test_a40_capacity_accounts_for_ecc():
    """48 GiB board, ~44.4 GiB to a process with ECC on. Holding 47.4 was 3 GiB optimistic on half a fleet."""
    assert mem.GPUS["NVIDIA A40"].total_gib == pytest.approx(44.4, abs=0.1)


@pytest.mark.parametrize(
    ("name", "fp8", "fp4"),
    [
        ("NVIDIA A40", False, False),
        ("NVIDIA A100 80GB PCIe", False, False),
        ("NVIDIA L40S", True, False),
        ("NVIDIA H100 80GB HBM3", True, False),
        ("NVIDIA B200", True, True),
    ],
)
def test_quantization_support_follows_compute_capability(name, fp8, fp4):
    spec = mem.GPUS[name]
    assert spec.supports_fp8 is fp8
    assert spec.supports_fp4 is fp4


def test_ampere_cards_declare_what_they_cannot_verify():
    """An A40 record must say on its face that it proves nothing about FP8."""
    assert "fp8" in mem.GPUS["NVIDIA A40"].cannot_verify()
    assert mem.GPUS["NVIDIA B200"].cannot_verify() == ()


def test_eager_fit_steps_the_prompt_down_instead_of_demanding_more_cards():
    """A 12B model runs eagerly on one A40 at a normal prompt, and `fit` has to find that.

    Sizing only for the advertised context made this report that gemma-3-12b fits eagerly on *no*
    card: 131k tokens x a 262k vocab x the fp32 upcast is 206 GiB of logits alone. Stepping the prompt
    down is the same move the vLLM branch makes with context, for the same reason -- on eager the
    prompt is the term that decides it.
    """
    gemma_12b = facts(
        n_layers=48, d_model=3840, n_heads=16, n_kv_heads=8, head_dim=256, vocab_size=262_208,
        param_count=12_187_325_040, max_position_embeddings=131_072,
    )  # fmt: skip
    result = mem.fit(gemma_12b, A40, backend="eager", dtype="bfloat16")
    assert result is not None, "a 12B model does fit one A40 eagerly at a shorter prompt"
    spec, est = result
    assert est.fits
    assert spec.seq_len == 8192, "the largest rung that fits, per the measured OOM at 32,768"

    # A pinned length is answered exactly or not at all -- never quietly substituted.
    assert mem.fit(gemma_12b, A40, backend="eager", dtype="bfloat16", seq_len=32768) is None
    pinned = mem.fit(gemma_12b, A40, backend="eager", dtype="bfloat16", seq_len=2048)
    assert pinned is not None and pinned[0].seq_len == 2048


def test_eager_attention_matches_the_allocation_the_measured_oom_died_on():
    """The A40 OOM's own words: `Tried to allocate 31.97 GiB`, for gemma-3-12b at a 32,752 prompt.

    `16 heads x 32752^2 x 2` bytes is 31.9694 GiB, so the allocation that killed the process was one
    layer's attention matrix, to the byte. Worth pinning, and worth pinning *carefully*: the fp32
    logits term at the same width is 31.99 GiB, near enough that the two are indistinguishable at two
    decimal places. The run settles it only because it used `attn_implementation="eager"`, which
    materializes the matrix, and this test is the reminder that the size alone would not have.
    """
    gemma_12b = facts(n_layers=48, d_model=3840, n_heads=16, n_kv_heads=8, head_dim=256, vocab_size=262_208)
    one_layer = 16 * 32_752 * 32_752 * 2
    assert one_layer / GIB == pytest.approx(31.97, abs=0.01)

    terms = mem.eager_activation_bytes(gemma_12b, seq_len=32_752, dtype="bfloat16", attn_implementation="eager")
    # The term prices more than one layer's matrix, so it must be at least the tensor that OOMed.
    assert terms["attention"] >= one_layer
    # And `sdpa` removes it, which is the fix the docs recommend.
    sdpa = mem.eager_activation_bytes(gemma_12b, seq_len=32_752, dtype="bfloat16", attn_implementation="sdpa")
    assert sdpa["attention"] == 0


def test_a_model_whose_config_could_not_be_read_is_refused_rather_than_approved():
    """`meta-models/Muse-Glimmer-30B`: 55 GiB of weights resolved, every attention dim zero.

    Weight bytes and trunk dims come from different places -- file sizes need no token, config.json on
    a private repo does -- so this state is reachable and not rare. The old guards turned it into one
    layer of two elements at two bytes, i.e. 4 B/token, which divides into a 16 GiB budget as four
    billion tokens: the estimate reported unlimited concurrency for a model it knew nothing about.
    Unknown has to read as unknown, and an unsizable model must not come back as fitting.
    """
    blind = facts(n_layers=0, d_model=0, n_heads=0, n_kv_heads=0, head_dim=0, vocab_size=0)
    assert not blind.trunk_dims_known
    assert mem.kv_bytes_per_token(blind, model_dtype="bfloat16") == 0.0

    est = mem.estimate(blind, A40, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", max_model_len=4096))
    assert not est.fits, "an unsizable model must never be reported as fitting"
    assert est.kv_capacity_tokens == 0
    assert any("cannot size the KV cache" in w for w in est.warnings)

    # Eager has the same hole in a different term: the activation peak needs the vocabulary.
    eager = mem.estimate(blind, A40, mem.WorkloadSpec(backend="eager", dtype="bfloat16", seq_len=2048))
    assert not eager.fits
    assert any("cannot size the activation peak" in w for w in eager.warnings)

    # And `fit` declines rather than walking a ladder whose every rung is unknowable.
    assert mem.fit(blind, A40, backend="vllm") is None
    assert mem.fit(blind, A40, backend="eager") is None


def test_known_dims_still_price_the_kv_cache_normally():
    """The guard above must not have made every model unsizable."""
    ordinary = facts()
    assert ordinary.trunk_dims_known
    assert mem.kv_bytes_per_token(ordinary, model_dtype="bfloat16") == 32 * (8 * 256) * 2


def test_estimate_warns_when_a_card_will_dequantize_silently():
    """The gpt-oss trap: a warning with the two numbers in it, not just a caution."""
    model = facts(param_count=20_914_757_184, quant_method="mxfp4", on_disk_bytes=int(12.82 * GIB))
    t4 = mem.GPUS["Tesla T4"]
    old = mem.GpuSpec(**{**vars(t4), "compute_capability": (7, 0)})
    est = mem.estimate(model, old, mem.WorkloadSpec(backend="vllm", dtype="auto"))
    assert any("dequantize" in w for w in est.warnings)


def test_estimate_warns_about_emulated_fp8():
    model = facts(param_count=8_000_000_000, quant_method="fp8", on_disk_bytes=8_000_000_000)
    est = mem.estimate(model, A40, mem.WorkloadSpec(backend="vllm", dtype="auto"))
    assert any("FP8" in w for w in est.warnings)


# --------------------------------------------------------------------- calibration


def test_every_calibration_constant_cites_its_evidence():
    """A number in here without a source is a guess wearing a suit."""
    for name, entry in mem.CALIBRATION.items():
        assert entry.why, name
        assert entry.source, name
        assert entry.unit, name


def test_estimate_is_conservative_where_it_was_measured():
    """The A40 gpt2 run: 0.34 GiB landed outside the pool against the margin this reserves.

    Asserted as an inequality rather than a match, because the margin is meant to exceed the
    measurement -- but it must not drift so far below it that the reserved amount stops covering the
    1.92 GiB `vllm-static` case.
    """
    gpt2 = facts(n_layers=12, d_model=768, n_heads=12, n_kv_heads=12, head_dim=64, vocab_size=50257, param_count=124e6)
    est = mem.estimate(gpt2, A40, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", max_model_len=1024))
    assert est.outside_bytes / GIB >= 1.92
    assert est.fits


def test_gpt2_kv_capacity_matches_what_vllm_built():
    """Measured: vLLM 0.27 built 1,151,632 tokens on an A40 at utilization 0.9.

    Predicted below that and within 10%. The ``eager_profile_peak_gib`` term charged from vLLM 0.34
    (whose profile peak lands inside the budget) is sized for the larger models, where the shortfall
    was largest, so on gpt2 it leaves the prediction ~5% low: conservative, the side to be wrong on.
    """
    gpt2 = facts(n_layers=12, d_model=768, n_heads=12, n_kv_heads=12, head_dim=64, vocab_size=50257, param_count=124e6)
    est = mem.estimate(gpt2, A40, mem.WorkloadSpec(backend="vllm", dtype="bfloat16", max_model_len=1024))
    assert 0.9 * 1_151_632 <= est.kv_capacity_tokens <= 1_151_632


# ------------------------------------------------------------------------ reporting


def test_format_table_separates_the_two_budgets():
    est = mem.estimate(facts(), H100, mem.WorkloadSpec(backend="vllm-static", dtype="bfloat16"))
    table = est.format_table()
    assert "outside vLLM's pool" in table
    assert "inside vLLM's pool" in table
    assert "FITS" in table


def test_eager_table_has_no_pool():
    table = mem.estimate(facts(), H100, mem.WorkloadSpec(backend="eager", dtype="bfloat16")).format_table()
    assert "pool" not in table


def test_terms_are_attributed_to_one_side_each():
    est = mem.estimate(facts(), H100, mem.WorkloadSpec(backend="vllm-static", dtype="bfloat16"))
    assert est.pool_bytes + est.outside_bytes == est.total_bytes
    for term in est.terms:
        assert term.side in ("pool", "outside", "eager")


# --- looped trunks (Inkling 2) ---------------------------------------------------------------------


class _LoopConfig:
    """Inkling 2 Mini's shape as transformers reports it: 24 decoder layers, 6-17 run three times."""

    num_hidden_layers = 24
    loop_layer_index_start = 6
    loop_layer_index_end = 18
    loop_num_passes = 3


def test_a_looped_trunk_is_sized_per_visit() -> None:
    kinds = tuple("full_attention" if i % 4 == 3 else "sliding_attention" for i in range(24))
    visits, per_visit = mem.looped_layers(_LoopConfig(), 24, kinds)
    assert visits == 48
    assert per_visit is not None and len(per_visit) == 48
    # Each pass of a core layer keeps its own cache, so its kind appears once per pass.
    assert per_visit[6] == per_visit[18] == per_visit[30] == kinds[6]
    assert per_visit[42:] == kinds[18:]


def test_an_unlooped_trunk_is_left_alone() -> None:
    class Plain:
        num_hidden_layers = 24

    assert mem.looped_layers(Plain(), 24, None) == (24, None)


def test_static_buffers_and_kv_scale_with_visits_not_decoder_layers() -> None:
    physical = facts(n_layers=24)
    looped = mem.ModelMemoryFacts(**{**vars(physical), "n_layers": 48, "physical_layers": 24})
    spec = mem.WorkloadSpec(backend="vllm-static", static_points=("resid_post",), max_num_batched_tokens=2048)
    assert spec.static_elements(looped) == 2 * spec.static_elements(physical)
    assert mem.kv_bytes_per_token(looped) == 2 * mem.kv_bytes_per_token(physical)


def test_a_multimodal_floor_is_the_narrowest_batch_priced() -> None:
    model = mem.ModelMemoryFacts(**{**vars(facts()), "min_batched_tokens": 8192})
    spec = mem.WorkloadSpec(backend="vllm", max_num_batched_tokens=2048).with_defaults(model)
    assert spec.max_num_batched_tokens == 8192
    unconstrained = mem.WorkloadSpec(backend="vllm").with_defaults(facts())
    assert unconstrained.max_num_batched_tokens == 2048


# --- KV cache shapes that differ by layer ---------------------------------------------------------


def _attention_config(**overrides):
    """A config whose layers all cache 8 heads of 128, before the overrides."""
    fields = {
        "num_hidden_layers": 6,
        "hidden_size": 1024,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 1000,
        "sliding_window": 512,
        "layer_types": ["sliding_attention"] * 4 + ["full_attention"] * 2,
        "dtype": "bfloat16",
    }
    return types.SimpleNamespace(**{**fields, **overrides})


@pytest.mark.parametrize(
    ("overrides", "layouts", "elements"),
    [
        pytest.param({}, (), 6 * 8 * 256, id="uniform"),
        pytest.param(
            {"swa_num_key_value_heads": 16, "swa_head_dim": 128},
            ((4, 16, 16 * 256), (2, 8, 8 * 256)),
            4 * 16 * 256 + 2 * 8 * 256,
            id="more-heads-on-sliding-layers",
        ),
        pytest.param(
            {"global_head_dim": 512, "num_global_key_value_heads": 2, "attention_k_eq_v": True},
            ((4, 8, 8 * 256), (2, 2, 2 * 1024)),
            4 * 8 * 256 + 2 * 2 * 1024,
            id="wider-heads-on-full-layers",
        ),
        pytest.param({"num_kv_shared_layers": 3}, ((3, 8, 8 * 256),), 3 * 8 * 256, id="shared-layers-cache-nothing"),
    ],
)
def test_the_kv_cache_is_priced_layer_by_layer(monkeypatch, overrides, layouts, elements):
    _hub_repo(monkeypatch, {"embed_tokens.weight": ("BF16", [1000, 1024])}, on_disk=2_048_000)
    monkeypatch.setattr(mem, "hub_kv_quant_algo", lambda *_: "")
    model = mem.model_memory_facts("test/layers", config=_attention_config(**overrides))
    assert mem.kv_bytes_per_token(model) == elements * 2
    assert model.kv_layouts == layouts


def test_kv_sharding_stops_at_each_layers_own_head_count():
    """At 16 ranks the 16-head layers still halve and the 8-head ones have stopped dividing."""
    model = dataclasses.replace(facts(n_layers=6), kv_layouts=((4, 16, 4096), (2, 8, 2048)))
    total = 4 * 4096 + 2 * 2048
    assert mem.kv_shards(model, 8) == 8
    assert total / mem.kv_shards(model, 16) == pytest.approx(4 * 4096 / 16 + 2 * 2048 / 8)


def test_a_looped_trunk_repeats_its_layers_kv_shapes(monkeypatch):
    _hub_repo(monkeypatch, {"embed_tokens.weight": ("BF16", [1000, 1024])}, on_disk=2_048_000)
    monkeypatch.setattr(mem, "hub_kv_quant_algo", lambda *_: "")
    config = _attention_config(
        swa_num_key_value_heads=16, loop_layer_index_start=1, loop_layer_index_end=5, loop_num_passes=3
    )
    # Layers 1-3 slide and layer 4 is full, three times over; layer 0 slides and layer 5 is full.
    assert mem.model_memory_facts("test/loop", config=config).kv_layouts == ((10, 16, 4096), (4, 8, 2048))


# --- bitsandbytes ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bits", "packed"),
    [
        (
            4,
            {
                "q_proj.weight": ("U8", [64 * 32, 1]),
                "q_proj.weight.absmax": ("U8", [64]),
                "q_proj.weight.nested_absmax": ("F32", [1]),
                "q_proj.weight.quant_map": ("F32", [16]),
                "q_proj.weight.quant_state.bitsandbytes__nf4": ("U8", [170]),
            },
        ),
        (8, {"q_proj.weight": ("I8", [64, 64]), "q_proj.SCB": ("F32", [64]), "q_proj.weight_format": ("U8", [])}),
    ],
)
def test_bitsandbytes_weights_are_counted_unpacked_and_loaded_packed(monkeypatch, bits, packed):
    _hub_repo(monkeypatch, {"embed_tokens.weight": ("BF16", [100, 64]), **packed}, on_disk=20_000)
    quantization = {"quant_method": "bitsandbytes", f"load_in_{bits}bit": True}
    config = types.SimpleNamespace(quantization_config=quantization, dtype="bfloat16")
    weights = mem.weight_bytes(config=config, hf_model_id="test/bnb")
    assert weights.param_count == 100 * 64 + 64 * 64
    # A dtype casts only the modules bitsandbytes left alone; the packed ones are never expanded.
    assert weights.bytes_for_load("bfloat16") == 20_000
    assert weights.bytes_for_load("float32") == 20_000 + 100 * 64 * 2
    assert weights.dequantized_bytes() is None
