"""``EagerModel``: a thin, autograd-capable wrapper over a raw HuggingFace CausalLM.

Loads the plain ``transformers`` model in standard eager PyTorch (op-by-op, autograd
intact) with ``no_processing`` semantics (no weight folding/centering — TransformerLens's
``from_pretrained_no_processing`` did the same). Because we run the real model and hook the
real submodules, every architecture gotcha (RoPE, RMSNorm offset, embed scaling, softcap,
masks) is applied for free inside ``forward()``.

The canonical identifier is the **raw HuggingFace repo id** (e.g. ``"openai-community/gpt2"``,
``"google/gemma-2-2b"``). There is no Neuronpedia/TransformerLens name aliasing here — the
caller passes the HF id directly.

Never imports from ``neuronpedia_inference``.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import transformers
from transformers import MODEL_FOR_CAUSAL_LM_MAPPING, AutoModelForCausalLM, AutoTokenizer

from interp_engine.hf_config import AutoConfig

if TYPE_CHECKING:
    # transformers 5 renamed the config base class ``PretrainedConfig`` -> ``PreTrainedConfig``.
    # Importing the new spelling at runtime would raise on 4.57, which pyproject declares as the
    # floor and which downstream consumers really do pin -- circuit-tracer caps transformers at
    # <=4.57.3, because transformer-lens and nnsight do not support 5 yet. This name is only ever
    # an annotation, and annotations are strings here, so keeping the import type-only satisfies
    # both versions. Anything that needs the class at runtime must add a version fork instead.
    from transformers import PreTrainedConfig

    from interp_engine.steer import GenStep

from interp_engine import facts, moe_routing
from interp_engine.address import Address, to_address
from interp_engine.api import (
    DirectionLogitsTopK,
    DirectionSet,
    EngineDescription,
    FinalNormFold,
    LensSpec,
    LensStep,
    ProjectedGeneration,
    ProjectionStep,
    TopProjection,
)
from interp_engine.arch import ArchSpec, resolve_arch
from interp_engine.autograd_support import GradSupport, eager_grad_support
from interp_engine.chat_formatters import resolve_chat_formatter
from interp_engine.describe import describe_model
from interp_engine.directions import (
    StepPairer,
    apply_set,
    check_directions,
    project_by_capture,
    project_generation_by_capture,
    project_top_by_capture,
)
from interp_engine.facts import factored_projection, text_config
from interp_engine.loop import visit_index
from interp_engine.points import LOOP_MESSAGE_POINTS, PointSpec, Scope, known_names, loop_names, point_spec, points_for
from interp_engine.protocol import (
    REFUSAL_ERRORS,
    Completion,
    Point,
    checked_prompt_embeds,
    checked_rows,
    checked_vocab_ids,
    layer_out_of_range,
)
from interp_engine.residual_basis import ResidualBasis, eager_residual_basis
from interp_engine.sampling import RecommendedSampling, SamplingSettings, read_recommended_sampling, resolve_sampling
from interp_engine.tokenize import Tokenize

logger = logging.getLogger(__name__)

#: Config -> model mappings that say transformers can *build* a checkpoint natively: the causal-LM
#: one, then the multimodal ones `_load_hf_model` falls back to. Looked up by name because the
#: vision-to-seq mapping exists on transformers 4.x and not on 5.x.
_NATIVE_MODEL_MAPPINGS: tuple[Any, ...] = tuple(
    mapping
    for mapping in (
        MODEL_FOR_CAUSAL_LM_MAPPING,
        getattr(transformers, "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING", None),
        getattr(transformers, "MODEL_FOR_VISION_2_SEQ_MAPPING", None),
    )
    if mapping is not None
)

#: The mHC rows resolved together, off whichever hyper-connection modules the block spells.
#: `resid_streams` is not here: it is the block's own output, which `resid_post` already names.
_STREAM_POINTS: frozenset[str] = frozenset(
    f"{site}_stream_{quantity}" for site in facts.HYPER_CONNECTION_SITES for quantity in ("collapse", "write", "mix")
)


def _composite_text_config(hf_model_id: str, *, trust_remote_code: bool) -> Any | None:
    """The ``text_config`` of a composite (multimodal) config, or ``None`` if it isn't composite."""
    cfg = AutoConfig.from_pretrained(hf_model_id, trust_remote_code=trust_remote_code)
    text_cfg = text_config(cfg)
    return text_cfg if text_cfg is not cfg else None


def resolve_trust_remote_code(hf_model_id: str, requested: bool | None) -> bool:
    """``requested``, or — when it is ``None`` — whether this checkpoint *needs* its bundled code.

    A checkpoint that ships modeling code and also has a class in the installed transformers is
    better loaded natively. The bundled copy is frozen at whatever transformers existed when the
    weights were uploaded, so it is the older of the two implementations and the one that breaks
    first: Phi-3-mini's, Nemotron-3-Nano's, Phi-mini-MoE's and DeepSeek-V2-Lite's all fail to
    import against current transformers, and all four have a native class that loads the same
    weights. Where transformers has no class for the family (EXAONE), the bundled code is the only
    implementation there is and has to be trusted.

    Asking transformers which case a checkpoint is in, rather than listing the checkpoints in
    either, is both shorter than the list and reaches mirrors and local copies of them.
    """
    if requested is not None:
        return requested
    try:
        cfg = AutoConfig.from_pretrained(hf_model_id, trust_remote_code=False)
    except Exception:  # noqa: BLE001 - the config class itself is remote-only: nothing to prefer
        return True
    # `AutoConfig` succeeding only means transformers knows the *config*. The model mappings are
    # what say it also has a model to build: `PhiMoEConfig` is native while the class that
    # resolves from it is transformers' own `PhimoeForCausalLM`, so the config probe alone would
    # wrongly clear a checkpoint whose model still had to come from the hub. The two multimodal
    # mappings are the ones `_load_hf_model` falls back to for a composite config: Kimi-K2.6's
    # `Kimi_K25Config` is in neither causal-LM mapping and in the image-text-to-text one, and its
    # bundled `modeling_deepseek.py` no longer imports against current transformers.
    return not any(type(cfg) in mapping for mapping in _NATIVE_MODEL_MAPPINGS)


def _ct_helpers() -> tuple[Any, Any] | None:
    """compressed-tensors' module predicate and per-module decompressor, or None when not installed."""
    try:
        from compressed_tensors.compressors.base import decompress_module  # pyright: ignore[reportMissingImports]
        from compressed_tensors.quantization.utils import is_module_quantized  # pyright: ignore[reportMissingImports]
    except ImportError:
        return None
    return is_module_quantized, decompress_module


def _holds_offloaded_weights(module: nn.Module) -> bool:
    """Whether accelerate's offload map has a real tensor for any parameter of ``module``.

    An offloaded module is meta on the module tree either way; only the map says whether the
    weights exist. A module no shard filled sits in the map as the same meta placeholders.
    """
    align = getattr(module, "_hf_hook", None)
    if not getattr(align, "offload", False):
        return False
    weights = getattr(align, "weights_map", None)
    if weights is None:
        return False
    for param_name, _ in module.named_parameters(recurse=False):
        try:
            value = weights[param_name]
        except (KeyError, IndexError):
            continue
        device = getattr(value, "device", None)
        if device is not None and device.type != "meta":
            return True
    return False


def _settle_compressed_tensors(hf_model: nn.Module) -> None:
    """Run compressed-tensors' first-forward decompression now, skipping what it cannot touch.

    transformers leaves a ``compressed-tensors`` checkpoint's linear layers packed until the first
    forward, when a pre-hook decompresses every module marked quantized. That hook dies on a module
    whose packed tensors were never loaded: Kimi-K2.6 marks its vision tower and projector quantized
    because the checkpoint's ``ignore`` patterns (``vision_tower.*``) miss the ``model.`` prefix the
    native class puts in front of them, so 164 ``Linear`` modules carry ``weight_packed`` and
    ``weight_shape`` tensors no shard fills -- and the text stack never runs them. Decompressing here
    lets those be skipped and named, where the hook would raise on the first forward.

    "Never loaded" is read off the loading report (:data:`MISSING_KEYS_ATTR`), not off the module:
    such a module is meta when accelerate never placed it, meta in the offload map when it did and
    the card was full, and a real tensor of fresh init values when it landed on a card -- and the
    third looks exactly like a loaded module until compressed-tensors chokes on its zero
    ``weight_shape``. A loaded module accelerate offloaded to host RAM is refused instead: its packed
    tensors live in the offload map, and decompressing there is not something this handles.
    """
    hook = getattr(hf_model, "ct_decompress_hook", None)
    helpers = _ct_helpers()
    if hook is None or helpers is None:
        return
    is_module_quantized, decompress_module = helpers
    quantizer = getattr(hf_model, "hf_quantizer", None)
    fmt = getattr(getattr(quantizer, "compressor", None), "force_compression_format", None)
    missing = getattr(hf_model, MISSING_KEYS_ATTR, frozenset())
    skipped: list[str] = []
    for name, module in hf_model.named_modules(remove_duplicate=True):
        if not is_module_quantized(module):
            continue
        never_loaded = any(f"{name}.{param}" in missing for param, _ in module.named_parameters(recurse=False))
        if never_loaded or any(p.device.type == "meta" for p in module.parameters(recurse=False)):
            if not never_loaded and _holds_offloaded_weights(module):
                raise RuntimeError(
                    f"{name}: compressed-tensors weights offloaded to host RAM cannot be decompressed; "
                    "give the load enough GPU memory to keep this module resident"
                )
            skipped.append(name)
            continue
        decompress_module(module, fmt)
    hook.remove()
    del hf_model.ct_decompress_hook
    if skipped:
        logger.warning(
            "%d module(s) marked quantized had no packed weights loaded and stay as built (first: %s)",
            len(skipped),
            skipped[0],
        )


def _load_tokenizer(hf_model_id: str, trust_remote: bool) -> Any:
    """The checkpoint's tokenizer, bundled code allowed when the native route cannot build one.

    The model and its tokenizer do not have to come from the same place. Kimi-K2.6 has a native
    model class and a tokenizer that exists only as the checkpoint's ``tokenization_kimi.py``: with
    remote code off, transformers tries to convert it and fails. A tokenizer's bundled code is a
    few hundred lines over ``tiktoken`` or ``sentencepiece`` and does not break the way frozen
    modeling code does, so it is the safe half to fall back on -- the model stays native.
    """
    try:
        return AutoTokenizer.from_pretrained(hf_model_id, trust_remote_code=trust_remote)
    except Exception as exc:  # noqa: BLE001 - whatever the native route raised, the bundled one is next
        if trust_remote:
            raise
        logger.info("Native tokenizer for %s failed (%s); loading the checkpoint's own", hf_model_id, exc)
        return AutoTokenizer.from_pretrained(hf_model_id, trust_remote_code=True)


def _release_failed_attempt(exc: Exception) -> Exception:
    """Keep a failed load's error, drop what it is still holding on the device.

    Each candidate class below loads the *whole* checkpoint, and now that placement happens at load
    time that means onto the card. An exception keeps its ``__traceback__``, whose frames still
    reference the half-built model, so carrying one into the next attempt would leave the previous
    attempt's weights on the device -- and the next class would then fail for want of memory rather
    than on its own merits, which is the more useful error. Host RAM absorbed this quietly because it
    is several times the size; VRAM does not.

    The traceback is what has to go, and the type and message are what is worth keeping, so this
    returns the error stripped rather than dropping it: the ``raise ... from`` at the end of the
    caller still names why the last candidate refused.
    """
    exc.__traceback__ = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return exc


#: transformers' own note that DeepGEMM and Triton disagree end-to-end on B200, and that the pair of
#: settings below is the way off DeepGEMM. Pinned to the v5.16.1 commit so the lines stay put.
TRANSFORMERS_DEEPGEMM_NOTE = (
    "https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/"
    "src/transformers/integrations/finegrained_fp8.py#L252-L254"
)


class HubKernelUnsupported(RuntimeError):
    """A Hub kernel transformers wants is not built for this GPU, and its fallback never runs."""


def _hub_kernel_arch_refusal() -> str | None:
    """The `kernels` arch refusal for DeepGEMM on this device, or None if the forward will survive.

    `kernels` 0.16.1 refuses a prebuilt kernel whose declared architectures miss the current device
    and raises ``RuntimeError`` to say so. ``transformers.integrations.hub_kernels.lazy_load_kernel``
    catches only ``FileNotFoundError`` and ``AssertionError``, so that error escapes instead of
    returning ``None`` and reaching the Triton fallback its callers already have ready.

    Asking here is the same call the forward makes, which is the point: the weights load fine and
    the refusal only arrives once an FP8 path runs, so a caller otherwise meets it partway through a
    capture. Matching on the message is the only handle -- the type is a bare ``RuntimeError`` and
    the class lives in a package we do not depend on.
    """
    try:
        from transformers.integrations.hub_kernels import lazy_load_kernel
    except ImportError:
        return None
    try:
        lazy_load_kernel("deep-gemm")
    except Exception as err:  # noqa: BLE001 - the type is bare; the message is the signal
        text = str(err)
        if "does not support the current device" in text and "architectures of the build" in text:
            return text
    return None


#: The two ``experts_implementation`` values that route the MoE experts through DeepGEMM.
_DEEPGEMM_EXPERTS = ("deepgemm", "deepgemm_megamoe")
#: transformers reads this per call, inside ``fp8_linear``, so setting it before a load is in time.
DISABLE_DEEPGEMM_LINEAR = "TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR"


def _wants_deepgemm(config: Any) -> bool:
    """Whether either FP8 path will still reach for DeepGEMM on the next forward.

    Two paths, disabled two different ways: the dense FP8 linear by an environment variable, the MoE
    experts by which implementation the config names. A caller who has turned both off is not going
    to meet the refusal, so there is nothing to warn them about.
    """
    if os.environ.get(DISABLE_DEEPGEMM_LINEAR, "0") != "1":
        return True
    return str(getattr(config, "_experts_implementation", "") or "") in _DEEPGEMM_EXPERTS


def _is_fp8(quant_method: str | None) -> bool:
    return quant_method is not None and "fp8" in quant_method.lower()


def deepgemm_fallback_kwargs(hf_model_id: str) -> dict[str, Any]:
    """``model_kwargs`` that keep this checkpoint off DeepGEMM, or ``{}`` where it is not needed.

    Empty unless the checkpoint is FP8 *and* this GPU is one the ``deep-gemm`` Hub build does not
    target -- the case :class:`HubKernelUnsupported` refuses. Loading with these reaches the Triton
    path transformers means to fall back to, and reaches it exactly: measured on a B200 against the
    same checkpoint loaded through a patched ``lazy_load_kernel``, all four captured layers of
    DeepSeek-V4-Flash-0731 came back bit-identical (cosine 1.0, max abs diff 0) with the same
    generated text. It is also far the quicker way to decline -- 90s against ~25 minutes for one
    forward and 16 tokens, because the implementation named here is a better expert path than the
    one a bare refusal falls back to.

    Opt-in, and deliberately not applied by ``EagerModel`` itself: which experts implementation runs
    is a numerics decision, and a library that quietly rewrites one is worse than a library that
    says no. The two harnesses in this repo -- the validator's eager adapter and the benchmark
    runner -- call this, so an unattended sweep on a Blackwell box measures the checkpoint instead of
    skipping the row (and with `eager` the reference, skipping it costs every other engine's cell
    too). It lives here rather than in either of them for the reason
    ``_mandatory_engine_kwargs`` gives: a rule spelled out once per harness is a rule that goes
    missing from the thing a deployment imports.

    Sets :data:`DISABLE_DEEPGEMM_LINEAR` as a side effect, since that half of the pair has no kwarg.
    """
    if not torch.cuda.is_available():
        return {}
    try:
        cfg = AutoConfig.from_pretrained(hf_model_id, trust_remote_code=True)
    except Exception:  # noqa: BLE001 - an unreadable config is the load's problem to report
        return {}
    quantization = getattr(cfg, "quantization_config", None) or {}
    method = (
        quantization.get("quant_method")
        if isinstance(quantization, dict)
        else getattr(quantization, "quant_method", None)
    )
    if not _is_fp8(str(getattr(method, "value", method)) if method is not None else None):
        return {}
    if _hub_kernel_arch_refusal() is None:
        return {}
    os.environ[DISABLE_DEEPGEMM_LINEAR] = "1"
    # Only a sparse trunk has experts to reimplement; on a dense FP8 checkpoint the linear path is
    # the whole exposure, and naming an experts implementation it has no experts for would be a
    # kwarg transformers has nowhere to put.
    return {"experts_implementation": "grouped_mm"} if facts.n_experts(cfg) > 0 else {}


def _check_hub_kernels(hf_model_id: str, quant_method: str | None, config: Any) -> None:
    """Refuse an FP8 checkpoint whose first forward would die on a Hub kernel built for another GPU.

    Only FP8 reaches for DeepGEMM, and only on CUDA, so nothing else pays for the probe.
    """
    if not _is_fp8(quant_method) or not torch.cuda.is_available() or not _wants_deepgemm(config):
        return
    refusal = _hub_kernel_arch_refusal()
    if refusal is None:
        return
    raise HubKernelUnsupported(
        f"{hf_model_id} would die on its first forward. transformers reaches for the `deep-gemm` Hub "
        "kernel on FP8 paths and this GPU is not one its build targets; `kernels` >= 0.16.1 raises "
        "RuntimeError to say so, and `lazy_load_kernel` catches only FileNotFoundError and "
        "AssertionError, so the Triton fallback it would have taken is unreachable.\n"
        f"Refusal: {refusal}\n"
        "Set TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR=1 in the environment and pass "
        '`model_kwargs={"experts_implementation": "grouped_mm"}`, which keeps both FP8 paths off '
        "DeepGEMM. transformers recommends that same pair on B200 for an unrelated DeepGEMM accuracy "
        f"problem: {TRANSFORMERS_DEEPGEMM_NOTE}\n"
        "The vLLM backend is unaffected -- it vendors its own DeepGEMM."
    )


#: Attribute set on every model :func:`_load_hf_model` returns: the checkpoint keys transformers
#: reported missing, i.e. parameters it initialized because no shard filled them.
MISSING_KEYS_ATTR = "ie_missing_keys"


def _from_pretrained(cls: Any, hf_model_id: str, load_kwargs: dict[str, Any]) -> nn.Module:
    """``cls.from_pretrained`` with the loading report kept: which keys no shard filled.

    ``_settle_compressed_tensors`` needs that list. A module transformers marked quantized but
    never loaded packed weights for cannot be told apart on the module tree once it sits on a card
    -- its tensors are as real as any other, only freshly initialized -- and the report is the one
    place transformers says so.
    """
    hf_model, info = cls.from_pretrained(hf_model_id, output_loading_info=True, **load_kwargs)
    setattr(hf_model, MISSING_KEYS_ATTR, frozenset(info.get("missing_keys", ()) or ()))
    _refuse_unused_quant_tensors(hf_model_id, hf_model, info.get("unexpected_keys", ()) or ())
    return hf_model


#: Tensor names that only a quantized module reads. One left unused means its module was loaded
#: as a plain layer, from the packed or scaled values: a model that runs and is wrong.
_QUANT_TENSORS = frozenset(
    {
        "weight_scale_inv",
        "weight_scale",
        "weight_scale_2",
        "weight_global_scale",
        "weight_packed",
        "weight_zero_point",
        "input_scale",
        "input_global_scale",
        "qweight",
        "qzeros",
        "scales",
        "g_idx",
    }
)


def _refuse_unused_quant_tensors(hf_model_id: str, hf_model: nn.Module, unexpected: Any) -> None:
    """Refuse a load that left a quantization tensor unused on a module the model has.

    A key for a module the model does not build (an ``mtp`` head, a dropped tower) is not a sign of
    this, so only keys that resolve to a module are counted.
    """
    modules = dict(hf_model.named_modules())
    unused = sorted(
        key for key in unexpected if key.rpartition(".")[2] in _QUANT_TENSORS and key.rpartition(".")[0] in modules
    )
    if unused:
        shown = ", ".join(unused[:4]) + (f", and {len(unused) - 4} more" if len(unused) > 4 else "")
        raise ValueError(
            f"{hf_model_id}: transformers loaded {len(unused)} quantized tensor(s) as unused ({shown}), "
            "so those modules hold packed or unscaled values as plain weights. The skip list or the "
            "scheme did not match this model's module names."
        )


def _load_hf_model(hf_model_id: str, load_kwargs: dict[str, Any], *, trust_remote_code: bool) -> nn.Module:
    """Load the raw HF model, transparently handling multimodal ``*ForConditionalGeneration`` repos.

    Plain decoder-only checkpoints load via ``AutoModelForCausalLM``. Multimodal /
    conditional-generation checkpoints (e.g. Qwen3.6-27B = ``Qwen3_5ForConditionalGeneration``,
    whose text dims are nested under ``text_config``) aren't mapped by ``AutoModelForCausalLM``, so
    we fall back to the concrete architecture class named in the config (then the image-text-to-text
    auto class). We load the whole checkpoint and only ever drive its text stack — ``resolve_arch``
    resolves the decoder trunk under ``model.language_model`` and the top-level ``lm_head``, so the
    vision/audio towers are never hooked or run (text-only forward passes ignore them).

    A composite checkpoint that ships quantized goes straight to that class. Its scheme sits on the
    outer config, and ``AutoModelForCausalLM`` narrows to the text config, which drops it: the
    weights then load as stored with no quantizer, scales ignored. Qwen/Qwen3.6-27B-FP8 loaded that
    way gave mid-layer residual norms of ~4e14 against ~85 for the bf16 checkpoint.
    """
    if "quantization_config" not in load_kwargs and _scheme_only_on_outer_config(
        hf_model_id, trust_remote_code=trust_remote_code
    ):
        logger.info("%s ships quantized under a composite config; loading its own class", hf_model_id)
        return _load_composite(hf_model_id, load_kwargs, trust_remote_code=trust_remote_code)
    try:
        return _from_pretrained(AutoModelForCausalLM, hf_model_id, load_kwargs)
    except AttributeError as err:
        # A composite config reached a text-only model class, which then failed reading a text
        # attribute off it. transformers narrows composite -> text itself, but only when the
        # mapped class's ``config_class`` IS the class registered as the config's ``text_config``
        # -- an object-identity comparison. vLLM registers its own config classes for some model
        # types (qwen3_5 among them) when an engine starts, which replaces that entry process-wide
        # and makes the comparison fail, so the narrowing is silently skipped. In a process that
        # has run vLLM, eager loading of such a model dies here. Doing the narrowing ourselves is
        # equivalent to what transformers does when the comparison holds.
        text_cfg = _composite_text_config(hf_model_id, trust_remote_code=trust_remote_code)
        if text_cfg is None:
            raise
        logger.info(
            "%s: %s; retrying with the text config passed explicitly (composite config was not narrowed)",
            hf_model_id,
            err,
        )
        return _from_pretrained(AutoModelForCausalLM, hf_model_id, {**load_kwargs, "config": text_cfg})
    except ValueError as err:
        msg = str(err)
        # Only a genuine "this AutoModel can't map this architecture" error should trigger the
        # multimodal fallback; anything else (bad kwargs, corrupt weights) must surface. The third
        # spelling is transformers refusing, with remote code off, a checkpoint whose `auto_map`
        # names a bundled causal LM and whose native class hangs off another auto class: Kimi-K2.6
        # maps `AutoModelForCausalLM` to its own code while transformers builds it natively only as
        # image-text-to-text.
        if not any(
            s in msg for s in ("Unrecognized configuration class", "AutoModelForCausalLM", "contains custom code")
        ):
            raise
        logger.info("AutoModelForCausalLM can't map %s; trying multimodal text-stack load", hf_model_id)
    return _load_composite(hf_model_id, load_kwargs, trust_remote_code=trust_remote_code)


def _fp8_quantizer_fails(cfg: Any) -> bool:
    """transformers 5.11 to 5.16 fail every fine-grained FP8 load of a model with a tensor-parallel plan."""
    from packaging.version import Version

    has_tp_plan = any(getattr(c, "base_model_tp_plan", None) for c in (cfg, cfg.get_text_config()))
    return has_tp_plan and Version("5.11") <= Version(transformers.__version__) < Version("5.17")


def _dequantized_on_load(cfg: Any) -> bool:
    """Whether transformers' own weight conversion for this family dequantizes the checkpoint as it loads.

    A few families ship only a quantized checkpoint that no quantizer reads, and transformers converts
    their weights to the model dtype in its per-family loading ops instead: Inkling 2's NVFP4 experts
    (``Inkling2LoopDequantizeExperts``). Asked of the conversion table itself, so a family is accepted
    exactly when the installed transformers carries such an op for it.
    """
    try:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    except ImportError:
        return False
    types = {getattr(cfg, "model_type", None), getattr(cfg.get_text_config(), "model_type", None)}
    for model_type in filter(None, types):
        try:
            conversions = get_checkpoint_conversion_mapping(model_type) or []
        except Exception:  # noqa: BLE001 - an unknown type has no conversion
            continue
        for conversion in conversions:
            if any("Dequantize" in type(op).__name__ for op in getattr(conversion, "operations", None) or ()):
                return True
    return False


def _refuse_unreadable_scheme(hf_model_id: str, *, trust_remote_code: bool) -> None:
    """Refuse a checkpoint whose quantization transformers has no loader for, before a weight loads.

    transformers warns and skips such a scheme, then reads the stored values as plain weights: a
    load error where the packed shapes differ, and a model of garbage where they happen to match.
    """
    try:
        cfg = AutoConfig.from_pretrained(hf_model_id, trust_remote_code=trust_remote_code)
    except Exception:  # noqa: BLE001 - an unreadable config is the load's problem to report
        return
    scheme = getattr(cfg, "quantization_config", None) or getattr(cfg.get_text_config(), "quantization_config", None)
    method = scheme.get("quant_method") if isinstance(scheme, dict) else getattr(scheme, "quant_method", None)
    if method is None:
        return
    method = str(getattr(method, "value", method))
    from transformers.quantizers.auto import AUTO_QUANTIZER_MAPPING

    if method == "fp8" and _fp8_quantizer_fails(cfg):
        raise ValueError(
            f"{hf_model_id} is a fine-grained FP8 checkpoint, which transformers "
            f"{transformers.__version__} cannot load for a model with a tensor-parallel plan: its FP8 "
            "quantizer fails in update_tp_plan. Use transformers>=5.17, or a vLLM backend."
        )
    if method in AUTO_QUANTIZER_MAPPING or method.startswith("bitsandbytes"):
        return
    if _dequantized_on_load(cfg):
        return
    raise ValueError(
        f"{hf_model_id} is quantized with {method!r}, which transformers {transformers.__version__} has no "
        "loader for, so backend='eager' cannot run it: transformers would skip the scheme and read the "
        "packed values as weights. A vLLM backend may read it."
    )


def _scheme_only_on_outer_config(hf_model_id: str, *, trust_remote_code: bool) -> bool:
    """Whether the checkpoint's quantization is stated on a composite config and not its text config."""
    try:
        cfg = AutoConfig.from_pretrained(hf_model_id, trust_remote_code=trust_remote_code)
    except Exception:  # noqa: BLE001 - an unreadable config is the load's problem to report
        return False
    text = cfg.get_text_config()
    return (
        text is not cfg
        and getattr(cfg, "quantization_config", None) is not None
        and getattr(text, "quantization_config", None) is None
    )


def _segment_skips(cfg: Any) -> bool:
    """Make a skip list match whole dotted segments of the composite's module names.

    transformers reads each name as a regex prefix, or as a suffix. Before 5.21, Qwen3.6-FP8's
    ``layers.N.mlp.gate`` also skips ``layers.N.mlp.gate_proj``; AWQ's ``visual`` (a substring
    for vLLM) skips nothing. A name written for the text model, ``model.layers.N``, is also given
    its composite path, ``model.language_model.layers.N``. A name with regex syntax is kept as is.
    """
    qc = getattr(cfg, "quantization_config", None)
    if not isinstance(qc, dict):
        return False
    names = qc.get("modules_to_not_convert")
    if not names:
        return False
    segments: list[str] = []
    for name in names:
        plain = name.rstrip(".")
        if re.search(r"[\\*+?()\[\]{}|^$]", plain):
            segments.append(name)
            continue
        paths = [plain]
        if plain.startswith("model.layers."):
            paths.append("model.language_model." + plain[len("model.") :])
        segments += [r"(.*\.)?" + re.escape(path) + r"(\..*)?$" for path in paths]
    qc["modules_to_not_convert"] = segments
    return True


def _load_composite(hf_model_id: str, load_kwargs: dict[str, Any], *, trust_remote_code: bool) -> nn.Module:
    """Load a multimodal checkpoint by the class its config names, then by the multimodal auto classes."""
    cfg = AutoConfig.from_pretrained(hf_model_id, trust_remote_code=trust_remote_code)
    if "config" not in load_kwargs and _segment_skips(cfg):
        load_kwargs = {**load_kwargs, "config": cfg}
    last_err: Exception | None = None
    # Primary: the concrete architecture class named in the config (e.g. Qwen3_5ForConditionalGeneration).
    for arch_name in getattr(cfg, "architectures", None) or []:
        model_cls = getattr(transformers, arch_name, None)
        if model_cls is not None and hasattr(model_cls, "from_pretrained"):
            try:
                return _from_pretrained(model_cls, hf_model_id, load_kwargs)
            except Exception as e:  # noqa: BLE001 - fall through to the auto classes
                last_err = _release_failed_attempt(e)
    # Fallback: the multimodal auto classes (these also yield a *ForConditionalGeneration).
    for auto_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
        auto_cls = getattr(transformers, auto_name, None)
        if auto_cls is not None:
            try:
                return _from_pretrained(auto_cls, hf_model_id, load_kwargs)
            except Exception as e:  # noqa: BLE001
                last_err = _release_failed_attempt(e)
    cause = f": {type(last_err).__name__}: {last_err}" if last_err is not None else ""
    raise RuntimeError(f"Could not load {hf_model_id!r} as a causal LM or a multimodal text stack{cause}") from last_err


STR_TO_DTYPE: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _normalize_dtype(dtype: str | torch.dtype | None) -> torch.dtype | str | None:
    # "auto" is passed straight through to HF from_pretrained, which loads the checkpoint in its
    # native (config `torch_dtype`) precision — the right default for anything but tight fp32 parity.
    if dtype is None or dtype == "auto" or isinstance(dtype, torch.dtype):
        return dtype
    if dtype not in STR_TO_DTYPE:
        raise ValueError(f"Unknown dtype {dtype!r}; expected 'auto' or one of {list(STR_TO_DTYPE)}")
    return STR_TO_DTYPE[dtype]


def _require_hookable(module: nn.Module, name: str, layer: int | None, architecture: str) -> None:
    """Refuse a resolution that landed on a module no hook can fire on.

    A container -- an ``nn.ModuleList``, an ``nn.ModuleDict`` -- accepts ``register_forward_hook``
    and simply never calls it, because it has no ``forward``. So resolving to one produced a hook
    that silently did nothing: ``capture`` did eventually notice ("Captured nothing at ...")
    but anything that only *resolves* saw a success, which is how the coverage audit recorded a pass
    for LongcatFlash's attention points while they were bound to the ``ModuleList`` holding the two
    real attentions.

    Checked here, once, rather than at each of the resolver's thirty-odd returns.
    """
    if isinstance(module, nn.ModuleList | nn.ModuleDict) or type(module).forward is nn.Module.forward:
        where = f"{name!r}" + (f" at layer {layer}" if layer is not None else "")
        raise ValueError(
            f"{where} on {architecture} resolved to a {type(module).__name__}, which has no forward "
            "of its own: a hook registered there would never fire, and the capture would come back "
            "empty rather than wrong. This is a gap in this engine's resolution for the "
            "architecture, not something the caller can rephrase."
        )


class EagerModel:
    """Raw HF CausalLM + tokenizer + config-derived dims + canonical accessors."""

    def __init__(
        self,
        hf_model_id: str,
        *,
        device: str | None = None,
        dtype: str | torch.dtype | None = "float32",
        quantization_config: Any | None = None,
        attn_implementation: str | None = None,
        trust_remote_code: bool | None = None,
        tokenizer: Any | None = None,
        hf_model: nn.Module | None = None,
        model_kwargs: dict[str, Any] | None = None,
        device_map: str | dict[str, Any] | None = None,
        default_prepend_bos: bool = True,
        requires_grad: bool = False,
    ) -> None:
        self.hf_model_id = hf_model_id
        self._requested_device = device
        self._default_prepend_bos = default_prepend_bos
        self._requires_grad = requires_grad
        # Lazily computed in `grad_support`, never here: a verdict must not be part of loading.
        self._grad_support: GradSupport | None = None
        self._lens_jacobians: dict[str, dict[int, torch.Tensor]] = {}
        self._recommended_sampling: RecommendedSampling | None = None
        torch_dtype = _normalize_dtype(dtype)
        model_kwargs = dict(model_kwargs or {})
        # Resolved once, and only when something is actually fetched by id: a caller handing over
        # both an `hf_model` and a `tokenizer` gets no config read, which the meta-device coverage
        # audit depends on -- it builds synthetic trees under ids that resolve to nothing.
        #
        # Under its own name rather than reassigning the parameter, because the two are different
        # things: the parameter is a *request*, where None means "decide for me", and this is the
        # decision, which is always a bool. The initial value is never read -- both of its readers
        # below sit inside branches that imply the one that sets it.
        trust_remote: bool = False
        if hf_model is None or tokenizer is None:
            trust_remote = resolve_trust_remote_code(hf_model_id, trust_remote_code)

        if hf_model is None:
            if quantization_config is None:
                _refuse_unreadable_scheme(hf_model_id, trust_remote_code=trust_remote)
            load_kwargs: dict[str, Any] = {
                "dtype": torch_dtype,
                "trust_remote_code": trust_remote,
                **model_kwargs,
            }
            if quantization_config is not None:
                load_kwargs["quantization_config"] = quantization_config
            if attn_implementation is not None:
                load_kwargs["attn_implementation"] = attn_implementation
            # Wherever the weights belong, transformers is told before it reads them, never afterwards.
            #
            # "Load, then `.to(device)`" reaches the same model, but it is not the same route there:
            # `from_pretrained` builds the whole thing in host RAM first, so the weights have to fit
            # *there* before they are ever asked to fit on the card. A model too big for the card is
            # then killed by the host OOM killer at whatever fraction of the weights exhausts host RAM,
            # while the card sits empty -- so a card-sized overrun surfaces as an uncatchable SIGKILL
            # with no traceback instead of the CUDA OOM it is. float32 gemma-3-12b (45.4 GiB) did
            # exactly that on a 44.4 GiB A40 and again on a 31.3 GiB 5090, both times reporting a peak
            # of 0 bytes on the device. Handing transformers the destination up front streams the
            # shards onto it instead: peak host RAM falls to roughly one shard, the load skips a full
            # device copy, and the failure lands on the device the caller actually named.
            #
            # For a checkpoint that ships quantized the old route was worse still, because it changed
            # the weights rather than merely where they were built: a quantizer with no kernels for the
            # device it loads onto dequantizes to `dtype` to have something runnable, and CPU is such a
            # device for every FP8 scheme. DeepSeek-V4-Flash therefore reached ~285 GiB of bf16 on the
            # way to a card that holds its 156 GiB of FP8 comfortably, and died moving it.
            #
            # A caller's own `device_map` always wins: multi-GPU arrives here as "auto"/"balanced" and
            # accelerate shards the layers itself, which a single named device would fight. Capture and
            # steering are device-agnostic either way -- accelerate moves activations between GPUs, and
            # hooks fire on whichever device each module lives on.
            placement = device_map if device_map is not None else device
            if placement is not None:
                load_kwargs["device_map"] = placement
            logger.info(
                "Loading raw HF model %s (%s%s)",
                hf_model_id,
                torch_dtype,
                f", device_map={placement}" if placement is not None else "",
            )
            hf_model = _load_hf_model(hf_model_id, load_kwargs, trust_remote_code=trust_remote)
            _settle_compressed_tensors(hf_model)

        self.hf_model: nn.Module = hf_model  # type: ignore[assignment]
        self.hf_model.eval()
        # Serving is forward-only (activations, attention, lens read-out, steering — no
        # backward pass), so the default freezes grads to make that contract explicit and
        # avoid building autograd graphs during capture/generation. `requires_grad=True`
        # opts into a differentiable model for research use; it costs activation memory on
        # every capture that keeps its graph, which is why serving does not pay it.
        self.hf_model.requires_grad_(requires_grad)
        self.config = self.hf_model.config
        # After the load, because it reads the resolved quantization config -- and still well before
        # any capture, which is the whole point: the weights load fine and the refusal below would
        # otherwise arrive partway through one.
        _check_hub_kernels(hf_model_id, self.quant_method, self.config)

        if tokenizer is None:
            tokenizer = _load_tokenizer(hf_model_id, trust_remote)
        # Annotated `Any` (not inferred from the `Any | None` parameter): a tokenizer is always
        # present past this point, and callers should not have to narrow away a `None` that
        # cannot occur. It stays untyped because multimodal archs pass a processor here.
        self.tokenizer: Any = tokenizer

        self.arch: ArchSpec = resolve_arch(self.hf_model, self.config)
        self._attn_implementation = getattr(self.config, "_attn_implementation", attn_implementation)
        self.tok = Tokenize(
            self.tokenizer,
            default_prepend_bos=default_prepend_bos,
            device=str(self.device),
            # None for every family whose tokenizer carries its own chat template, which is
            # nearly all of them. Never raises: a model whose code-defined format cannot be
            # loaded still serves everything except chat input.
            formatter=resolve_chat_formatter(
                getattr(self.config, "architectures", None),
                hf_model_id,
                trust_remote_code=trust_remote,
            ),
        )

        # `requires_grad=True` IS a gradient request, so this is its point of use and the same gate
        # every other request goes through -- which is why it does not contradict "gradient support
        # never gates loading": a plain load never reaches this branch. Checked here, at the end,
        # because dtype="auto" is only resolved by actually loading the weights.
        if requires_grad:
            self.grad_support.require_through_forward()
            for caveat in self.grad_support.caveats:
                logger.warning("%s loaded with requires_grad=True: %s", hf_model_id, caveat)

    # --- tokenization (delegates to the Tokenize layer) ---------------------
    def to_tokens(self, text: str | list[str], **kwargs: Any) -> torch.Tensor:
        return self.tok.to_tokens(text, **kwargs)

    def to_str_tokens(self, text: str | torch.Tensor, **kwargs: Any) -> list[str]:
        return self.tok.to_str_tokens(text, **kwargs)

    def to_string(self, tokens: Any) -> str | list[str]:
        return self.tok.to_string(tokens)

    @property
    def tokenizer_prepends_bos(self) -> bool:
        return self.tok.tokenizer_prepends_bos

    @property
    def default_prepend_bos(self) -> bool:
        return self._default_prepend_bos

    @property
    def recommended_sampling(self) -> RecommendedSampling:
        """Read when first asked, never at load: a caller handing over its own ``hf_model`` and
        ``tokenizer`` may use an id that resolves to nothing, and gets an empty answer here."""
        # `getattr`: a test double built without `__init__` has no slot yet.
        stated = getattr(self, "_recommended_sampling", None)
        if stated is None:
            stated = self._recommended_sampling = read_recommended_sampling(self.hf_model_id)
        return stated

    def sampling_settings(
        self,
        *,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        presence_penalty: float | None = None,
    ) -> SamplingSettings:
        """See the protocol."""
        return resolve_sampling(
            self.recommended_sampling,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            presence_penalty=presence_penalty,
        )

    # --- classmethod convenience --------------------------------------------
    @classmethod
    def from_pretrained(
        cls,
        hf_model_id: str,
        *,
        dtype: str | torch.dtype | None = "auto",
        torch_dtype: str | torch.dtype | None = None,
        **kwargs: Any,
    ) -> EagerModel:
        """Load a model the way ``AutoModelForCausalLM.from_pretrained`` does.

        For code being ported off transformers: the call shape is familiar, and the result
        adds capture and steering. ``EagerModel(...)`` is the same thing -- this only spares
        you rewriting the call site.

        Two differences from the constructor's defaults, both to match what transformers
        does rather than what serving wants: ``dtype`` defaults to ``"auto"`` (the
        checkpoint's own precision) instead of ``"float32"``, and ``torch_dtype`` is accepted
        as the deprecated alias transformers still sees in the wild.
        """
        if torch_dtype is not None:
            if dtype not in (None, "auto"):
                raise ValueError("Pass either dtype or torch_dtype, not both (torch_dtype is deprecated)")
            dtype = torch_dtype
        return cls(hf_model_id, dtype=dtype, **kwargs)

    @classmethod
    def from_config_only(cls, hf_model_id: str) -> PreTrainedConfig:
        """Load just the config (used for cheap arch/quirk inspection without weights)."""
        return AutoConfig.from_pretrained(hf_model_id, trust_remote_code=True)

    # --- dims ----------------------------------------------------------------
    @property
    def n_layers(self) -> int:
        return self.arch.n_layers

    @property
    def loop(self) -> Any:
        """The visit order of a looped trunk (:class:`interp_engine.loop.LoopPlan`), or None."""
        return self.arch.loop

    def visit(self, layer: int, pass_: int = 0) -> int:
        """The layer index that addresses physical ``layer`` on loop pass ``pass_``. See :mod:`interp_engine.loop`."""
        return visit_index(self.arch.loop, layer, pass_, len(self.arch.decoder_layers))

    @property
    def n_heads(self) -> int:
        return self.arch.n_heads

    def is_linear_attention_layer(self, layer: int) -> bool:
        """Whether ``layer`` computes no softmax attention. See the protocol."""
        return self.arch.is_linear_attention_layer(layer)

    @property
    def n_kv_heads(self) -> int:
        return self.arch.n_kv_heads

    @property
    def head_dim(self) -> int:
        return self.arch.head_dim

    @property
    def d_model(self) -> int:
        return self.arch.d_model

    @property
    def vocab_size(self) -> int:
        return self.arch.vocab_size

    @property
    def device(self) -> torch.device:
        return next(self.hf_model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.hf_model.parameters()).dtype

    # --- capabilities --------------------------------------------------------
    @property
    def requires_grad(self) -> bool:
        """Whether this model was built to carry gradients (see :attr:`grad_support`)."""
        return self._requires_grad

    @property
    def grad_support(self) -> GradSupport:
        """What kind of gradients this model can provide. Computed on first access, then cached.

        Reads the *loaded* dtype rather than the requested one, so ``dtype="auto"`` is judged by what
        the checkpoint actually turned out to be.
        """
        if self._grad_support is None:
            self._grad_support = eager_grad_support(
                self._requires_grad,
                dtype=str(self.dtype).removeprefix("torch."),
                architectures=getattr(self.config, "architectures", None),
                quantization=self.quant_method,
            )
        return self._grad_support

    @property
    def quant_method(self) -> str | None:
        """The checkpoint's quantization scheme as transformers names it, or None if unquantized.

        Read off the *loaded* config rather than the ``quantization_config`` argument, so a
        pre-quantized checkpoint and a quantize-on-load are answered the same way -- transformers
        writes the resolved config back either way. Total by construction: an unrecognised shape reads
        as unquantized rather than raising, since this only feeds a capability verdict and a wrong
        refusal there would be worse than a missing caveat.
        """
        config = getattr(self.config, "quantization_config", None)
        if config is None:
            return None
        method = config.get("quant_method") if isinstance(config, dict) else getattr(config, "quant_method", None)
        if method is None:
            return None
        # Newer transformers uses a `QuantizationMethod` str-enum, whose `str()` is the member repr.
        return str(getattr(method, "value", method))

    @property
    def hooks_available(self) -> bool:
        """Always True: this backend holds the module tree and hooks it in-process.

        A constant, and still worth having, because it is what lets a caller ask "can this instance
        capture?" without first asking which backend it is. The vLLM twin is the one that can answer
        False (``enforce_eager=False`` -> CUDA graph replay skips the Python forward).
        """
        return True

    @property
    def graph_replay(self) -> bool:
        return False

    @property
    def static_points(self) -> tuple:
        return ()

    @property
    def static_writes(self) -> tuple:
        return ()

    @property
    def residual_basis(self) -> ResidualBasis:
        """How this model's residual stream is structured. See :mod:`interp_engine.residual_basis`.

        Recomputed per access rather than cached, unlike :attr:`grad_support` and unlike the vLLM
        twin. It is three scalars off ``arch.quirks`` into a frozen dataclass, so there is nothing to
        save -- while a cache would go stale the moment ``arch.quirks`` is replaced, which is how a
        family's structure gets simulated on an already-loaded model. ``resolve_point`` consults this
        on every call, so a stale verdict would be worse than a recomputed one.
        """
        return eager_residual_basis(
            n_residual_streams=self.arch.quirks.n_residual_streams,
            parallel_attn_mlp=self.arch.quirks.parallel_attn_mlp,
            architecture=self.arch.architecture,
        )

    @property
    def attn_implementation(self) -> str | None:
        return getattr(self.config, "_attn_implementation", self._attn_implementation)

    @property
    def eager_attention(self) -> bool:
        return self.attn_implementation == "eager"

    def _require_stream_coordinate(self, name: str, stream: int | None) -> None:
        """Whether ``name`` on this model may carry a stream -- see
        :meth:`~interp_engine.residual_basis.ResidualBasis.require_stream_coordinate`.

        A coordinate is a selector, so ignoring one is never a safe default: dropping ``stream=2``
        hands back a correct-looking tensor for a question nobody asked. The arithmetic is on the
        basis rather than here because the vLLM client asks the same question of the same verdict.
        """
        self.residual_basis.require_stream_coordinate(name, stream)

    def _require_block_boundary(self, name: str, layer: int, side: str) -> None:
        """Refuse a block-level residual point at a flattened position inside a block.

        ``resid_pre``/``resid_post`` are the block's own input and output, so on a trunk whose blocks
        run several sublayer pairs they exist only at the first and last position of each block. The
        residual *between* two pairs is formed inside one forward and no module boundary carries it.

        Refusing matters more here than usual, because the plausible wrong answer is so close: the
        block's output really is a residual of the right width at the right token positions -- just
        one or more sublayers later than the address asked for.
        """
        slot = self.arch.slot_for(layer)
        if slot.of == 1:
            return
        if side == "output" and slot.is_last_in_block:
            return
        if side == "input" and slot.is_first_in_block:
            return
        first, last = layer - slot.slot, layer - slot.slot + slot.of - 1
        raise ValueError(
            f"Layer {layer} of {self.arch.architecture} is position {slot.slot} of {slot.of} inside "
            f"decoder block {slot.block}, and {name!r} is the block's own {side}. The residual between "
            "two sublayer pairs is formed inside a single forward, so no module boundary carries it. "
            f"Use {name!r} at layer {first if side == 'input' else last} for this block's boundary, or "
            "the sublayer points ('attn_out', 'mlp_out'), which do exist at every position."
        )

    def _require_whole_feed_forward(self, layer: int) -> None:
        """Refuse ``mlp_out`` where ``layer.mlp`` is one branch of a two-branch feed-forward.

        Gemma-4's sparse layers keep the dense MLP and hang the router and experts *beside* it, then
        sum ``post_ffn_norm_1(mlp(x)) + post_ffn_norm_2(experts(x))`` inside the block's own forward.
        So ``layer.mlp`` is a complete module whose output is half of what this point names, at the
        right width and the right token positions, with nothing about it to notice -- which is the
        one failure mode this engine refuses on principle rather than serving.

        Refused rather than served from the sum, because the sum has no module boundary: it is a
        local of the block's forward, reachable only the way the kernel-local points are, and there
        is already a point that means the tensor a caller of this one wants. ``mlp_out_post`` is the
        ``post_feedforward_layernorm``'s output -- downstream of the sum, so it includes both
        branches -- and it is what keeps ``resid_post == resid_mid + mlp_out_post`` true here, so
        every residual decomposition is unaffected.

        Note what is NOT refused. ``mlp_act`` and the rest of the neuron basis are the dense
        branch's own internals and mean exactly what they mean elsewhere. ``mlp_in`` is the dense
        branch's input and is served: the block normalizes the same residual twice, once per branch,
        so there is no single tensor "the feed-forward reads" to prefer over it -- ``resid_mid`` is
        the quantity both branches are functions of.
        """
        if not self.arch.mlp_is_half_the_feed_forward(layer):
            return
        raise ValueError(
            f"Layer {layer} of {self.arch.architecture} runs its routed experts BESIDE the dense MLP "
            "rather than instead of it, and sums the two branches inside the block's forward. So "
            "'mlp_out' -- the output of `layer.mlp` -- is the dense branch alone: a correctly shaped "
            "d_model tensor that is half this layer's feed-forward, which is why it is refused rather "
            "than returned. Capture 'mlp_out_post' instead: it is the post-feedforward norm's output, "
            "downstream of the sum, so it carries both branches and is the layer's actual residual "
            "contribution (resid_post == resid_mid + mlp_out_post holds). The dense branch's own "
            "internals are unaffected -- 'mlp_in', 'mlp_pre', 'mlp_pre_linear' and 'mlp_act' all "
            "resolve here -- and the routed branch is described by the routing points."
        )

    # --- canonical hook-point resolution ------------------------------------
    def points(self) -> tuple[PointSpec, ...]:
        """Every point addressable on *this* model: the global table plus what its trunk adds.

        The accessor a caller enumerating points should use, rather than importing ``POINTS``
        directly -- that one cannot know how many residual streams it is looking at, and so cannot
        mention the seven hyper-connection rows a multi-stream trunk has.
        """
        return points_for(self.residual_basis.n_streams, looped=self.arch.loop is not None)

    def _resolve_loop_point(self, name: str, layer: int) -> tuple[nn.Module, str]:
        """The rows only a looped trunk carries: its split attention inputs and its loop messages.

        Read off named arguments (``hooks.input_argument_names``): the attention takes its query, key and
        value inputs as ``hidden_states``/``key_hidden_states``/``value_hidden_states`` (a single-input
        layer passes only the first, which is then all three), and each message gate takes the message
        as ``message``. Which call of the module a visit reads is the capture's business, as for every
        other point on a looped trunk.
        """
        loop = self.arch.loop
        if loop is None:
            raise ValueError(
                f"{name!r} exists only on a looped trunk (Inkling 2), and {self.arch.architecture} has no loop."
            )
        block = self.arch.block(layer)
        if name in LOOP_MESSAGE_POINTS:
            slot = self.arch.slot_for(layer)
            gate = getattr(block, f"{name.removesuffix('_message')}_message_gate", None)
            if not loop.in_core(slot.block) or slot.occurrence == 0 or gate is None:
                raise ValueError(
                    f"no {name} at {loop.describe(layer)}: a loop message exists only on loop passes after the "
                    "first, where the previous pass sends one."
                )
            return gate, "input:message"
        attn = getattr(block, "self_attn", None)
        if attn is None:
            raise ValueError(f"{name!r} at layer {layer}: this block has no self_attn to read the input of.")
        role = {"q_in": "hidden_states", "k_in": "key_hidden_states|hidden_states"}
        return attn, "input:" + role.get(name, "value_hidden_states|hidden_states")

    def _resolve_hyper_connection(self, name: str, layer: int) -> tuple[nn.Module, str]:
        """The mHC points, off the hyper-connection modules a block carries two of.

        Where each quantity sits is :data:`facts.HYPER_CONNECTION_LAYOUTS`, because the two families
        that ship this trunk do not agree: both return their coefficients from the mHC module, in
        different orders, and only DeepSeek-V4 also returns the collapsed ``d_model`` vector, which
        on Motif 3 is instead the input its pre-sublayer norm is called on.

        Everything reachable here is read as module I/O rather than recomputed, and that is not a
        close call: the mix is a softmax followed by a Sinkhorn projection whose iteration count is a
        config field, and reproducing it slightly wrong would yield a doubly-stochastic-looking
        matrix that is not the model's.
        """
        site, _, quantity = name.partition("_stream_")
        found = self.arch.hyper_connection_boundary(layer, site, quantity)
        if found is None:
            raise ValueError(
                f"{name!r} is a hyper-connection point, and {self.arch.architecture} has no "
                f"{'attention' if site == 'attn' else 'MLP'} hyper-connection module on layer "
                f"{layer}. Only a trunk carrying several residual streams has these."
            )
        return found

    def resolve_point(self, name: str, layer: int | None = None, *, stream: int | None = None) -> tuple[nn.Module, str]:
        """Map a canonical hook name (+ optional coordinates) to ``(module, "input"|"output")``.

        The set of names is open: unknown names fall through to a direct module-path lookup
        so new consumers can tap points the core doesn't enumerate. ``interp_engine.points``
        declares what each *canonical* name means; this decides where it lives, including the
        refusals that have to explain themselves.

        ``stream`` is keyword-only and appended rather than inserted, so the ~90 positional
        ``(name, layer)`` call sites are unaffected.
        """
        self._require_stream_coordinate(name, stream)
        module, side = self._resolve_point(name, layer)
        _require_hookable(module, name, layer, self.arch.architecture)
        return module, side

    def derived_routing(self, name: str, layer: int | None) -> str | None:
        """The convention ``capture`` can rebuild ``name`` with, or None if it must be read.

        Not None only where all three hold: the point is one of the two halves of the top-k, this
        layer's block routes *inline* so no module boundary carries them, and this family's convention
        has been verified against its own router (:data:`facts.ROUTING_CONVENTIONS`). Where the router
        runs, this returns None and the point is read as always -- a recompute never displaces a read.

        A predicate rather than part of :meth:`resolve_point` because there is no address to return:
        the tensor is built after the pass from one that was captured, which is the capture path's job.
        """
        if name not in moe_routing.DERIVED_POINTS or layer is None:
            return None
        if self.arch.inline_routing_logits(layer) is None:
            return None
        return facts.routing_convention(self.arch.architecture)

    def refuses(self, point: Address | str | Point, layer: int | None = None) -> str | None:
        """Why this checkpoint cannot produce ``point``, or None when it can. See the protocol.

        This backend holds the module tree, so a refusal here is almost always about the
        *architecture* rather than about eager: a dense model has no router, an ungated MLP has no
        gate branch, QK-norm exists on Qwen3 and not on llama. The two exceptions are the attention
        pair, which needs the model to have been loaded with eager attention, and a stream
        coordinate on a trunk that has no streams.

        Answered by dry-running :meth:`resolve_point`, which is what a capture calls, so the two
        cannot drift. The derived MoE halves are checked first: their whole nature is that no module
        carries them, so resolving them would refuse a point ``capture`` serves.
        """
        address = to_address(point if layer is None else (point, layer))  # pyright: ignore[reportArgumentType]
        if bad_layer := layer_out_of_range(address, self.n_layers):
            return bad_layer
        if address.name in ("attn_probs", "attn_scores"):
            if self.eager_attention:
                return None
            return (
                f"the attention pair is rebuilt from the real softmax, so it needs "
                f"attn_implementation='eager'; this model was loaded with {self.attn_implementation!r}"
            )
        if self.derived_routing(address.name, address.layer) is not None:
            return None
        if address.name in ("expert_act", "expert_gate", "expert_up") and address.layer is not None:
            from interp_engine.expert_neurons import eager_expert_act_refusal

            return eager_expert_act_refusal(self, address.layer)
        try:
            self.resolve_point(address.name, address.layer, stream=address.stream)
        except REFUSAL_ERRORS as exc:
            return str(exc)
        return None

    def serves(self, point: Address | str | Point, layer: int | None = None) -> bool:
        """Whether this checkpoint can produce ``point``. See :meth:`refuses` for why not."""
        return self.refuses(point, layer) is None

    def describe(self) -> EngineDescription:
        """What this model can serve, in one record. See :mod:`interp_engine.describe`."""
        return describe_model(self, "eager")

    def _resolve_point(self, name: str, layer: int | None = None) -> tuple[nn.Module, str]:
        """The resolution itself. Wrapped by :meth:`resolve_point`, which validates the result."""
        if name == "embeddings":
            return self.arch.embed, "output"
        if name == "final_norm":
            return self.arch.final_norm, "output"
        if name == "lm_head":
            return self.arch.lm_head, "output"

        if layer is None:
            spec = point_spec(name, self.residual_basis.n_streams, looped=self.arch.loop is not None)
            if spec is not None and spec.scope is Scope.LAYER:
                raise ValueError(
                    f"Canonical point {name!r} is per-layer, so it needs a layer index. Without one "
                    "this would be read as a dotted module path and fail to find a module by that name."
                )
            # ad-hoc dotted module path, e.g. "model.layers.5.mlp.down_proj"
            return self.get_submodule(name), "output"

        if name == "resid_streams":
            # The same module and side as `resid_post`, deliberately: this is the whole
            # `(batch, seq, streams, d_model)` stack rather than one stream of it. Its own name
            # rather than "`resid_post` with no coordinate", because that is the request the basis
            # verdict refuses -- the refusal is what stops a d_model consumer meeting a stack, and
            # a caller that genuinely wants the stack should have to say so.
            if self.residual_basis.n_streams == 1:
                raise ValueError(
                    f"{self.arch.architecture} carries a single residual stream, so there is no "
                    f"stack for {name!r} to name. Use 'resid_post', which is that one stream."
                )
            self._require_block_boundary(name, layer, "output")
            return self.arch.block(layer), "output"
        if name == "resid_post":
            self._require_block_boundary(name, layer, "output")
            return self.arch.block(layer), "output"
        if name == "resid_pre":
            # The residual entering decoder layer `layer` (its forward input). For layer 0
            # this correctly includes positional embeddings / embed scaling that the bare
            # token-embedding output would miss.
            self._require_block_boundary(name, layer, "input")
            return self.arch.block(layer), "input"
        if name == "mlp_in":
            # Via `mlp_boundary`, not the MLP module directly: a block that inlines its projections
            # (OPT's `fc1`/`fc2`) has these two tensors but no module whose input/output they are.
            return self.arch.mlp_boundary(layer, "in")
        if name == "mlp_out":
            self._require_whole_feed_forward(layer)
            return self.arch.mlp_boundary(layer, "out")
        if name == "attn_in":
            # Symmetric with `mlp_in`: what the attention block reads, i.e. the normed residual.
            # On a `parallel_attn_mlp` architecture this is the same tensor as `mlp_in`.
            return self.arch.attn_boundary(layer, "in")
        if name == "attn_out":
            return self.arch.attn_boundary(layer, "out")
        if name == "resid_mid":
            # The residual *between* the two sublayers (TransformerLens `hook_resid_mid`):
            # `resid_pre + attn_out_post`. Taken at the input to the pre-MLP norm, so it is the
            # tensor the model actually formed rather than a sum we reconstructed -- and so it is
            # right on the families where those differ (a post-norm block's attention contribution
            # is normed, and `resid_mid` is downstream of that norm).
            #
            # With no pre-MLP norm (OLMo-2/3) the MLP reads the residual itself, so this aliases
            # `mlp_in` and the caller does not branch. On a parallel block nothing sequences the
            # sublayers, so the quantity does not exist -- refuse rather than return `resid_pre`,
            # which is what the pre-MLP norm's input *is* there and is wrong by a whole sublayer.
            self.residual_basis.require_sequential(name)
            if self.arch.loop is not None:
                # A looped trunk (Inkling 2) keeps a block attention residual: the MLP reads a learned
                # mix of earlier block states and the running partial, not `resid_pre + attn_out`, so
                # the pre-MLP norm's input is that mix and no single residual sits between the two
                # sublayers. Refused to match the vLLM backends, which carry no such tensor either.
                raise ValueError(
                    f"{self.arch.architecture} mixes earlier block states into what its MLP reads, so "
                    "there is no single residual between its attention and MLP. resid_pre, resid_post "
                    "and the sublayer points are served."
                )
            if not self.arch.has_position_mixer(layer):
                # A block with one sublayer has no residual *between* two. Nemotron-H is built this way
                # -- each layer is an attention, or an MLP, or a Mamba2 mixer -- and there the pre-MLP
                # norm is called `norm`, which reads the block's input: returning its input would be
                # `resid_pre` under another name, and returning the MLP's would be the normed value.
                #
                # The test is whether anything mixes positions, not whether attention does: an LFM2
                # `conv` layer runs a short convolution where attention would go and is otherwise a
                # plain sequential block, so `resid_mid` is its `ffn_norm`'s input like anywhere else.
                raise ValueError(
                    f"Layer {layer} of {self.arch.architecture} is a feed-forward block with no "
                    "position-mixing sublayer, so there is no residual between two sublayers on it: "
                    "'resid_mid' is undefined here. Use 'resid_pre' (what this block reads) or "
                    "'resid_post' (after its contribution is added)."
                )
            norm = self.arch.pre_mlp_norm(layer)
            if norm is not None:
                return norm, "input"
            # No pre-MLP norm *found*, which has two causes and only one of them permits the alias to
            # `mlp_in`: the block genuinely has none (OLMo-2/3, which post-norm instead), or it has one
            # under a spelling `PRE_MLP_NORM_ATTRS` does not carry. Aliasing in the second case returns
            # the *normed* tensor under the residual's name, and nothing about the result looks wrong.
            # So require positive evidence -- a post-MLP norm, which is what leaves the MLP's input
            # unnormalized in the first place. (This call also raises the better message on a block with
            # no feed-forward sublayer at all, where the question does not arise.)
            boundary = self.arch.mlp_boundary(layer, "in")
            if self.arch.post_mlp_norm(layer) is not None:
                return boundary
            if not self.arch.has_mlp_module(layer):
                # Inlined projections (OPT, XGLM), which needs its own answer rather than the generic
                # "add the spelling" below: OPT's pre-MLP norm is `final_layer_norm`, which is also what
                # its *trunk* calls the model's final norm, and `do_layer_norm_before` decides whether it
                # runs before the MLP or after. So the name cannot go in a vocabulary -- it would bind
                # the wrong module on one of the two shapes.
                raise ValueError(
                    f"{self.arch.architecture} inlines its MLP projections on the decoder layer, so no "
                    "module's input is the residual between the sublayers, and this block's pre-MLP norm "
                    "is not identifiable by name: it is called 'final_layer_norm', as the trunk calls the "
                    "model's final norm, and `config.do_layer_norm_before` decides whether it runs before "
                    "the MLP or after it. Capture 'resid_pre'/'resid_post', or that norm by module path."
                )
            raise ValueError(
                f"Layer {layer} of {self.arch.architecture} has neither a pre-MLP norm this engine can "
                "name nor a post-MLP norm, so the residual between the sublayers cannot be identified: "
                f"the block's norms are {self.arch.block_norm_attrs(layer) or 'none'}. If one of those "
                "takes the residual and feeds the MLP, add its spelling to `facts.PRE_MLP_NORM_ATTRS`; "
                "if the block normalizes its MLP output, add that one to `facts.POST_MLP_NORM_ATTRS`. "
                "Meanwhile 'resid_pre' and 'resid_post' are unaffected, and that norm is capturable by "
                "module path."
            )
        if name in ("q_norm_in", "q_norm_out", "k_norm_in", "k_norm_out"):
            # QK-norm, inside the attention module and before RoPE. `*_in` is the raw projection
            # reshaped as the norm receives it; `*_out` is the normalized value RoPE then reads,
            # weight multiply included -- which is NOT TransformerLens' `hook_normalized` (that
            # fires before the weight). The norm's *scale* is an intermediate rather than a
            # boundary, so no hook can return it; recompute it from `*_in` with
            # `facts.rms_norm_eps` (see docs/ENGINE_HOOK_MAPPINGS.md).
            #
            # Shape is family-dependent -- per-head on Qwen3-style, flat on OLMo-2-style -- and
            # `arch.quirks.qk_norm` says which, because the conventions differ by a reshape.
            which, side = name.split("_norm_")
            return self.arch.qk_norm_module(layer, which), ("input" if side == "in" else "output")
        if name in ("mlp_act", "mlp_pre", "mlp_pre_linear"):
            # Inside the MLP, in the neuron basis (`d_mlp` wide, not `d_model`).
            #
            # `mlp_act` is the post-activation neuron vector -- TransformerLens' `mlp.hook_post`, the
            # basis MLP transcoders and neuron dashboards index. It is the down projection's INPUT
            # because no module output holds it: the activation function is applied inline, not by a
            # submodule, so `act_fn(gate) * up` is formed and consumed inside one forward.
            #
            # `mlp_pre` is what goes *into* the activation function and `mlp_pre_linear` the branch
            # that is multiplied by it instead of activated. Which projection each names depends on
            # gating (see `facts.is_gated_mlp`): on a gated MLP `gate_proj` and `up_proj`, on a plain
            # one the single `c_fc`-style projection and nothing.
            if name == "mlp_act":
                return self.arch.mlp_projection(layer, "down"), "input"
            # A dense MLP that keeps the two branches in one projection has no module output per
            # branch, so the address is the fused projection and `capture()` takes the
            # half this point names -- the same shape as `value` off a fused QKV, and for the same
            # reason: the tensor is read, and the split is the one the block's own forward does.
            if (fused := self.arch.fused_gate_up(layer)) is not None:
                return fused[0], "output"
            which = "pre_act" if name == "mlp_pre" else "pre_linear"
            return self.arch.mlp_projection(layer, which), "output"
        if name in ("router_logits", "expert_weights", "expert_indices"):
            # The MoE routing decision, all three from the router's own output tuple -- usually
            # `(logits, weights, indices)`, in whatever order this family returns them
            # (`facts.ROUTER_OUTPUTS`). Read rather than recomputed from the logits: every
            # family's convention differs (softmax before or after the top-k, renormalized or not,
            # sigmoid scoring, expert-group masking) and they all yield k weights summing to 1, so a
            # recomputation that assumed the wrong one would be plausible and silently different.
            #
            # `expert_indices` is integer-valued, so it is the one point whose tensor is not a
            # differentiable activation -- the top-k is where the model stops being continuous.
            #
            # A block whose forward routes inline never calls its router, but the recognized
            # replacements return the logits themselves, so those are read off the block instead of
            # being lost with the other two. Which is not the same as recomputing them: the tensor is
            # the one the kernel routed on, bit-identical to the router's own linear on gpt-oss's MXFP4
            # path. Only `router_logits` -- see `Arch.inline_routing_logits`. The other two are rebuilt
            # from it by `capture` where this family's convention is a verified one
            # (`derived_routing` below), which is a capture-path concern and has no address to return.
            if name == "router_logits" and (inline := self.arch.inline_routing_logits(layer)) is not None:
                return inline
            router = self.arch.moe_router(layer)
            # A family whose router returns *probabilities* where the tuple's logits slot is has its
            # logits one module deeper, and that projection's output is what its own softmax consumed
            # -- read, not recomputed. Gemma-4 only; see `facts.ROUTER_LOGITS_SUBMODULE`. Asked before
            # the tuple index so the slot that does not hold logits is never indexed for them.
            if name == "router_logits" and (attr := facts.router_logits_submodule(self.arch.architecture)):
                return getattr(router, attr), "output"
            element = facts.router_output_index(self.arch.architecture, name)
            return router, f"output:{element}"
        if name == "mlp_out_post":
            # The MLP's *residual contribution*: `resid_post = resid_mid + mlp_out_post` holds for
            # this and fails for raw `mlp_out` on any post-norm architecture. On a model with no
            # post-sublayer norm the two are the same tensor, so this aliases the raw point and
            # callers never have to branch on architecture.
            post = self.arch.post_mlp_norm(layer)
            return (post, "output") if post is not None else self.arch.mlp_boundary(layer, "out")
        if name == "attn_out_post":
            post = self.arch.post_attn_norm(layer)
            return (post, "output") if post is not None else self.arch.attn_boundary(layer, "out")
        if name == "z":
            # Per-head attention output pre-W_O (TransformerLens `hook_z`), i.e. the INPUT to the
            # attention output projection: [batch, pos, n_heads*head_dim]. This is what
            # attention-output SAEs are trained on. Symmetric with `value` (v_proj output).
            return self.arch.attn_out_proj(layer), "input"
        if name == "attn_gate":
            # Two shapes of gate. Where the family keeps a separate projection for it (Afmoe, Laguna)
            # its output *is* the point. Where the gate is packed into a double-width `q_proj`
            # (Qwen3-Next, Qwen3.5) this is that raw output, whose second per-head half is the gate;
            # post-process with `capture.attn_out_gate`, which owns the interleaved split.
            if not self.arch.quirks.gated_attn_out:
                raise ValueError(
                    f"{self.arch.architecture} does not gate its attention output, so there is no "
                    "'attn_gate' to capture."
                )
            standalone = self.arch.attn_out_gate_proj(layer)
            return (standalone or self.arch.q_proj(layer)), "output"
        if name == "value":
            # A norm between the projection and attention wins over the projection, because this point
            # means the tensor the attention pattern is applied to and the norm is the last thing that
            # touches it. Gemma-4 only, so far -- and there it is also the *whole* answer on a
            # `attention_k_eq_v` layer, which has no value projection to prefer it over: the value is
            # the key projection's output, read before k_norm and before RoPE, so nothing but this
            # norm's output distinguishes it from the key. See `ArchSpec.value_module`.
            if (normed := self.arch.value_module(layer)) is not None:
                return normed, "output"
            v = self.arch.v_proj(layer)
            if v is not None:
                return v, "output"
            fused = self.arch.fused_qkv_module(layer)
            if fused is not None:
                return fused, "output"
            # Multi-head *latent* attention is the usual reason, and where the factored pair is
            # actually found the refusal can name the latent's own module rather than describing the
            # pattern and leaving the caller to go looking for it.
            latent = factored_projection(self.arch.attn_module(layer), "kv")
            where = (
                f"Capture the latent, which on this model is {latent.latent_attr!r} on the attention module"
                if latent is not None
                else "Capture that latent by module path"
            )
            raise ValueError(
                f"No value projection to hook on layer {layer} of {self.arch.architecture}: neither a "
                "standalone v_proj nor a fused qkv. Multi-head *latent* attention is the usual reason "
                "(DeepSeek-V2/V3/V4, MiniCPM3, GLM-MoE): it carries a compressed kv latent and expands "
                f"it inside the forward, so no module's output is the value. {where}, or use 'z' -- "
                "the per-head attention output, which exists either way."
            )
        if name in _STREAM_POINTS:
            return self._resolve_hyper_connection(name, layer)
        if name in loop_names():
            return self._resolve_loop_point(name, layer)

        spec = point_spec(name, self.residual_basis.n_streams, looped=self.arch.loop is not None)
        if spec is not None and not spec.module_resolved:
            # Declared, but no module boundary carries it -- the capture path special-cases these.
            raise ValueError(
                f"Canonical point {name!r} is not resolvable to a module: {spec.note or 'no module holds it'}. "
                "Request it through capture(), which owns that path."
            )
        close = sorted(n for n in known_names() if n.startswith(name[:4]) or name.startswith(n[:4]))
        raise ValueError(
            f"Unknown canonical hook name {name!r}"
            + (f"; did you mean one of {close}?" if close else f" (known: {sorted(known_names())})")
        )

    def get_submodule(self, dotted_path: str) -> nn.Module:
        return self.hf_model.get_submodule(dotted_path)

    # --- InterpModel protocol ------------------------------------------------
    # Async wrappers over the sync free functions, so that code holding either backend
    # can call the same methods (see interp_engine.protocol). They return CPU tensors
    # WITHOUT a batch dimension, matching VLLMModel; the free functions stay batched and
    # on-device and remain the better entry point when you already know it's eager.
    #
    # The imports are function-local because capture/steer/lens all import this module,
    # so importing them at module scope would be circular.

    async def warmup(self) -> None:
        """No-op: ``__init__`` already loaded the weights. Present for protocol parity
        with vLLM, whose engine build is deferred to the first async call."""

    async def shutdown(self) -> None:
        """Move the weights off the accelerator so the next model can have its memory.

        Dropping the last Python reference is otherwise enough on this backend (unlike
        vLLM), but a caller holding the model in a local would keep the device allocation
        alive until the frame exits.
        """
        if self.device.type != "cpu":
            self.hf_model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _maybe_steer(self, steering_spec: Any, prompt_token_ids: torch.Tensor) -> AbstractContextManager[Any]:
        """Steering context for ``steering_spec``, or a no-op when there is nothing to steer."""
        from interp_engine.steer import steer, steering_spec_to_eager_specs

        specs = steering_spec_to_eager_specs(steering_spec) if steering_spec is not None else []
        if not specs:
            return nullcontext()
        return steer(self, specs, prompt_token_ids=prompt_token_ids)

    async def capture(
        self,
        prompt_token_ids: Any,
        points: Any,
        *,
        steering_spec: Any = None,
        detach: bool = True,
        rows: Any = None,
    ) -> dict[Address, torch.Tensor]:
        """Capture ``points`` over one prompt. See :meth:`interp_engine.protocol.InterpModel.capture`.

        ``detach=False`` keeps the autograd graph, and requires the model to have been built
        with ``requires_grad=True`` -- see :attr:`grad_support`. Results stay on the model's
        device in that case, since moving them to CPU is a graph node nobody asked for.
        """
        from interp_engine.capture import capture
        from interp_engine.steer import forward_from

        if not detach:
            self.grad_support.require_through_forward()
        addresses = [to_address(p) for p in points]
        ids = [int(t) for t in prompt_token_ids]
        picked = checked_rows(rows, len(ids))
        input_ids = torch.tensor([ids], device=self.device)
        # One forward over the whole prompt: its first row is position 0, whatever a `steer()`
        # block's hooks counted before this call.
        with self._maybe_steer(steering_spec, input_ids), forward_from(0):
            cache = capture(self, input_ids, addresses, detach=detach)
        out = {a: cache[a][0] if picked is None else cache[a][0][picked] for a in addresses}
        if not detach:
            return out
        return {a: t.cpu() for a, t in out.items()}

    async def project(
        self,
        prompt_token_ids: Sequence[int],
        directions: Sequence[DirectionSet],
        *,
        steering_spec: Any = None,
    ) -> list[torch.Tensor]:
        """Per set, ``[n_prompt, k]`` float32: one capture of every set's point, then the projection."""
        return await project_by_capture(self, prompt_token_ids, directions, steering_spec)

    async def project_top(
        self,
        prompt_token_ids: Sequence[int],
        directions: Sequence[DirectionSet],
        *,
        top_n: int = 32,
        steering_spec: Any = None,
    ) -> list[TopProjection]:
        """:meth:`project`, keeping each row's ``top_n`` largest values and their ids."""
        return await project_top_by_capture(self, prompt_token_ids, directions, top_n, steering_spec)

    async def capture_generation(
        self,
        prompt_token_ids: Any,
        points: Any,
        *,
        max_tokens: int = 8,
        temperature: float = 0.0,
        seed: int | None = None,
        steering_spec: Any = None,
    ) -> tuple[Any, dict[Address, torch.Tensor]]:
        """Generate, capturing at prompt AND generated positions.

        See :meth:`interp_engine.protocol.InterpModel.capture_generation`. Implemented as
        generate-then-capture: one forward over ``prompt + generated[:-1]`` sees exactly the
        positions the generation loop processed, and a causal model's activation at each
        position does not depend on later tokens, so this equals capturing during the loop
        while costing one extra prefill instead of per-step bookkeeping. It is also the
        reference the vLLM decode-time capture is validated against
        (``scripts/vllm_capture_generation_check.py``).

        The recapture runs inside the same steering context as the generation, over the prompt
        the context was opened with, so an open ``steer()`` block's position mask or
        ``generated=False`` lands on the same rows in both forwards.
        """
        prompt_ids = [int(t) for t in prompt_token_ids]
        with self._maybe_steer(steering_spec, torch.tensor([prompt_ids])):
            completion = self._generate_completion(prompt_ids, max_tokens, temperature, seed)
            # The last sampled token is never fed back through the model, so it has no
            # activations; dropping it here is what makes the captured length match vLLM's.
            gen_ids = list(completion.token_ids)
            processed = prompt_ids + gen_ids[: max(len(gen_ids) - 1, 0)]
            caps = await self.capture(processed, points)
        return completion, caps

    async def capture_generation_stream(
        self,
        prompt_token_ids: Any,
        points: Any,
        *,
        max_tokens: int = 8,
        temperature: float = 0.0,
        seed: int | None = None,
        steering_spec: Any = None,
    ):
        """One yield with everything. See :meth:`interp_engine.protocol.InterpModel.capture_generation_stream`.

        The capture here is a recapture after the loop (see :meth:`capture_generation`), so there
        is nothing to hand over before the generation ends.
        """
        completion, caps = await self.capture_generation(
            prompt_token_ids,
            points,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            steering_spec=steering_spec,
        )
        yield caps, [int(t) for t in completion.token_ids]

    async def project_generation(
        self,
        prompt_token_ids: Sequence[int],
        directions: Sequence[DirectionSet],
        *,
        max_tokens: int = 8,
        temperature: float = 0.0,
        seed: int | None = None,
        steering_spec: Any = None,
    ) -> ProjectedGeneration:
        """:meth:`capture_generation` of every set's point, then the projection."""
        return await project_generation_by_capture(
            self,
            prompt_token_ids,
            directions,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            steering_spec=steering_spec,
        )

    async def project_generation_stream(
        self,
        prompt_token_ids: Sequence[int],
        directions: Sequence[DirectionSet],
        *,
        max_tokens: int = 8,
        temperature: float = 0.0,
        seed: int | None = None,
        steering_spec: Any = None,
    ) -> AsyncIterator[ProjectionStep]:
        """One step per position as the generation runs, projected inside the cached decode loop.

        Each forward of the loop reads every set's point for its new rows (the whole prompt on the
        prefill, one row after), projects them on the model's device and pairs them with the ids. So
        the full activations are never held, and position ``p`` goes out as soon as token ``p + 1``
        is sampled. It reads what :meth:`project_generation` reads after the loop: the same sampling
        and the same steering context, and a causal model's row does not depend on later tokens.
        """
        from dataclasses import replace

        from interp_engine.capture import _capture_eager
        from interp_engine.steer import eager_steps

        addresses = check_directions(directions)
        points = list(dict.fromkeys(addresses))
        prompt_ids = [int(t) for t in prompt_token_ids]
        # On the device once, rather than every step: an SAE encoder is tens of MB.
        on_device = [
            replace(
                s,
                vectors=s.vectors.to(self.device),
                bias=None if s.bias is None else s.bias.to(self.device),
                threshold=None if s.threshold is None else s.threshold.to(self.device),
            )
            for s in directions
        ]
        rows: dict[Address, torch.Tensor] = {}

        def forward(cur: dict[str, torch.Tensor], past: Any) -> Any:
            cache = _capture_eager(self, cur["input_ids"], points, use_cache=True, past_key_values=past)
            rows.clear()
            rows.update({a: cache.tensors[a][0] for a in points})
            return cache.output

        pairer = StepPairer(prompt_ids, len(directions))
        generated: list[int] = []
        settings = self.sampling_settings(temperature=temperature)
        with self._maybe_steer(steering_spec, torch.tensor([prompt_ids])):
            for step in eager_steps(
                self,
                {"input_ids": torch.tensor([prompt_ids], device=self.device)},
                max_tokens=max_tokens,
                sampling=settings,
                stop_at_eos=True,
                n_logprobs=0,
                seed=seed,
                forward=forward,
            ):
                generated.append(step.token_id)
                pairs = zip(addresses, on_device, strict=True)
                values = {i: apply_set(rows[a], s).cpu() for i, (a, s) in enumerate(pairs)}
                for out in pairer.add(values, generated):
                    yield out
        pairer.check_complete()

    async def capture_attention(self, prompt_token_ids: Any, layers: Any) -> dict[int, dict[str, torch.Tensor]]:
        """Attention scores, probs and per-head values. See
        :meth:`interp_engine.protocol.InterpModel.capture_attention`.

        Requires the model to have been loaded with eager attention, since the probabilities come
        from ``output_attentions=True`` -- the refusal that says so is raised by the capture.
        """
        from interp_engine.capture import capture_attention_eager

        return capture_attention_eager(self, [int(t) for t in prompt_token_ids], layers)

    def _generate_completion(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float | None,
        seed: int | None,
        *,
        top_k: int | None = None,
        top_p: float | None = None,
        presence_penalty: float | None = None,
    ) -> Completion:
        from interp_engine.steer import generate_stream

        steps = list(
            generate_stream(
                self,
                torch.tensor([prompt_ids], device=self.device),
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                presence_penalty=presence_penalty,
                seed=seed,
            )
        )
        return Completion(
            text="".join(s.token_str for s in steps),
            token_ids=[s.token_id for s in steps],
        )

    async def generate_text(
        self,
        prompt_token_ids: Any,
        *,
        max_tokens: int = 200,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        presence_penalty: float | None = None,
        seed: int | None = None,
    ) -> str:
        """Generate and return the completion text. See the protocol."""
        return self._generate_completion(
            [int(t) for t in prompt_token_ids],
            max_tokens,
            temperature,
            seed,
            top_k=top_k,
            top_p=top_p,
            presence_penalty=presence_penalty,
        ).text

    async def generate_stream(
        self,
        prompt_token_ids: Any,
        *,
        max_tokens: int = 200,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        presence_penalty: float | None = None,
        seed: int | None = None,
    ) -> AsyncIterator[str]:
        """Yield decoded text deltas, one per token. See the protocol.

        Shadows the module-level ``interp_engine.generate_stream`` free function by design:
        that one yields rich ``GenStep``s (logits, logprobs) and is what you want on eager
        specifically, while this yields the plain text deltas both backends agree on.
        """
        from interp_engine.steer import generate_stream

        for step in generate_stream(
            self,
            torch.tensor([[int(t) for t in prompt_token_ids]], device=self.device),
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            presence_penalty=presence_penalty,
            seed=seed,
        ):
            yield step.token_str

    async def generate_steps(
        self,
        prompt_token_ids: Any,
        *,
        max_tokens: int = 64,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        presence_penalty: float | None = None,
        stop_at_eos: bool = True,
        n_logprobs: int = 0,
        seed: int | None = None,
        steering_spec: Any = None,
        position_mask: Any = None,
    ) -> AsyncIterator[GenStep]:
        """One ``GenStep`` per token, with the full logits. See the protocol.

        The in-process loop the free ``interp_engine.generate_stream`` runs; an open ``steer()``
        block's hooks are already on the modules, so nothing is read from it here. ``steering_spec``
        and ``position_mask`` are for a caller crossing a thread, where the block is not visible.
        """
        from interp_engine.steer import generate_stream, steer

        ids = torch.tensor([[int(t) for t in prompt_token_ids]], device=self.device)
        ctx = (
            steer(self, steering_spec, prompt_token_ids=ids, position_mask=position_mask)
            if steering_spec
            else nullcontext()
        )
        with ctx:
            for step in generate_stream(
                self,
                ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                presence_penalty=presence_penalty,
                stop_at_eos=stop_at_eos,
                n_logprobs=n_logprobs,
                seed=seed,
            ):
                yield step

    async def generate_steps_from_embeds(
        self,
        prompt_embeds: torch.Tensor,
        *,
        max_tokens: int = 64,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        presence_penalty: float | None = None,
        stop_at_eos: bool = True,
        n_logprobs: int = 0,
        seed: int | None = None,
    ) -> AsyncIterator[GenStep]:
        """The same loop as :meth:`generate_steps`, entered through ``inputs_embeds``. See the protocol.

        HF's ``embed_tokens`` is skipped for the first forward and nothing else changes, so what
        the modules -- and an open ``steer()`` block's hooks on them -- see from the first block on
        is exactly what they would see for the ids these rows came from.
        """
        from interp_engine.steer import eager_steps

        embeds = checked_prompt_embeds(prompt_embeds, self.d_model).to(self.device, self.dtype)
        for step in eager_steps(
            self,
            {"inputs_embeds": embeds[None]},
            max_tokens=max_tokens,
            sampling=self.sampling_settings(
                temperature=temperature, top_k=top_k, top_p=top_p, presence_penalty=presence_penalty
            ),
            stop_at_eos=stop_at_eos,
            n_logprobs=n_logprobs,
            seed=seed,
        ):
            yield step

    async def set_lens_jacobians(self, jacobians: Mapping[int, torch.Tensor] | None, *, name: str = "default") -> int:
        """Hold ``J_bar`` per layer for :meth:`generate_with_lens`, where each tensor already is. See the protocol."""
        from interp_engine.lens_stream import install_jacobian_set

        return install_jacobian_set(self._lens_jacobians, jacobians, name)

    async def generate_with_lens(
        self,
        prompt_token_ids: Sequence[int],
        lenses: Sequence[LensSpec],
        *,
        point: str = "resid_post",
        top_n: int = 10,
        max_tokens: int = 0,
        temperature: float = 0.0,
        seed: int | None = None,
        word_mask: torch.Tensor | None = None,
        skip_before: int = 0,
        stream_reduce: str = "none",
        stream_index: int | None = None,
        final_stream_reduce: str | None = None,
        jacobians: Mapping[int, torch.Tensor] | None = None,
        softcap: float | None = None,
        steering_spec: Any = None,
    ) -> AsyncIterator[LensStep]:
        """The lens at every position, streamed token by token. See the protocol.

        A KV-cached loop in this process, since :meth:`capture_generation_stream` yields only once
        here. ``softcap`` is ignored: :meth:`decode_residuals` applies the model's own.
        """
        from interp_engine import lens_stream

        del softcap
        held = lens_stream.call_jacobian_sets(self._lens_jacobians, jacobians)
        layers = lens_stream.prepare(
            self,
            lenses,
            top_n=top_n,
            point=point,
            stream_reduce=stream_reduce,
            stream_index=stream_index,
            jacobian_sets=[name for name, js in held.items() if js],
            final_stream_reduce=final_stream_reduce,
        )
        head = None
        if "head" in (stream_reduce, final_stream_reduce):
            from interp_engine.stream_head import find_stream_head

            head = find_stream_head(self.hf_model)
        source = lens_stream.eager_rows(
            self,
            prompt_token_ids,
            layers,
            point=point,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            skip_before=min(max(int(skip_before), 0), len(prompt_token_ids)),
            stream_reduce=stream_reduce,
            stream_index=stream_index,
            steering_spec=steering_spec,
            final_stream_reduce=final_stream_reduce,
            head=head,
        )
        topk = lens_stream.decode_topk(self, top_n=top_n, word_mask=word_mask)
        async for step in lens_stream.read_out(
            source, lenses, prompt_len=len(prompt_token_ids), jacobians=held, topk=topk
        ):
            yield step

    async def unembed_rows(self, token_ids: Sequence[int]) -> torch.Tensor:
        """``W_U[token_ids]`` off the real ``lm_head`` weight, on the model's device. See the protocol."""
        weight: torch.Tensor = self.arch.lm_head.weight  # pyright: ignore[reportAssignmentType]
        ids = checked_vocab_ids(token_ids, int(weight.shape[0]))
        return weight[ids].detach()

    async def final_norm_fold(self) -> FinalNormFold:
        """The final norm's effective gain and whether it centers, off ``arch.final_norm``. See the protocol."""
        from interp_engine.folded_unembed import probe_norm_gain

        gain, centers = probe_norm_gain(self.arch.final_norm, int(self.d_model))
        return FinalNormFold(gain=gain, centers=centers)

    async def direction_logits(self, directions: torch.Tensor, *, center_vocab: bool = False) -> torch.Tensor:
        """Folded-unembed logit weights of ``[k, d_model]`` directions. See the protocol."""
        return self._direction_logits(directions, None, center_vocab)["logits"]

    async def direction_logits_topk(
        self, directions: torch.Tensor, top_n: int, *, center_vocab: bool = False
    ) -> DirectionLogitsTopK:
        """The ``top_n`` largest and smallest folded-unembed logit weights. See the protocol."""
        return DirectionLogitsTopK(**self._direction_logits(directions, int(top_n), center_vocab))

    def _direction_logits(
        self, directions: torch.Tensor, top_n: int | None, center_vocab: bool
    ) -> dict[str, torch.Tensor]:
        """The same arithmetic as the vLLM worker's, on the whole head as a single part."""
        from interp_engine import folded_unembed as fu

        weight: torch.Tensor = self.arch.lm_head.weight  # pyright: ignore[reportAssignmentType]
        d_model = int(weight.shape[-1])
        gain, centers = fu.probe_norm_gain(self.arch.final_norm, d_model)
        rows = fu.checked_directions(directions, d_model)
        if top_n is not None and top_n < 1:
            raise ValueError(f"top_n must be at least 1, got {top_n}")
        vocab = int(weight.shape[0])
        with torch.no_grad():
            part = fu.partial_logits(
                fu.fold_directions(rows.to(weight.device), gain, centers), weight, [(0, vocab, 0)], top_n
            )
        return fu.merge_partial_logits([part], vocab, top_n, center_vocab)

    async def decode_residuals(self, residuals: torch.Tensor, *, detach: bool = True) -> torch.Tensor:
        """Decode residuals to logits with this model's own post-unembed arithmetic. See the protocol.

        The free function ``interp_engine.decode_residuals`` returns RAW logits and takes ``softcap``
        and ``multiplier`` explicitly; this reads the model's own ``final_logit_softcapping`` and
        :attr:`logit_multiplier` so that it agrees with the vLLM backend, which applies both inside
        its unembed.
        """
        from interp_engine.lens import decode_residuals

        return decode_residuals(
            self,
            residuals,
            softcap=self.final_logit_softcapping,
            detach=detach,
            multiplier=self.logit_multiplier,
        )

    @property
    def final_logit_softcapping(self) -> float | None:
        """The model's configured logit softcap (Gemma-2), or None when it has none."""
        cfg: Any = self.config
        if hasattr(cfg, "get_text_config"):
            cfg = cfg.get_text_config()
        cap = getattr(cfg, "final_logit_softcapping", None)
        return float(cap) if cap is not None else None

    @property
    def logit_multiplier(self) -> float | None:
        """The scalar this family multiplies its logits by after ``lm_head``, or None for unity.

        Cohere's ``logit_scale``, Granite's ``logits_scaling``, Falcon-H1's ``lm_head_multiplier`` and
        LLaDA's ``scale_logits``, normalized to one multiply. Read from ``arch.quirks`` rather than the
        config, so a family simulated by replacing ``quirks`` (which is how a structure gets tested on
        an already-loaded model) is answered consistently with every other point resolution.
        """
        return self.arch.quirks.logit_multiplier
