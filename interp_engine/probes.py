"""Probes and SAE encoders as :class:`~interp_engine.api.DirectionSet` s, for ``project``.

A ``DirectionSet`` is ``nonlinearity(rows @ vectors.T + bias)`` at one point, so anything of that
shape can be read on either backend -- and on vLLM, projected on the worker so only ``[n, k]``
values cross the process boundary. This module builds sets from what probes and SAEs are usually
saved as, folding every affine step in front of the encoder into ``vectors`` and ``bias`` exactly,
so a set reads what the original does:

- :func:`linear_probe` -- a weight vector or matrix (a scikit-learn ``coef_`` / ``intercept_``
  pair, a torch ``nn.Linear``'s weight), with an optional input standardization folded in.
- :func:`sae_encoder` -- an SAE's ``W_enc`` / ``b_enc``, with ``b_dec`` subtracted from the input,
  and a ReLU, JumpReLU or TopK.
- :func:`load_sae` -- an SAE saved in SAELens's on-disk format (``cfg.json`` beside
  ``sae_weights.safetensors``), from a local directory or a Hugging Face repo, without SAELens.
- :func:`from_saelens` / :func:`load_saelens` -- an SAE SAELens has loaded, or one it can load by
  release and id. These need SAELens installed (``pip install sae-lens``); nothing else here does.

The engine reads at its own canonical points. An SAE names where it was trained by the hook name of
the framework it was trained with; :func:`interp_engine.mappers.sae_hook_to_point` is the one
place that translation happens, and the loaders here call it. Pass ``model`` so it can resolve the
names whose meaning depends on the architecture (sandwich norms), or ``point`` to say it yourself.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from interp_engine.address import Address, to_address
from interp_engine.api import DirectionSet

#: What the loaders read an SAE's encoder as, keyed by SAELens's architecture name.
SAE_ARCHITECTURES = {"standard": "relu", "jumprelu": "jumprelu", "topk": "topk"}

SAE_CFG_FILENAME = "cfg.json"
SAE_WEIGHTS_FILENAME = "sae_weights.safetensors"


def _tensor(x: Any, what: str) -> torch.Tensor:
    try:
        t = torch.as_tensor(x)
    except (TypeError, ValueError, RuntimeError) as e:
        raise TypeError(f"{what} must be a tensor or array, got {type(x).__name__}.") from e
    return t.detach().to("cpu", torch.float32)


def linear_probe(
    point: Address | str,
    weight: Any,
    bias: Any = None,
    *,
    mean: Any = None,
    scale: Any = None,
    nonlinearity: str = "none",
) -> DirectionSet:
    """A linear probe ``x @ weight.T + bias``, read at ``point``.

    ``weight`` is ``[width]`` (one direction) or ``[k, width]``; ``bias`` a scalar or ``[k]``.
    Arrays from numpy are fine, so scikit-learn's ``clf.coef_`` and ``clf.intercept_`` go straight
    in, and the values are its ``decision_function`` -- the logit, before any sigmoid.

    ``mean`` and ``scale`` (each ``[width]``) are a standardization the probe was trained behind,
    ``(x - mean) / scale`` as scikit-learn's ``StandardScaler`` applies it: they are folded into the
    vectors and the bias, so the set reads the raw rows and gives the same number.
    """
    w = _tensor(weight, "weight")
    if w.dim() == 1:
        w = w.unsqueeze(0)
    if w.dim() != 2:
        raise ValueError(f"weight must be [width] or [k, width], got {tuple(w.shape)}.")
    k, width = int(w.shape[0]), int(w.shape[1])
    b = torch.zeros(k) if bias is None else _tensor(bias, "bias").reshape(-1)
    if int(b.numel()) == 1 and k > 1:
        b = b.expand(k).clone()
    if tuple(b.shape) != (k,):
        raise ValueError(f"bias must be a scalar or [{k}], got {tuple(b.shape)}.")
    if scale is not None:
        s = _tensor(scale, "scale").reshape(-1)
        if tuple(s.shape) != (width,):
            raise ValueError(f"scale must be [{width}], got {tuple(s.shape)}.")
        if bool((s == 0).any()):
            raise ValueError("scale has a zero entry; a standardization cannot divide by it.")
        w = w / s
    if mean is not None:
        m = _tensor(mean, "mean").reshape(-1)
        if tuple(m.shape) != (width,):
            raise ValueError(f"mean must be [{width}], got {tuple(m.shape)}.")
        # (x - m) @ w.T + b == x @ w.T + (b - m @ w.T), with w already divided by the scale.
        b = b - m @ w.T
    return DirectionSet(point=to_address(point), vectors=w.contiguous(), bias=b, nonlinearity=nonlinearity)


def sae_encoder(
    point: Address | str,
    W_enc: Any,
    b_enc: Any,
    *,
    b_dec: Any = None,
    threshold: Any = None,
    k: int | None = None,
    input_scale: float | None = None,
    pre_scale: Any = None,
) -> DirectionSet:
    """An SAE's encoder, read at ``point``: ``act((input_scale * x - b_dec) @ W_enc + b_enc)``.

    ``W_enc`` is ``[width, d_sae]``, as SAELens, Gemma Scope and most trainers store it. ``b_dec``
    is subtracted from the input first when given (SAELens's ``apply_b_dec_to_input``) and folded
    into the bias as ``b_enc - b_dec @ W_enc``, so the vectors are ``W_enc.T`` and nothing else
    crosses to a worker. The activation follows from what is passed: ``threshold`` ``[d_sae]``
    gives JumpReLU, ``k`` gives TopK, neither gives ReLU.

    ``input_scale`` is a constant the input is multiplied by first (an ``expected_average_only_in``
    normalization's factor). ``pre_scale`` ``[d_sae]`` multiplies each pre-activation before the
    activation: the decoder norms, for a TopK SAE trained with ``rescale_acts_by_decoder_norm``.
    """
    if threshold is not None and k is not None:
        raise ValueError("pass threshold (JumpReLU) or k (TopK), not both.")
    W = _tensor(W_enc, "W_enc")
    if W.dim() != 2:
        raise ValueError(f"W_enc must be [width, d_sae], got {tuple(W.shape)}.")
    width, d_sae = int(W.shape[0]), int(W.shape[1])
    b = _tensor(b_enc, "b_enc").reshape(-1)
    if tuple(b.shape) != (d_sae,):
        raise ValueError(f"b_enc must be [{d_sae}], got {tuple(b.shape)}.")
    if b_dec is not None:
        d = _tensor(b_dec, "b_dec").reshape(-1)
        if tuple(d.shape) != (width,):
            raise ValueError(f"b_dec must be [{width}], got {tuple(d.shape)}.")
        b = b - d @ W
    vectors = W.T.contiguous()
    if input_scale is not None:
        vectors = vectors * float(input_scale)
    if pre_scale is not None:
        p = _tensor(pre_scale, "pre_scale").reshape(-1)
        if tuple(p.shape) != (d_sae,):
            raise ValueError(f"pre_scale must be [{d_sae}], got {tuple(p.shape)}.")
        vectors, b = vectors * p[:, None], b * p
    t = None
    nonlinearity = "relu"
    if threshold is not None:
        t = _tensor(threshold, "threshold").reshape(-1)
        if tuple(t.shape) != (d_sae,):
            raise ValueError(f"threshold must be [{d_sae}], got {tuple(t.shape)}.")
        nonlinearity = "jumprelu"
    if k is not None:
        if not 1 <= int(k) <= d_sae:
            raise ValueError(f"k must be in [1, {d_sae}], got {k}.")
        nonlinearity = "topk"
    return DirectionSet(
        point=to_address(point),
        vectors=vectors,
        bias=b,
        nonlinearity=nonlinearity,
        threshold=t,
        k_active=None if k is None else int(k),
    )


# --------------------------------------------------------------------------------- loaders --


def _point_for(hook_name: str | None, point: Address | str | None, model: Any) -> Address:
    if point is not None:
        return to_address(point)
    if not hook_name:
        raise ValueError("the SAE names no hook it was trained at; pass point= to say where it reads.")
    from interp_engine.mappers import sae_hook_to_point

    return sae_hook_to_point(hook_name, model)


def _encoder_from_config(
    cfg: Mapping[str, Any],
    weights: Mapping[str, torch.Tensor],
    *,
    point: Address | str | None,
    model: Any,
    input_scale: float | None = None,
) -> DirectionSet:
    """One SAE as SAELens's config describes it, refused where the encoder is not a DirectionSet."""
    metadata = cfg.get("metadata") or {}
    hook_name = cfg.get("hook_name") or cfg.get("hook_point") or metadata.get("hook_name")
    head_index = cfg.get("hook_head_index", metadata.get("hook_head_index"))
    if head_index is not None:
        raise ValueError(
            f"this SAE reads one head ({head_index}) of its hook; the engine's points are whole. "
            "Slice W_enc into the full point's basis and call sae_encoder."
        )
    architecture = cfg.get("architecture") or "standard"
    if architecture == "standard" and cfg.get("activation_fn", cfg.get("activation_fn_str", "relu")) == "topk":
        architecture = "topk"  # SAELens before 6.0 spelled a TopK SAE this way.
    if architecture not in SAE_ARCHITECTURES:
        raise ValueError(
            f"SAE architecture {architecture!r} has no single-matrix encoder a DirectionSet can hold; "
            f"supported: {sorted(SAE_ARCHITECTURES)}. sae_encoder takes the weights by hand."
        )
    normalize = cfg.get("normalize_activations", "none")
    if normalize in (True, False):
        normalize = "expected_average_only_in" if normalize else "none"
    if normalize not in ("none", "expected_average_only_in"):
        raise ValueError(
            f"this SAE normalizes its input ({normalize!r}) per row, which no fixed set of directions can fold in."
        )
    if normalize == "expected_average_only_in" and input_scale is None:
        # SAELens itself runs such an SAE unscaled when it has no factor to fold, and warns; so do we.
        warnings.warn(
            "this SAE was trained on inputs scaled by a constant (expected_average_only_in) and no "
            "input_scale was given, so it reads unscaled rows, as SAELens does without the factor.",
            stacklevel=3,
        )
    if cfg.get("finetuning_scaling_factor"):
        raise ValueError("this SAE carries a finetuning scaling factor, which acts after the encoder.")
    k = None
    if architecture == "topk":
        k = cfg.get("k") or (cfg.get("activation_fn_kwargs") or {}).get("k")
        if k is None:
            raise ValueError("a TopK SAE's config names no k.")
    pre_scale = None
    if architecture == "topk" and cfg.get("rescale_acts_by_decoder_norm"):
        if "W_dec" not in weights:
            raise ValueError("rescale_acts_by_decoder_norm needs W_dec, which the weights do not hold.")
        pre_scale = weights["W_dec"].float().norm(dim=-1)
    threshold = None
    if architecture == "jumprelu":
        if "threshold" in weights:
            threshold = weights["threshold"]
        elif "log_threshold" in weights:
            threshold = weights["log_threshold"].float().exp()
        else:
            raise ValueError("a JumpReLU SAE's weights hold no threshold.")
    apply_b_dec = cfg.get("apply_b_dec_to_input", True)
    return sae_encoder(
        _point_for(hook_name, point, model),
        weights["W_enc"],
        weights["b_enc"],
        b_dec=weights.get("b_dec") if apply_b_dec else None,
        threshold=threshold,
        k=None if k is None else int(k),
        input_scale=input_scale,
        pre_scale=pre_scale,
    )


def load_sae(
    path_or_repo: str | Path,
    folder: str = "",
    *,
    model: Any = None,
    point: Address | str | None = None,
    revision: str | None = None,
    input_scale: float | None = None,
) -> DirectionSet:
    """An SAE saved in SAELens's format, read as a DirectionSet without SAELens installed.

    ``path_or_repo`` is a local directory holding ``cfg.json`` and ``sae_weights.safetensors``, or a
    Hugging Face repo id, with ``folder`` the subdirectory inside it. The point comes from the
    config's hook name (pass ``model`` so it resolves exactly) unless ``point`` names it. Standard,
    JumpReLU and TopK SAEs load; any other architecture, or a per-row input normalization, is refused
    with the reason. An SAELens *release* name is not a repo: :func:`load_saelens` resolves those.
    """
    from safetensors.torch import load_file

    local = Path(path_or_repo) / folder
    if local.is_dir():
        cfg_path, weights_path = local / SAE_CFG_FILENAME, local / SAE_WEIGHTS_FILENAME
    else:
        from huggingface_hub import hf_hub_download

        def fetch(name: str) -> Path:
            filename = f"{folder.strip('/')}/{name}" if folder else name
            return Path(hf_hub_download(str(path_or_repo), filename, revision=revision))

        cfg_path, weights_path = fetch(SAE_CFG_FILENAME), fetch(SAE_WEIGHTS_FILENAME)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    weights = load_file(str(weights_path), device="cpu")
    scaling = weights.get("scaling_factor")
    if scaling is not None and not torch.allclose(scaling.float(), torch.ones_like(scaling, dtype=torch.float32)):
        raise ValueError("this SAE carries a finetuning scaling factor, which acts after the encoder.")
    return _encoder_from_config(cfg, weights, point=point, model=model, input_scale=input_scale)


def _require_saelens() -> Any:
    try:
        import sae_lens  # pyright: ignore[reportMissingImports]
    except ImportError as e:
        raise ImportError(
            "Loading an SAE through SAELens needs it installed: pip install sae-lens. "
            "interp-engine does not depend on it; load_sae reads SAELens-format files without it."
        ) from e
    return sae_lens


def from_saelens(sae: Any, *, model: Any = None, point: Address | str | None = None) -> DirectionSet:
    """The encoder of an SAE SAELens has loaded, as a DirectionSet reading what ``sae.encode`` reads.

    Reads the SAE's own config and parameters; the hook name is translated to an engine point
    unless ``point`` is given. The SAE stays where it is, untouched.
    """
    cfg = sae.cfg
    as_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(vars(cfg))
    architecture = cfg.architecture() if callable(getattr(cfg, "architecture", None)) else as_dict.get("architecture")
    as_dict["architecture"] = architecture
    metadata = getattr(cfg, "metadata", None)
    if metadata is not None and not isinstance(as_dict.get("metadata"), Mapping):
        as_dict["metadata"] = metadata.to_dict() if hasattr(metadata, "to_dict") else dict(vars(metadata))
    weights: dict[str, torch.Tensor] = {}
    for name in ("W_enc", "b_enc", "b_dec", "W_dec", "threshold", "log_threshold"):
        value = getattr(sae, name, None)
        if isinstance(value, torch.Tensor):
            weights[name] = value.detach().to("cpu", torch.float32)
    if getattr(sae, "finetuning_scaling_factor", None) is not None:
        as_dict["finetuning_scaling_factor"] = True
    return _encoder_from_config(as_dict, weights, point=point, model=model)


def load_saelens(
    release: str, sae_id: str, *, model: Any = None, point: Address | str | None = None, device: str = "cpu"
) -> DirectionSet:
    """``SAE.from_pretrained(release, sae_id)`` through SAELens, then :func:`from_saelens`."""
    sae_lens = _require_saelens()
    loaded = sae_lens.SAE.from_pretrained(release, sae_id, device=device)
    sae = loaded[0] if isinstance(loaded, tuple) else loaded
    return from_saelens(sae, model=model, point=point)
