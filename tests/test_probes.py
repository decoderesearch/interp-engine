"""``interp_engine.probes``: each loader's DirectionSet reads what the original probe or SAE reads.

Each test computes the original's arithmetic directly -- a standardized logistic-regression logit,
SAELens's ``encode`` written out -- and holds the folded set to it on random rows. No model, no
SAELens: the SAELens-format files are written here, in the layout SAELens saves.
"""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from interp_engine import DirectionSet, from_saelens, linear_probe, load_sae, load_saelens, sae_encoder
from interp_engine.address import Address
from interp_engine.directions import apply_set, check_directions

D, S, N = 12, 32, 7


def _t(*shape: int, seed: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


ROWS = _t(N, D, seed=0) * 3


def _close(a: torch.Tensor, b: torch.Tensor) -> None:
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)


# --- linear probes ------------------------------------------------------------------------------
def test_a_numpy_coef_and_intercept_give_the_decision_function() -> None:
    coef, intercept = np.asarray(_t(1, D, seed=1)), np.asarray([0.5])
    s = linear_probe("resid_post.3", coef, intercept)
    assert isinstance(s, DirectionSet) and s.point == Address("resid_post", 3)
    _close(apply_set(ROWS, s), ROWS @ torch.as_tensor(coef).float().T + 0.5)


def test_a_one_dimensional_weight_is_one_direction() -> None:
    s = linear_probe("resid_post.3", _t(D, seed=1))
    assert tuple(s.vectors.shape) == (1, D) and check_directions([s])


def test_a_standardization_is_folded_in_exactly() -> None:
    w, b = _t(3, D, seed=1), _t(3, seed=2)
    mean, scale = _t(D, seed=3), _t(D, seed=4).abs() + 0.5
    s = linear_probe("resid_post.3", w, b, mean=mean, scale=scale)
    _close(apply_set(ROWS, s), ((ROWS - mean) / scale) @ w.T + b)


def test_a_scalar_bias_is_shared_by_every_direction() -> None:
    s = linear_probe("resid_post.3", _t(3, D, seed=1), 2.0)
    _close(s.bias, torch.full((3,), 2.0))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"weight": _t(2, 3, D, seed=1)}, r"\[width\] or \[k, width\]"),
        ({"weight": _t(2, D, seed=1), "bias": _t(3, seed=2)}, r"bias must be a scalar or \[2\]"),
        ({"weight": _t(2, D, seed=1), "mean": _t(D + 1, seed=2)}, rf"mean must be \[{D}\]"),
        ({"weight": _t(2, D, seed=1), "scale": torch.zeros(D)}, "zero entry"),
    ],
)
def test_a_malformed_probe_is_refused(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        linear_probe("resid_post.3", **kwargs)


# --- SAE encoders -------------------------------------------------------------------------------
def _saelens_encode(
    x: torch.Tensor, W: torch.Tensor, b_enc: torch.Tensor, b_dec: torch.Tensor, **kw: Any
) -> torch.Tensor:
    """SAELens's encode, written out: process_sae_in, the pre-activation, then the activation."""
    pre = (x - b_dec) @ W + b_enc
    if kw.get("rescale_by") is not None:
        pre = pre * kw["rescale_by"]
    if kw.get("threshold") is not None:
        return torch.relu(pre) * (pre > kw["threshold"]).float()
    if kw.get("k") is not None:
        top = torch.topk(pre, kw["k"], dim=-1)
        return torch.zeros_like(pre).scatter(-1, top.indices, top.values.relu())
    return torch.relu(pre)


W_ENC, B_ENC, B_DEC, THRESHOLD = _t(D, S, seed=10), _t(S, seed=11), _t(D, seed=12), _t(S, seed=13).abs()


def test_a_relu_sae_folds_b_dec_into_its_bias() -> None:
    s = sae_encoder("resid_post.3", W_ENC, B_ENC, b_dec=B_DEC)
    assert s.nonlinearity == "relu" and tuple(s.vectors.shape) == (S, D)
    _close(apply_set(ROWS, s), _saelens_encode(ROWS, W_ENC, B_ENC, B_DEC))


def test_a_jumprelu_sae_reads_what_saelens_reads() -> None:
    s = sae_encoder("resid_post.3", W_ENC, B_ENC, b_dec=B_DEC, threshold=THRESHOLD)
    got = apply_set(ROWS, s)
    _close(got, _saelens_encode(ROWS, W_ENC, B_ENC, B_DEC, threshold=THRESHOLD))
    assert (got == 0).any() and (got > 0).any()


def test_a_topk_sae_reads_what_saelens_reads() -> None:
    s = sae_encoder("resid_post.3", W_ENC, B_ENC, b_dec=B_DEC, k=5)
    _close(apply_set(ROWS, s), _saelens_encode(ROWS, W_ENC, B_ENC, B_DEC, k=5))


def test_decoder_norm_rescaling_is_folded_into_vectors_and_bias() -> None:
    norms = _t(S, seed=14).abs() + 0.1
    s = sae_encoder("resid_post.3", W_ENC, B_ENC, b_dec=B_DEC, k=5, pre_scale=norms)
    _close(apply_set(ROWS, s), _saelens_encode(ROWS, W_ENC, B_ENC, B_DEC, k=5, rescale_by=norms))


def test_an_input_scale_multiplies_the_rows_first() -> None:
    s = sae_encoder("resid_post.3", W_ENC, B_ENC, b_dec=B_DEC, input_scale=0.25)
    _close(apply_set(ROWS, s), _saelens_encode(ROWS * 0.25, W_ENC, B_ENC, B_DEC))


def test_threshold_and_k_together_are_refused() -> None:
    with pytest.raises(ValueError, match="not both"):
        sae_encoder("resid_post.3", W_ENC, B_ENC, threshold=THRESHOLD, k=3)


# --- SAELens-format files -----------------------------------------------------------------------
def _save(tmp: Path, cfg: dict, weights: dict[str, torch.Tensor]) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "cfg.json").write_text(json.dumps(cfg))
    save_file({k: v.contiguous() for k, v in weights.items()}, str(tmp / "sae_weights.safetensors"))
    return tmp


def _v6_cfg(architecture: str, hook: str = "blocks.3.hook_resid_post", **extra: Any) -> dict:
    return {
        "architecture": architecture,
        "d_in": D,
        "d_sae": S,
        "dtype": "float32",
        "apply_b_dec_to_input": True,
        "normalize_activations": "none",
        "reshape_activations": "none",
        "metadata": {"hook_name": hook, "sae_lens_version": "6.47.1"},
        **extra,
    }


WEIGHTS = {"W_enc": W_ENC, "b_enc": B_ENC, "b_dec": B_DEC, "W_dec": _t(S, D, seed=15)}


def test_a_jumprelu_file_loads_at_its_hooks_point(tmp_path: Path) -> None:
    path = _save(tmp_path, _v6_cfg("jumprelu"), {**WEIGHTS, "threshold": THRESHOLD})
    s = load_sae(path)
    assert s.point == Address("resid_post", 3) and s.nonlinearity == "jumprelu"
    _close(apply_set(ROWS, s), _saelens_encode(ROWS, W_ENC, B_ENC, B_DEC, threshold=THRESHOLD))


def test_a_topk_file_with_decoder_norm_rescaling_loads(tmp_path: Path) -> None:
    cfg = _v6_cfg("topk", k=4, rescale_acts_by_decoder_norm=True)
    s = load_sae(_save(tmp_path, cfg, WEIGHTS))
    norms = WEIGHTS["W_dec"].norm(dim=-1)
    _close(apply_set(ROWS, s), _saelens_encode(ROWS, W_ENC, B_ENC, B_DEC, k=4, rescale_by=norms))


def test_a_pre_6_config_loads_by_its_old_spellings(tmp_path: Path) -> None:
    cfg = {
        "hook_point": "blocks.2.hook_mlp_out",
        "d_in": D,
        "d_sae": S,
        "dtype": "float32",
        "activation_fn_str": "topk",
        "activation_fn_kwargs": {"k": 3},
        "apply_b_dec_to_input": False,
    }
    s = load_sae(_save(tmp_path / "sub", cfg, WEIGHTS), point=None)
    assert s.point == Address("mlp_out", 2) and s.k_active == 3
    _close(apply_set(ROWS, s), _saelens_encode(ROWS, W_ENC, B_ENC, torch.zeros(D), k=3))


def test_a_folder_inside_a_directory_and_an_explicit_point(tmp_path: Path) -> None:
    _save(tmp_path / "layer_3", _v6_cfg("standard"), WEIGHTS)
    s = load_sae(tmp_path, "layer_3", point="resid_mid.3")
    assert s.point == Address("resid_mid", 3) and s.nonlinearity == "relu"


@pytest.mark.parametrize(
    ("cfg", "match"),
    [
        (_v6_cfg("gated"), "no single-matrix encoder"),
        (_v6_cfg("standard", normalize_activations="layer_norm"), "per row"),
        (_v6_cfg("standard", hook_head_index=2), "one head"),
        (_v6_cfg("jumprelu"), "no threshold"),
        (_v6_cfg("topk"), "names no k"),
    ],
)
def test_an_encoder_a_set_cannot_hold_is_refused(tmp_path: Path, cfg: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        load_sae(_save(tmp_path, cfg, WEIGHTS))


def test_an_unfolded_constant_normalization_warns_and_reads_unscaled(tmp_path: Path) -> None:
    path = _save(tmp_path, _v6_cfg("standard", normalize_activations="expected_average_only_in"), WEIGHTS)
    with pytest.warns(UserWarning, match="input_scale"):
        s = load_sae(path)
    _close(apply_set(ROWS, s), _saelens_encode(ROWS, W_ENC, B_ENC, B_DEC))
    scaled = load_sae(path, input_scale=2.0)
    _close(apply_set(ROWS, scaled), _saelens_encode(2.0 * ROWS, W_ENC, B_ENC, B_DEC))


# --- an SAE SAELens loaded ----------------------------------------------------------------------
def _fake_saelens(architecture: str, **cfg: Any) -> Any:
    """The attributes from_saelens reads off a SAELens 6 SAE, and nothing more."""
    fields = {"apply_b_dec_to_input": True, "normalize_activations": "none", **cfg}
    metadata = types.SimpleNamespace(to_dict=lambda: {"hook_name": "blocks.5.hook_resid_pre"})
    config = types.SimpleNamespace(
        architecture=lambda: architecture, to_dict=lambda: dict(fields), metadata=metadata, **fields
    )
    return types.SimpleNamespace(cfg=config, W_enc=W_ENC, b_enc=B_ENC, b_dec=B_DEC, threshold=THRESHOLD)


def test_from_saelens_reads_the_sae_s_own_config_and_parameters() -> None:
    s = from_saelens(_fake_saelens("jumprelu"))
    assert s.point == Address("resid_pre", 5)
    _close(apply_set(ROWS, s), _saelens_encode(ROWS, W_ENC, B_ENC, B_DEC, threshold=THRESHOLD))


def test_from_saelens_topk_reads_k_from_the_config() -> None:
    s = from_saelens(_fake_saelens("topk", k=6))
    assert (s.nonlinearity, s.k_active) == ("topk", 6)


def test_load_saelens_names_the_package_it_needs(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real = builtins.__import__

    def refuse(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "sae_lens":
            raise ImportError("No module named 'sae_lens'")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(ImportError, match="pip install sae-lens"):
        load_saelens("some-release", "some-id")
