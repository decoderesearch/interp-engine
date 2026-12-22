"""The engine reads transformers' config class even after vLLM has re-registered the model type."""

from __future__ import annotations

import json

from transformers import AutoConfig, GPT2Config, PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from interp_engine.hf_config import auto_config


class _VllmGPT2Config(PretrainedConfig):
    """Stands in for a vLLM config class: same model type, fewer fields."""

    model_type = "gpt2"


_VllmGPT2Config.__module__ = "vllm.models.fake.configs"


def test_a_vllm_registered_config_class_is_read_as_transformers_own(tmp_path) -> None:  # noqa: ANN001
    """vLLM registers its own Inkling 2 config with AutoConfig once an engine resolves the model, and
    that class has no `layer_types`. Facts read after that changed, and a static engine built after a
    hooked one lost its decode-only graph pin."""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt2", "n_layer": 2, "n_embd": 8, "n_head": 2}))
    AutoConfig.register("gpt2", _VllmGPT2Config, exist_ok=True)
    try:
        assert type(AutoConfig.from_pretrained(tmp_path)) is _VllmGPT2Config
        cfg = auto_config(str(tmp_path), trust_remote_code=True)
    finally:
        CONFIG_MAPPING._extra_content.pop("gpt2", None)
    assert type(cfg) is GPT2Config
    assert cfg.n_layer == 2


def test_an_ordinary_config_is_returned_as_autoconfig_reads_it(tmp_path) -> None:  # noqa: ANN001
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt2", "n_layer": 3}))
    assert type(auto_config(str(tmp_path))) is GPT2Config
