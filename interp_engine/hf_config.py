"""A checkpoint's transformers config, as transformers itself defines it.

vLLM registers its own config classes with ``AutoConfig`` the first time it resolves a model it ships
one for (``AutoConfig.register(..., exist_ok=True)``), so after any engine in the process has started,
``AutoConfig.from_pretrained`` returns vLLM's class instead of transformers'. vLLM's class carries what
its model file needs and can drop fields the engine reads its facts from: Inkling 2's has no
``layer_types``, so a static engine built after a hooked one read different facts from one built in a
fresh process (its graph mode among them, when Inkling was pinned to decode-only graphs). Every fact the engine
reads comes through :func:`auto_config` (as ``AutoConfig.from_pretrained`` imported from here), which
answers the same in a fresh process and a busy one.
"""

from __future__ import annotations

from typing import Any


def auto_config(hf_model_id: str, **kwargs: Any) -> Any:
    """``AutoConfig.from_pretrained(hf_model_id, **kwargs)``, but transformers' own class where vLLM
    re-registered the model type (and the vLLM class only where transformers has none)."""
    import transformers
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(hf_model_id, **kwargs)
    if not type(cfg).__module__.startswith("vllm."):
        return cfg
    from transformers.models.auto import configuration_auto

    names: dict[str, str] = getattr(configuration_auto, "CONFIG_MAPPING_NAMES", {})
    name = names.get(str(getattr(cfg, "model_type", "")))
    own = getattr(transformers, name, None) if name else None
    if own is None:
        return cfg
    return own.from_pretrained(hf_model_id, **{k: v for k, v in kwargs.items() if k != "trust_remote_code"})


class AutoConfig:
    """``transformers.AutoConfig`` for the engine's own reads: :func:`auto_config` behind the same name, so
    a module imports it from here instead of transformers and nothing else changes."""

    from_pretrained = staticmethod(auto_config)
