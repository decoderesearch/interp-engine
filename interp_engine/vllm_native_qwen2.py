"""Qwen2 on vLLM's native Llama code, for vLLM versions that dropped the native Qwen2 module.

vLLM 0.35 deleted ``vllm.model_executor.models.qwen2`` and sends ``Qwen2ForCausalLM`` to its
generic Transformers backend. A Qwen2 decoder is the Llama decoder with a bias on the q, k and v
projections (none on the output projection), and the checkpoint uses the same parameter names,
so the native Llama classes build it once ``qkv_bias`` is set on the config: the decoder layer
reads that attribute for InternLM3, which has the same layout.

Sliding-window attention is the one Qwen2 feature the Llama decoder does not express. Released
Qwen2 and Qwen2.5 checkpoints ship with it off; a config that turns it on is refused rather than
run with full attention.

Imported only inside the process that builds the model, through the registry's lazy
``module:class`` string, so importing ``interp_engine`` never imports vLLM's model code.
"""

from __future__ import annotations

from typing import Any

from vllm.model_executor.models.llama import LlamaForCausalLM  # pyright: ignore[reportMissingImports]


class Qwen2ViaLlamaForCausalLM(LlamaForCausalLM):
    def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
        model_config = vllm_config.model_config
        configs = {
            id(c): c for c in (model_config.hf_config, getattr(model_config, "hf_text_config", None)) if c is not None
        }
        for cfg in configs.values():
            if getattr(cfg, "use_sliding_window", False):
                raise ValueError(
                    "Qwen2 with use_sliding_window=True is not supported on the native Llama path; "
                    "set use_sliding_window=False in the config or use an older vLLM."
                )
            cfg.qkv_bias = True
        super().__init__(vllm_config=vllm_config, prefix=prefix)
