"""Keep vLLM's native model code for architectures it has moved to its Transformers backend.

From vLLM 0.35 the registry sends ``LlamaForCausalLM`` and ``Qwen2ForCausalLM`` to the generic
Transformers backend (``TransformersForCausalLM``). The native Llama implementation still ships
in ``vllm.model_executor.models.llama`` (Mistral and the Eagle drafters subclass it), and Qwen2
runs on it with a bias on q/k/v (:mod:`interp_engine.vllm_native_qwen2`). The generic
backend runs the transformers module tree under vLLM's attention, which is slower for hooked
capture and changes the module names the engine taps.

This points those architectures back at the native classes. It runs in every process that
resolves a model -- the frontend, where the architecture is checked, and each worker, where the
model is built -- because each one holds its own registry. An architecture whose native module
or class is missing in the installed vLLM is left alone, so older and newer versions are safe.
"""

from __future__ import annotations

import importlib

#: Architecture -> (importable module, class name). Each must be native vLLM model code.
NATIVE_ARCHS: dict[str, tuple[str, str]] = {
    "LlamaForCausalLM": ("vllm.model_executor.models.llama", "LlamaForCausalLM"),
    # vLLM 0.35 deleted its Qwen2 module; Qwen2 is the Llama decoder with q/k/v bias.
    "Qwen2ForCausalLM": ("interp_engine.vllm_native_qwen2", "Qwen2ViaLlamaForCausalLM"),
}


def restore_native_archs() -> list[str]:
    """Register the native class for each architecture in :data:`NATIVE_ARCHS` the registry
    currently sends to the Transformers backend. Returns the architectures it changed."""
    try:
        from vllm import ModelRegistry  # pyright: ignore[reportMissingImports]
    except Exception:  # noqa: BLE001
        return []
    changed: list[str] = []
    for arch, (module, cls) in NATIVE_ARCHS.items():
        current = ModelRegistry.models.get(arch)
        if current is None or not str(getattr(current, "module_name", "")).endswith(".transformers"):
            continue
        try:
            if not hasattr(importlib.import_module(module), cls):
                continue
        except Exception:  # noqa: BLE001
            continue
        ModelRegistry.register_model(arch, f"{module}:{cls}")
        changed.append(arch)
    return changed
