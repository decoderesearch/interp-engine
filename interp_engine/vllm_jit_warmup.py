"""Keep vLLM's JIT kernel warmup on for the hooked (``enforce_eager``) engine.

From vLLM 0.31, ``enforce_eager=True`` also turns off ``kernel_config.enable_jit_warmup``, so
Triton and FlashInfer kernels compile on the first real batch of each shape instead of at engine
start. The hooked backend always runs eager, so its first batches pay that compile: Qwen3.5-0.8B
decodes 32 x 128 tokens at about 1,180 tok/s on the first batch and 3,800 tok/s after it.

The worker half turns the flag back on for the length of ``Worker.compile_or_warm_up_model``
only, then restores it, so the warmup runs as it did on 0.30. vLLM's runtime JIT monitor, which
that method also starts when the flag is on, is kept off as it would have been: hooks may still
compile kernels at run time, and the monitor would only warn about it.
"""

from __future__ import annotations


def patch_eager_jit_warmup() -> None:
    """Wrap ``Worker.compile_or_warm_up_model`` to run JIT warmup under ``enforce_eager``.

    Does nothing when vLLM has no such flag (before 0.31 it was never turned off) or when the
    worker class cannot be imported.
    """
    try:
        from vllm.v1.worker.gpu_worker import Worker  # pyright: ignore[reportMissingImports]
    except Exception:  # noqa: BLE001
        return
    orig = getattr(Worker, "compile_or_warm_up_model", None)
    if orig is None or getattr(orig, "_ie_jit_warmup", False):
        return

    def compile_or_warm_up_model(self, *args, **kwargs):  # noqa: ANN001, ANN202
        kernel_config = getattr(self.vllm_config, "kernel_config", None)
        if (
            kernel_config is None
            or not hasattr(kernel_config, "enable_jit_warmup")
            or kernel_config.enable_jit_warmup
            or not self.model_config.enforce_eager
        ):
            return orig(self, *args, **kwargs)
        kernel_config.enable_jit_warmup = True
        self._maybe_activate_jit_monitor = lambda: None
        try:
            return orig(self, *args, **kwargs)
        finally:
            kernel_config.enable_jit_warmup = False
            del self._maybe_activate_jit_monitor

    compile_or_warm_up_model._ie_jit_warmup = True  # type: ignore[attr-defined]
    Worker.compile_or_warm_up_model = compile_or_warm_up_model  # type: ignore[method-assign]
