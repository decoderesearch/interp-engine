"""The synchronous view of a model, on either backend.

:class:`SyncModel` mirrors :class:`~interp_engine.protocol.InterpModel` with the ``async``
removed, so notebook and script code can hold a vLLM model without an event loop. Reach it
through :func:`sync_model`, which caches one per model so the loop thread is shared.

    model = load_model("google/gemma-2-2b", backend="vllm")
    sync = sync_model(model)
    acts = sync.capture(sync.to_tokens("Hello")[0].tolist(), ["resid_post.10"])

Most callers never name this class: the free functions (``capture``, ``steer``,
``generate_stream``) dispatch through it themselves, and they are the documented surface. It is
public because a caller holding a protocol-typed model sometimes wants the whole surface
synchronously rather than one function at a time.

**Every method here is a three-line wrapper on purpose.** ``tests/test_sync_parity.py`` walks
the protocol and fails when one is missing or has drifted in signature, so adding an async
method to the protocol later is a red build until its twin exists -- which is the property that
keeps two surfaces from diverging by neglect. Do not replace these with ``__getattr__``: it
would pass that test vacuously and lose every type.

The eager backend is bridged the same way as vLLM even though its work is synchronous
underneath. One code path means one set of thread semantics and one shape of traceback; the
hot eager capture path does not come through here anyway, because ``capture`` keeps its
own in-process body (see :mod:`interp_engine.capture`).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import torch

from interp_engine._loop import LoopRunner
from interp_engine.address import Address
from interp_engine.protocol import InterpModel
from interp_engine.sampling import RecommendedSampling, SamplingSettings

if TYPE_CHECKING:
    from interp_engine.api import (
        DirectionLogitsTopK,
        DirectionSet,
        EngineDescription,
        FinalNormFold,
        ProjectedGeneration,
        ProjectionStep,
        TopProjection,
    )
    from interp_engine.autograd_support import GradSupport
    from interp_engine.protocol import Point
    from interp_engine.residual_basis import ResidualBasis
    from interp_engine.steer import GenStep
    from interp_engine.tokenize import Tokenize

#: Where :func:`sync_model` caches the facade on the model. Private, and an attribute rather
#: than a module-level map so it cannot outlive the model it belongs to.
_ATTR = "_ie_sync_model"


def sync_model(model: InterpModel) -> SyncModel:
    """The :class:`SyncModel` for ``model``, creating it once and reusing it after.

    Reused rather than rebuilt so that repeated calls share one loop thread, and so that a
    steering context opened through one call is visible to the next.

    This is also where the free functions' dispatch checks that what it was handed is a model
    at all, so passing something else fails here with a readable message instead of as an
    ``AttributeError`` from inside a wrapper.
    """
    existing = getattr(model, _ATTR, None)
    if isinstance(existing, SyncModel):
        return existing
    if not isinstance(model, InterpModel):
        raise TypeError(
            f"expected a model satisfying InterpModel, got {type(model).__name__}. "
            "Load one with `interp_engine.load_model(...)`."
        )
    facade = SyncModel(model)
    setattr(model, _ATTR, facade)
    return facade


class SyncModel:
    """A model's async surface, synchronously. See the module docstring.

    Construct through :func:`sync_model` rather than directly, so the loop thread is shared.
    """

    def __init__(self, model: InterpModel) -> None:
        self._model = model
        self._runner = LoopRunner(name=f"interp-engine-{model.hf_model_id}")

    def __repr__(self) -> str:
        return f"SyncModel({self._model.hf_model_id!r}, {type(self._model).__name__})"

    @property
    def model(self) -> InterpModel:
        """The wrapped model, for the backend-specific surface the protocol leaves out."""
        return self._model

    @property
    def runner(self) -> LoopRunner:
        """The loop thread this facade submits to, so dispatch code can share it."""
        return self._runner

    # --- identity and shape -------------------------------------------------
    @property
    def hf_model_id(self) -> str:
        return self._model.hf_model_id

    @property
    def tokenizer(self) -> Any:
        return self._model.tokenizer

    @property
    def tok(self) -> Tokenize:
        return self._model.tok

    @property
    def n_layers(self) -> int:
        return self._model.n_layers

    @property
    def d_model(self) -> int:
        return self._model.d_model

    @property
    def n_heads(self) -> int:
        return self._model.n_heads

    @property
    def n_kv_heads(self) -> int:
        return self._model.n_kv_heads

    @property
    def head_dim(self) -> int:
        return self._model.head_dim

    def is_linear_attention_layer(self, layer: int) -> bool:
        return self._model.is_linear_attention_layer(layer)

    @property
    def grad_support(self) -> GradSupport:
        return self._model.grad_support

    @property
    def hooks_available(self) -> bool:
        return self._model.hooks_available

    @property
    def graph_replay(self) -> bool:
        return self._model.graph_replay

    @property
    def static_points(self) -> tuple[Any, ...]:
        return self._model.static_points

    @property
    def static_writes(self) -> tuple[Any, ...]:
        return self._model.static_writes

    @property
    def residual_basis(self) -> ResidualBasis:
        return self._model.residual_basis

    # --- capability (already sync on every backend, and never touches the loop) ---
    def refuses(self, point: Address | str | Point, layer: int | None = None) -> str | None:
        return self._model.refuses(point, layer)

    def serves(self, point: Address | str | Point, layer: int | None = None) -> bool:
        return self._model.serves(point, layer)

    def describe(self) -> EngineDescription:
        return self._model.describe()

    # --- sampling -----------------------------------------------------------
    @property
    def recommended_sampling(self) -> RecommendedSampling:
        return self._model.recommended_sampling

    def sampling_settings(
        self,
        *,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        presence_penalty: float | None = None,
    ) -> SamplingSettings:
        return self._model.sampling_settings(
            temperature=temperature, top_k=top_k, top_p=top_p, presence_penalty=presence_penalty
        )

    # --- tokenization (already sync on both backends) -----------------------
    @property
    def tokenizer_prepends_bos(self) -> bool:
        return self._model.tokenizer_prepends_bos

    @property
    def default_prepend_bos(self) -> bool:
        return self._model.default_prepend_bos

    def to_tokens(self, text: str | list[str], **kwargs: Any) -> torch.Tensor:
        return self._model.to_tokens(text, **kwargs)

    def to_str_tokens(self, text: str | torch.Tensor, **kwargs: Any) -> list[str]:
        return self._model.to_str_tokens(text, **kwargs)

    def to_string(self, tokens: Any) -> str | list[str]:
        return self._model.to_string(tokens)

    # --- lifecycle ----------------------------------------------------------
    def warmup(self) -> None:
        self._runner.run(self._model.warmup(), what="warmup()")

    def shutdown(self) -> None:
        """Tear down the model, then the loop thread -- in that order.

        The engine's own teardown runs on this loop, so stopping the loop first would leave
        vLLM's child process holding the card with nothing left to reap it.
        """
        try:
            if self._runner.started:
                self._runner.run(self._model.shutdown(), what="shutdown()")
        finally:
            self._runner.close()

    # --- capture ------------------------------------------------------------
    def capture(
        self,
        prompt_token_ids: Sequence[int],
        points: Sequence[Address | str | Point],
        *,
        steering_spec: Any = None,
        detach: bool = True,
        rows: Sequence[int] | None = None,
    ) -> dict[Address, torch.Tensor]:
        return self._runner.run(
            self._model.capture(prompt_token_ids, points, steering_spec=steering_spec, detach=detach, rows=rows),
            what="capture()",
        )

    def project(
        self,
        prompt_token_ids: Sequence[int],
        directions: Sequence[DirectionSet],
        *,
        steering_spec: Any = None,
    ) -> list[torch.Tensor]:
        return self._runner.run(
            self._model.project(prompt_token_ids, directions, steering_spec=steering_spec),
            what="project()",
        )

    def project_top(
        self,
        prompt_token_ids: Sequence[int],
        directions: Sequence[DirectionSet],
        *,
        top_n: int = 32,
        steering_spec: Any = None,
    ) -> list[TopProjection]:
        return self._runner.run(
            self._model.project_top(prompt_token_ids, directions, top_n=top_n, steering_spec=steering_spec),
            what="project_top()",
        )

    def capture_generation(
        self,
        prompt_token_ids: Sequence[int],
        points: Sequence[Address | str | Point],
        *,
        max_tokens: int = 8,
        temperature: float = 0.0,
        seed: int | None = None,
        steering_spec: Any = None,
    ) -> tuple[Any, dict[Address, torch.Tensor]]:
        return self._runner.run(
            self._model.capture_generation(
                prompt_token_ids,
                points,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                steering_spec=steering_spec,
            ),
            what="capture_generation()",
        )

    def capture_generation_stream(
        self,
        prompt_token_ids: Sequence[int],
        points: Sequence[Address | str | Point],
        *,
        max_tokens: int = 8,
        temperature: float = 0.0,
        seed: int | None = None,
        steering_spec: Any = None,
    ) -> Iterator[tuple[dict[Address, torch.Tensor], list[int]]]:
        return self._runner.iterate(
            self._model.capture_generation_stream(
                prompt_token_ids,
                points,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                steering_spec=steering_spec,
            ),
            what="capture_generation_stream()",
        )

    def project_generation(
        self,
        prompt_token_ids: Sequence[int],
        directions: Sequence[DirectionSet],
        *,
        max_tokens: int = 8,
        temperature: float = 0.0,
        seed: int | None = None,
        steering_spec: Any = None,
    ) -> ProjectedGeneration:
        return self._runner.run(
            self._model.project_generation(
                prompt_token_ids,
                directions,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                steering_spec=steering_spec,
            ),
            what="project_generation()",
        )

    def project_generation_stream(
        self,
        prompt_token_ids: Sequence[int],
        directions: Sequence[DirectionSet],
        *,
        max_tokens: int = 8,
        temperature: float = 0.0,
        seed: int | None = None,
        steering_spec: Any = None,
    ) -> Iterator[ProjectionStep]:
        return self._runner.iterate(
            self._model.project_generation_stream(
                prompt_token_ids,
                directions,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                steering_spec=steering_spec,
            ),
            what="project_generation_stream()",
        )

    def capture_attention(
        self, prompt_token_ids: Sequence[int], layers: Sequence[int]
    ) -> dict[int, dict[str, torch.Tensor]]:
        return self._runner.run(
            self._model.capture_attention(prompt_token_ids, layers),
            what="capture_attention()",
        )

    # --- generation ---------------------------------------------------------
    def generate_text(
        self,
        prompt_token_ids: Sequence[int],
        *,
        max_tokens: int = 200,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        presence_penalty: float | None = None,
        seed: int | None = None,
    ) -> str:
        return self._runner.run(
            self._model.generate_text(
                prompt_token_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                presence_penalty=presence_penalty,
                seed=seed,
            ),
            what="generate_text()",
        )

    def generate_stream(
        self,
        prompt_token_ids: Sequence[int],
        *,
        max_tokens: int = 200,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        presence_penalty: float | None = None,
        seed: int | None = None,
    ) -> Iterator[str]:
        return self._runner.iterate(
            self._model.generate_stream(
                prompt_token_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                presence_penalty=presence_penalty,
                seed=seed,
            ),
            what="generate_stream()",
        )

    def generate_steps(
        self,
        prompt_token_ids: Sequence[int],
        *,
        max_tokens: int = 64,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        presence_penalty: float | None = None,
        stop_at_eos: bool = True,
        n_logprobs: int = 0,
        seed: int | None = None,
    ) -> Iterator[GenStep]:
        return self._runner.iterate(
            self._model.generate_steps(
                prompt_token_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                presence_penalty=presence_penalty,
                stop_at_eos=stop_at_eos,
                n_logprobs=n_logprobs,
                seed=seed,
            ),
            what="generate_steps()",
        )

    def generate_steps_from_embeds(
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
    ) -> Iterator[GenStep]:
        return self._runner.iterate(
            self._model.generate_steps_from_embeds(
                prompt_embeds,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                presence_penalty=presence_penalty,
                stop_at_eos=stop_at_eos,
                n_logprobs=n_logprobs,
                seed=seed,
            ),
            what="generate_steps_from_embeds()",
        )

    # --- lens ---------------------------------------------------------------
    def unembed_rows(self, token_ids: Sequence[int]) -> torch.Tensor:
        return self._runner.run(self._model.unembed_rows(token_ids), what="unembed_rows()")

    def final_norm_fold(self) -> FinalNormFold:
        return self._runner.run(self._model.final_norm_fold(), what="final_norm_fold()")

    def direction_logits(self, directions: torch.Tensor, *, center_vocab: bool = False) -> torch.Tensor:
        return self._runner.run(
            self._model.direction_logits(directions, center_vocab=center_vocab), what="direction_logits()"
        )

    def direction_logits_topk(
        self, directions: torch.Tensor, top_n: int, *, center_vocab: bool = False
    ) -> DirectionLogitsTopK:
        return self._runner.run(
            self._model.direction_logits_topk(directions, top_n, center_vocab=center_vocab),
            what="direction_logits_topk()",
        )

    def decode_residuals(self, residuals: torch.Tensor, *, detach: bool = True) -> torch.Tensor:
        return self._runner.run(self._model.decode_residuals(residuals, detach=detach), what="decode_residuals()")
