"""The model's own stream-collapse head: how a hyper-connection trunk becomes one ``d_model`` vector.

A hyper-connection trunk (DeepSeek-V4's ``hc_mult`` streams) does not hand its final norm a residual;
it hands it the output of a learned head that weights the streams *per token*::

    flat = rmsnorm(x.flatten(-2))                       # [..., n_streams * d_model], unweighted
    pre  = sigmoid(flat @ fn.T * scale + base) + eps    # [..., n_streams], NOT normalised to 1
    out  = sum_s pre[..., s] * x[..., s, :]             # [..., d_model]

That is the vector the model decodes at its last layer. The ``mean`` a fitted lens declares is a
different vector there -- uniform weights where the head's are input-dependent -- so a logit lens
that means "the model's own read-out" has to apply this instead, and at the last layer the two are
checkably different: the model's own output is the ground truth.

Which modules carry a head, and under which attribute names, is the only per-architecture fact here:
:data:`HEAD_LAYOUTS` lists them. Everything else is generic, so a new hyper-connection family opts in
by naming its parameters there.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StreamHead:
    """One model's stream-collapse head, as plain tensors."""

    fn: torch.Tensor
    """``[n_streams, n_streams * d_model]``: the mixing projection of the flattened, normed stack."""

    base: torch.Tensor
    """``[n_streams]``: added to the scaled mix before the sigmoid."""

    scale: torch.Tensor
    """``[1]``: multiplies the mix before ``base`` is added."""

    rms_eps: float
    """The unweighted RMS norm's epsilon over the flattened stack."""

    hc_eps: float
    """Added to each sigmoid gate."""

    @property
    def n_streams(self) -> int:
        return int(self.fn.shape[0])

    def to(self, device: torch.device | str) -> StreamHead:
        return StreamHead(
            fn=self.fn.to(device),
            base=self.base.to(device),
            scale=self.scale.to(device),
            rms_eps=self.rms_eps,
            hc_eps=self.hc_eps,
        )


def apply_stream_head(tensor: torch.Tensor, head: StreamHead) -> torch.Tensor:
    """Collapse a ``(..., n_streams, d_model)`` stack with ``head``. Returns ``(..., d_model)``.

    Computed in float32 and cast back to the input's dtype, as the reference implementation does.
    """
    if tensor.ndim < 2 or tensor.shape[-2] != head.n_streams:
        raise ValueError(
            f"the stream head collapses {head.n_streams} streams second-from-last, but the tensor here "
            f"is {tuple(tensor.shape)}"
        )
    d_model = int(tensor.shape[-1])
    if int(head.fn.shape[-1]) != head.n_streams * d_model:
        raise ValueError(
            f"the stream head expects d_model {int(head.fn.shape[-1]) // head.n_streams}, but the "
            f"tensor here is {d_model} wide"
        )
    device = tensor.device
    x = tensor.float()
    flat = x.flatten(-2)
    flat = flat * torch.rsqrt(flat.pow(2).mean(dim=-1, keepdim=True) + head.rms_eps)
    mixes = flat @ head.fn.to(device=device, dtype=torch.float32).T
    scale = head.scale.to(device=device, dtype=torch.float32).reshape(-1)[0]
    gates = torch.sigmoid(mixes * scale + head.base.to(device=device, dtype=torch.float32)) + head.hc_eps
    return (gates.unsqueeze(-1) * x).sum(dim=-2).to(tensor.dtype)


@dataclass(frozen=True)
class HeadLayout:
    """Where one implementation keeps its head: attribute names on the module that owns it."""

    fn: str
    base: str
    scale: str
    rms_eps: str
    """Dotted path from the owning module to the norm epsilon (a float)."""
    hc_eps: str
    module_suffix: str = ""
    """When set, only a module whose qualified name ends in this owns a head of this layout. Guards
    layouts whose parameter names are shared with the per-layer hyper-connections."""


HEAD_LAYOUTS: tuple[HeadLayout, ...] = (
    # vLLM's DeepseekV4Model keeps the head's parameters on the model itself.
    HeadLayout(fn="hc_head_fn", base="hc_head_base", scale="hc_head_scale", rms_eps="rms_norm_eps", hc_eps="hc_eps"),
    # transformers' DeepseekV4HyperHead (and GLM-5-Next's, the same layout) is its own module, `hc_head`.
    HeadLayout(
        fn="hc_fn", base="hc_base", scale="hc_scale", rms_eps="input_norm.eps", hc_eps="eps", module_suffix="hc_head"
    ),
)


def _float_at(obj: object, path: str) -> float:
    """The number at dotted ``path`` under ``obj``. Raises ``AttributeError`` or ``TypeError``."""
    for part in path.split("."):
        obj = getattr(obj, part)
    if isinstance(obj, bool) or not isinstance(obj, int | float):
        raise TypeError(f"{path} is {type(obj).__name__}, not a number")
    return float(obj)


def find_stream_head(model: torch.nn.Module) -> StreamHead | None:
    """The first stream-collapse head in ``model``'s tree, or ``None`` when it has none.

    Pre-order, so the trunk's own head is found before any deeper copy (a speculative-decoding
    layer carries its own).
    """
    for name, module in model.named_modules():
        for layout in HEAD_LAYOUTS:
            if layout.module_suffix and not name.endswith(layout.module_suffix):
                continue
            fn = getattr(module, layout.fn, None)
            base = getattr(module, layout.base, None)
            scale = getattr(module, layout.scale, None)
            if not all(isinstance(t, torch.Tensor) for t in (fn, base, scale)):
                continue
            assert isinstance(fn, torch.Tensor) and isinstance(base, torch.Tensor) and isinstance(scale, torch.Tensor)
            try:
                rms_eps = _float_at(module, layout.rms_eps)
                hc_eps = _float_at(module, layout.hc_eps)
            except (AttributeError, TypeError):
                continue
            return StreamHead(fn=fn.detach(), base=base.detach(), scale=scale.detach(), rms_eps=rms_eps, hc_eps=hc_eps)
    return None


def no_stream_head_error(architecture: str = "") -> ValueError:
    where = f"{architecture} " if architecture else "this model "
    return ValueError(
        f"stream reduction 'head' applies the model's own stream-collapse head, and {where}has none "
        "the engine recognises (interp_engine.stream_head.HEAD_LAYOUTS). Use 'mean', 'sum' or "
        "'select', or add the architecture's head layout there."
    )
