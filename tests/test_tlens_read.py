"""TransformerLens' query/key hooks, one head of a per-head hook, and ``hook_normalized`` as a capture.

Three gaps a SAELens-config consumer hit in :func:`tlens_hook_to_point`, closed without weakening
what it refuses:

* ``attn.hook_q``/``attn.hook_k`` are the projection's output before QK-norm and RoPE. That is a
  canonical point (``q_norm_in``/``k_norm_in``) on a QK-norm family, a module reachable only by
  dotted path on a family without one, and nothing on a fused-qkv family -- so the model decides, and
  without one the name is refused rather than guessed.
* ``hook_head_index`` selects ``act[:, :, head]`` of a per-head TransformerLens tensor; ours are
  flattened, so :class:`TlensRead` splits them with the *layer's* head count and width.
* ``ln{1,2}.hook_normalized`` stays refused as a point, and becomes a capture of the norm's input
  plus the pre-gain division -- except where the block has no pre-sublayer norm (OLMo-2/3).

Each of these was also checked against a real TransformerLens 3.7 ``HookedTransformer`` (Qwen3-0.6B,
Qwen2.5-0.5B, OLMo-2-0425-1B, gemma-3-270m, gpt2; relative error <= 3e-6 in fp32) when they were
written. That comparison needs the validator's dependencies, so what is pinned here is weight-free:
the resolution, against real module trees on meta, and the arithmetic, on synthetic tensors.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from interp_engine import TlensRead, UnmappedHook, pre_gain_normalized, tlens_read
from interp_engine.address import Address
from interp_engine.mappers import tlens_hook_to_point


def _quirks_only(*, qk_norm: object = None, fused_qkv: bool = False) -> SimpleNamespace:
    """An ``EagerModel``-shaped stand-in with quirks and no module tree, as a vLLM client would be."""
    quirks = SimpleNamespace(sandwich_norms=False, n_residual_streams=1, qk_norm=qk_norm, fused_qkv=fused_qkv)
    return SimpleNamespace(arch=SimpleNamespace(quirks=quirks))


class _Arch:
    """Just enough of an ``ArchSpec`` to resolve a projection and split heads, per layer."""

    def __init__(self, *, n_heads=4, n_kv_heads=2, head_dim=8, wide_layer=None, q_width=None):
        self.quirks = SimpleNamespace(sandwich_norms=False, n_residual_streams=1, qk_norm=None, fused_qkv=False)
        self.n_heads, self._kv, self._hd, self._wide = n_heads, n_kv_heads, head_dim, wide_layer
        self.architecture = "Synthetic"
        hd_q = q_width or n_heads * head_dim
        self.layers = torch.nn.ModuleList(
            torch.nn.ModuleDict(
                {"q_proj": torch.nn.Linear(16, hd_q, bias=False), "k_proj": torch.nn.Linear(16, n_kv_heads * head_dim)}
            )
            for _ in range(3)
        )

    def head_dim_for_layer(self, layer):
        return self._hd * (2 if layer == self._wide else 1)

    value_head_dim_for_layer = head_dim_for_layer

    def kv_heads_for_layer(self, layer):
        return self._kv

    def q_proj(self, layer):
        return self.layers[layer]["q_proj"]

    def k_proj(self, layer):
        return self.layers[layer]["k_proj"]


def _with_tree(**kwargs) -> SimpleNamespace:
    arch = _Arch(**kwargs)
    root = torch.nn.Module()
    root.layers = arch.layers
    return SimpleNamespace(arch=arch, hf_model=root)


# --- hook_q / hook_k -----------------------------------------------------------


@pytest.mark.parametrize("hook", ["attn.hook_q", "hook_q", "attn.hook_k", "hook_k"])
def test_query_and_key_hooks_need_a_model_because_no_reading_is_right_almost_everywhere(hook):
    with pytest.raises(UnmappedHook, match=r"_norm_in.*Pass the loaded model"):
        tlens_hook_to_point(f"blocks.2.{hook}")


@pytest.mark.parametrize("shape", ["per_head", "flat"])
def test_on_a_qk_norm_family_they_are_the_norms_input(shape):
    model = _quirks_only(qk_norm=shape)
    assert tlens_hook_to_point("blocks.4.attn.hook_q", model) == Address("q_norm_in", 4)
    assert tlens_hook_to_point("blocks.4.hook_k", model) == Address("k_norm_in", 4)


def test_they_are_never_the_norms_output():
    """``*_norm_out`` is a whole normalization later and shares the shape -- the expensive confusion."""
    model = _quirks_only(qk_norm="per_head")
    assert tlens_hook_to_point("blocks.0.attn.hook_q", model).name != "q_norm_out"


def test_without_a_qk_norm_they_are_the_projection_module_by_dotted_path():
    model = _with_tree()
    assert tlens_hook_to_point("blocks.1.attn.hook_q", model) == Address("layers.1.q_proj")
    assert tlens_hook_to_point("blocks.1.attn.hook_k", model) == Address("layers.1.k_proj")


def test_without_a_module_tree_the_dotted_path_cannot_be_named():
    with pytest.raises(UnmappedHook, match="Pass the loaded EagerModel"):
        tlens_hook_to_point("blocks.1.attn.hook_q", _quirks_only())


def test_a_fused_qkv_family_is_refused_with_the_split_recipe():
    with pytest.raises(UnmappedHook, match="split_fused_qkv"):
        tlens_hook_to_point("blocks.1.attn.hook_k", _quirks_only(fused_qkv=True))


def test_a_projection_wider_than_its_heads_is_not_called_the_query():
    """A double-width ``q_proj`` carries an output gate too, so its output is not TL's ``hook_q``."""
    with pytest.raises(UnmappedHook, match="double-width"):
        tlens_hook_to_point("blocks.0.attn.hook_q", _with_tree(q_width=64))


def test_a_model_with_no_qk_norm_quirk_is_refused():
    with pytest.raises(UnmappedHook, match="no `qk_norm` quirk"):
        tlens_hook_to_point("blocks.0.attn.hook_q", SimpleNamespace())


def test_the_unknown_hook_message_lists_the_new_names():
    with pytest.raises(UnmappedHook, match="attn.hook_q"):
        tlens_hook_to_point("blocks.0.attn.hook_nonsense")


@pytest.mark.parametrize(
    ("arch", "query", "key"),
    [
        ("LlamaForCausalLM", Address("model.layers.3.self_attn.q_proj"), Address("model.layers.3.self_attn.k_proj")),
        ("Qwen3ForCausalLM", Address("q_norm_in", 3), Address("k_norm_in", 3)),
    ],
)
def test_resolution_against_real_module_trees(arch, query, key):
    """Where a wrong attribute path would show up: real trees, on meta, so no weights are read."""
    from tests.synthetic_families import eager_on_meta

    model = eager_on_meta(arch)
    assert tlens_hook_to_point("blocks.3.attn.hook_q", model) == query
    assert tlens_hook_to_point("blocks.3.attn.hook_k", model) == key


def test_a_real_fused_qkv_tree_is_refused():
    from tests.synthetic_families import eager_on_meta

    with pytest.raises(UnmappedHook, match="fused qkv"):
        tlens_hook_to_point("blocks.3.attn.hook_q", eager_on_meta("GPT2LMHeadModel"))


# --- one head ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("hook", "count", "width"),
    [("attn.hook_z", 4, 8), ("attn.hook_v", 2, 8), ("attn.hook_q", 4, 8), ("attn.hook_k", 2, 8)],
)
def test_a_head_is_split_with_the_right_count_and_width(hook, count, width):
    """``value``/``key`` index KV heads, as TL's unrepeated ``hook_v``/``hook_k`` do."""
    read = tlens_read(f"blocks.1.{hook}", _with_tree(), head_index=1)
    assert (read.head_count, read.head_dim) == (count, width)


def test_head_widths_are_read_per_layer():
    """Gemma-4's full-attention layers are wider; the model-wide number would scramble heads silently."""
    model = _with_tree(wide_layer=2)
    assert tlens_read("blocks.1.attn.hook_z", model, head_index=0).head_dim == 8
    assert tlens_read("blocks.2.attn.hook_z", model, head_index=0).head_dim == 16


def test_apply_selects_transformerlens_act_at_head():
    read = TlensRead("blocks.0.attn.hook_z", Address("z", 0), layer=0, head_index=2, head_count=4, head_dim=3)
    flat = torch.arange(2 * 5 * 12, dtype=torch.float32).reshape(2, 5, 12)
    expected = flat.reshape(2, 5, 4, 3)[:, :, 2]
    assert torch.equal(read.apply(flat), expected)


def test_apply_leaves_a_per_head_capture_unsplit():
    read = TlensRead(
        "blocks.0.attn.hook_q",
        Address("q_norm_in", 0),
        layer=0,
        head_index=1,
        head_count=4,
        head_dim=3,
        per_head_capture=True,
    )
    per_head = torch.randn(2, 5, 4, 3)
    assert torch.equal(read.apply(per_head), per_head[:, :, 1])


def test_apply_refuses_a_width_the_heads_do_not_account_for():
    read = TlensRead("blocks.0.attn.hook_z", Address("z", 0), layer=0, head_index=0, head_count=4, head_dim=3)
    with pytest.raises(ValueError, match="mixture of heads"):
        read.apply(torch.zeros(1, 2, 16))


def test_without_a_head_apply_returns_the_capture_as_is():
    read = tlens_read("blocks.0.attn.hook_z", _with_tree())
    captured = torch.randn(1, 3, 32)
    assert read.apply(captured) is captured


def test_a_per_head_qk_norm_capture_is_flagged():
    model = _with_tree()
    model.arch.quirks.qk_norm = "per_head"
    assert tlens_read("blocks.0.attn.hook_q", model, head_index=0).per_head_capture
    model.arch.quirks.qk_norm = "flat"
    assert not tlens_read("blocks.0.attn.hook_q", model, head_index=0).per_head_capture


@pytest.mark.parametrize("hook", ["attn.hook_pattern", "attn.hook_attn_scores"])
def test_a_head_of_the_pattern_is_refused_because_axis_two_is_a_query_position(hook):
    with pytest.raises(UnmappedHook, match="query position"):
        tlens_read(f"blocks.0.{hook}", _with_tree(), head_index=0)


def test_a_head_of_a_residual_hook_is_refused():
    with pytest.raises(UnmappedHook, match="no head axis"):
        tlens_read("blocks.0.hook_resid_post", _with_tree(), head_index=0)


@pytest.mark.parametrize(("head", "match"), [(4, "out of range"), (-1, "non-negative")])
def test_a_head_out_of_range_is_refused(head, match):
    with pytest.raises(UnmappedHook, match=match):
        tlens_read("blocks.0.attn.hook_z", _with_tree(), head_index=head)


def test_a_head_needs_the_model():
    with pytest.raises(UnmappedHook, match="pass the loaded model"):
        tlens_read("blocks.0.attn.hook_z", head_index=0)


# --- hook_normalized -----------------------------------------------------------


def test_normalized_is_captured_from_the_norms_input_and_divided_by_its_rms():
    from tests.synthetic_families import eager_on_meta

    model = eager_on_meta("LlamaForCausalLM")
    read = tlens_read("blocks.3.ln2.hook_normalized", model)
    assert read.address == Address("resid_mid", 3)
    assert read.pre_gain_eps == model.config.rms_norm_eps
    x = torch.randn(2, 4, 16)
    assert torch.equal(read.apply(x), pre_gain_normalized(x, read.pre_gain_eps))
    assert tlens_read("blocks.3.ln1.hook_normalized", model).address == Address("resid_pre", 3)


def test_normalized_stays_refused_as_a_point():
    """The plan is a capture plus arithmetic; it must not leak back into "which point IS this"."""
    with pytest.raises(UnmappedHook, match="tensor inside a norm"):
        tlens_hook_to_point("blocks.3.ln2.hook_normalized")


def test_normalized_is_refused_on_a_block_with_no_pre_sublayer_norms():
    """OLMo-2: TL's ln1/ln2 are post-sublayer norms there; the residual's RMS gave cosine ~0."""
    from tests.synthetic_families import eager_on_meta

    with pytest.raises(UnmappedHook, match="no pre-sublayer norms"):
        tlens_read("blocks.3.ln1.hook_normalized", eager_on_meta("Olmo2ForCausalLM"))


def test_normalized_is_refused_on_a_layernorm_family():
    from tests.synthetic_families import eager_on_meta

    with pytest.raises(UnmappedHook, match="subtracts the mean"):
        tlens_read("blocks.3.ln1.hook_normalized", eager_on_meta("GPT2LMHeadModel"))


def test_normalized_needs_the_model_and_has_no_head():
    with pytest.raises(UnmappedHook, match="epsilon"):
        tlens_read("blocks.3.ln1.hook_normalized")
    with pytest.raises(UnmappedHook, match="no head axis"):
        tlens_read("blocks.3.ln1.hook_normalized", _with_tree(), head_index=0)


def test_everything_else_reads_as_tlens_hook_to_point_does():
    model = _quirks_only()
    for hook in ("blocks.5.hook_resid_post", "blocks.5.attn.hook_z", "blocks.5.mlp.hook_post", "unembed.hook_in"):
        read = tlens_read(hook, model)
        assert read.address == tlens_hook_to_point(hook, model)
        assert read.head_index is None and read.pre_gain_eps is None
