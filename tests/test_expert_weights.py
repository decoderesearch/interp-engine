"""Expert weights from the checkpoint: each format's decoder, how a layer's format is recognized, and gpt-oss.

The rebuild multiplies by whatever :mod:`interp_engine.vllm_capture.expert_weights` hands it, so a
decoder that swapped two nibbles, read a scale one block over, or concatenated gate and up the wrong
way round would give plausible activations of the wrong neurons. Each decoder is checked here against
an element-by-element reference written from the format's definition, and the detection against
small safetensors checkpoints laid out the way the real ones are (Inkling 2's ModelOpt NVFP4 and
MXFP8 stacks, gpt-oss's MXFP4 blocks, a DeepSeek/Qwen-style per-expert FP8 block layout).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from interp_engine.vllm_capture import expert_weights as ew

safetensors_torch = pytest.importorskip("safetensors.torch")

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _e2m1(nibble: int) -> float:
    return (-1.0 if nibble & 8 else 1.0) * E2M1[nibble & 7]


def _nibbles(byte: int) -> tuple[int, int]:
    """Low nibble first: element ``2j`` is the low half of byte ``j`` (NVFP4 and MXFP4 alike)."""
    return byte & 0xF, byte >> 4


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# --- decoders, against the format's definition -------------------------------------------------------


def test_nvfp4_is_two_e2m1_values_a_byte_times_the_block_scale_and_the_experts_outer_scale():
    pytest.importorskip("vllm")
    n, N, K = 2, 3, 32
    packed = torch.randint(0, 256, (n, N, K // 2), dtype=torch.uint8, generator=_gen(0))
    scale = (torch.rand(n, N, K // 16, generator=_gen(1)) * 4 + 0.25).to(torch.float8_e4m3fn)
    amax, denominator = torch.tensor([3.0, 5.0]), torch.tensor([7.0])
    want = torch.empty(n, N, K)
    for e in range(n):
        for r in range(N):
            for c in range(K):
                nib = _nibbles(int(packed[e, r, c // 2]))[c % 2]
                want[e, r, c] = _e2m1(nib) * float(scale[e, r, c // 16].float()) * float(amax[e] / denominator[0])
    got = ew._nvfp4(packed, scale, amax, denominator)
    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(got.float(), want, rtol=8e-3, atol=1e-6)


def test_mxfp8_is_e4m3_times_a_power_of_two_per_32():
    n, N, K = 2, 3, 64
    values = torch.randn(n, N, K, generator=_gen(2)).to(torch.float8_e4m3fn)
    exponent = torch.randint(120, 135, (n, N, K // 32), dtype=torch.uint8, generator=_gen(3))
    want = values.float() * torch.exp2(exponent.float() - 127).repeat_interleave(32, -1)
    torch.testing.assert_close(ew._mxfp8(values, exponent).float(), want, rtol=8e-3, atol=0)


def test_mxfp4_is_gpt_oss_blocks_in_row_major_order():
    pytest.importorskip("transformers")
    n, N, G = 2, 3, 2
    blocks = torch.randint(0, 256, (n, N, G, 16), dtype=torch.uint8, generator=_gen(4))
    exponent = torch.randint(124, 131, (n, N, G), dtype=torch.uint8, generator=_gen(5))
    want = torch.empty(n, N, G * 32)
    for e in range(n):
        for r in range(N):
            for g in range(G):
                for j in range(16):
                    lo, hi = _nibbles(int(blocks[e, r, g, j]))
                    s = 2.0 ** (int(exponent[e, r, g]) - 127)
                    want[e, r, g * 32 + 2 * j] = _e2m1(lo) * s
                    want[e, r, g * 32 + 2 * j + 1] = _e2m1(hi) * s
    got = ew._mxfp4(blocks, exponent)
    assert got.shape == (n, N, G * 32)
    torch.testing.assert_close(got.float(), want, rtol=0, atol=0)


def test_fp8_block_scales_each_tile_including_a_ragged_last_one():
    pytest.importorskip("transformers")
    n, N, K, block = 2, 6, 12, (4, 8)  # 6 rows / 12 cols: the last row and column tiles are partial
    values = torch.randn(n, N, K, generator=_gen(6)).to(torch.float8_e4m3fn)
    scale_inv = torch.rand(n, 2, 2, generator=_gen(7)) + 0.5
    want = torch.empty(n, N, K)
    for e in range(n):
        for r in range(N):
            for c in range(K):
                want[e, r, c] = float(values[e, r, c].float()) * float(scale_inv[e, r // 4, c // 8])
    torch.testing.assert_close(ew._fp8_block(values, scale_inv, block).float(), want, rtol=8e-3, atol=0)


# --- the integer formats: a packer written from each format's definition, and the element-wise value --


def _int32(words: torch.Tensor) -> torch.Tensor:
    """Unsigned 32-bit words held in int64, as the int32 a checkpoint stores."""
    words = words & 0xFFFFFFFF
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)


def _pack_rows(values: torch.Tensor, order: tuple[int, ...] = tuple(range(8))) -> torch.Tensor:
    """``[R, C]`` 4-bit values -> ``[R, C / 8]`` words along C; value ``c`` of a group of eight goes to
    nibble ``order[c]``."""
    rows, cols = values.shape
    words = torch.zeros(rows, cols // 8, dtype=torch.int64)
    for c in range(cols):
        words[:, c // 8] |= values[:, c].long() << (4 * order[c % 8])
    return _int32(words)


def _grouped(q, zero, scale, g):
    """``[N, K]``: ``(q[n, k] - zero[n, g[k]]) * scale[n, g[k]]``, one element at a time."""
    rows, cols = q.shape
    want = torch.empty(rows, cols)
    for r in range(rows):
        for c in range(cols):
            z = 0.0 if zero is None else float(zero[r, g[c]])
            want[r, c] = (float(q[r, c]) - z) * float(scale[r, g[c]])
    return want


def test_gptq_packs_k_in_words_and_stores_each_zero_point_minus_one_with_act_order():
    N, K, G = 16, 32, 4
    q = torch.randint(0, 16, (N, K), generator=_gen(50))
    zero = torch.randint(1, 16, (N, G), generator=_gen(51))
    scale = torch.rand(N, G, generator=_gen(52)) + 0.1
    g_idx = torch.randperm(K, generator=_gen(53)) % G  # act order: columns in no particular group order
    qweight = _pack_rows(q).T.contiguous()  # [K / 8, N]: K packed, eight rows of K to a word
    qzeros = _pack_rows((zero - 1).T.contiguous())  # [G, N / 8]
    got = ew._gptq(qweight[None], qzeros[None], scale.T.contiguous()[None].half(), g_idx[None])
    torch.testing.assert_close(got[0].float(), _grouped(q, zero, scale.half().float(), g_idx), rtol=1e-6, atol=1e-6)
    v2 = ew._gptq(qweight[None], _pack_rows(zero.T.contiguous())[None], scale.T.contiguous()[None], None, zero_offset=0)
    torch.testing.assert_close(v2[0], _grouped(q, zero, scale, torch.arange(K) // (K // G)), rtol=1e-6, atol=1e-6)


def test_awq_packs_n_in_its_interleaved_order():
    N, K, G = 16, 32, 2
    q = torch.randint(0, 16, (N, K), generator=_gen(54))
    zero = torch.randint(0, 16, (N, G), generator=_gen(55))
    scale = torch.rand(N, G, generator=_gen(56)) + 0.1
    awq = (0, 2, 4, 6, 1, 3, 5, 7)  # AutoAWQ puts column awq[i] in nibble i
    to_nibble = tuple(awq.index(c) for c in range(8))
    qweight = _pack_rows(q.T.contiguous(), to_nibble)  # [K, N / 8]
    qzeros = _pack_rows(zero.T.contiguous(), to_nibble)  # [G, N / 8]
    got = ew._awq(qweight[None], qzeros[None], scale.T.contiguous()[None])
    torch.testing.assert_close(got[0], _grouped(q, zero, scale, torch.arange(K) // (K // G)), rtol=1e-6, atol=1e-6)


def test_compressed_tensors_pack_quantized_with_zero_points_and_group_act_order():
    pytest.importorskip("compressed_tensors")
    from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32

    N, K, G = 16, 64, 4
    q = torch.randint(-8, 8, (N, K), generator=_gen(57), dtype=torch.int8)
    zero = torch.randint(-8, 8, (N, G), generator=_gen(58), dtype=torch.int8)
    scale = torch.rand(N, G, generator=_gen(59)) + 0.1
    g_idx = torch.randperm(K, generator=_gen(60)) % G
    packed, zp = pack_to_int32(q, 4), pack_to_int32(zero, 4, packed_dim=0)
    asym = ew._int_packed(packed[None], scale[None], zp[None], g_idx[None], bits=4, symmetric=False)
    torch.testing.assert_close(asym[0], _grouped(q, zero, scale, g_idx), rtol=1e-6, atol=1e-6)
    sym = ew._int_packed(packed[None], scale[None], bits=4)
    torch.testing.assert_close(sym[0], _grouped(q, None, scale, torch.arange(K) // (K // G)), rtol=1e-6, atol=1e-6)
    channel = ew._int_packed(packed[None], scale[None, :, :1], bits=4)
    torch.testing.assert_close(channel[0], q.float() * scale[:, :1], rtol=1e-6, atol=1e-6)


def test_scaled_fp8_and_int8_take_a_tensor_channel_or_tile_scale():
    n, N, K = 2, 6, 12
    fp8 = torch.randn(n, N, K, generator=_gen(61)).to(torch.float8_e4m3fn)
    int8 = torch.randint(-128, 128, (n, N, K), generator=_gen(62), dtype=torch.int8)
    tensor, channel = torch.tensor([0.5, 2.0]), torch.rand(n, N, 1, generator=_gen(63)) + 0.5
    tile = torch.rand(n, 2, 3, generator=_gen(64)) + 0.5  # 4 x 4 tiles over 6 x 12: the last row of tiles is partial
    torch.testing.assert_close(ew._scaled(fp8, tensor), fp8.float() * tensor.view(n, 1, 1))
    torch.testing.assert_close(ew._scaled(int8, channel), int8.float() * channel)
    want = torch.empty(n, N, K)
    for e in range(n):
        for r in range(N):
            for c in range(K):
                want[e, r, c] = float(fp8[e, r, c].float()) * float(tile[e, r // 4, c // 4])
    torch.testing.assert_close(ew._scaled(fp8, tile, (4, 4)), want)


def test_per_expert_nvfp4_multiplies_by_modelopts_second_scale_and_divides_by_compressed_tensors_global():
    pytest.importorskip("vllm")
    n, N, K = 2, 3, 32
    packed = torch.randint(0, 256, (n, N, K // 2), dtype=torch.uint8, generator=_gen(65))
    scale = (torch.rand(n, N, K // 16, generator=_gen(66)) * 4 + 0.25).to(torch.float8_e4m3fn)
    second = torch.tensor([0.25, 4.0])
    want = torch.empty(n, N, K)
    for e in range(n):
        for r in range(N):
            for c in range(K):
                want[e, r, c] = _e2m1(_nibbles(int(packed[e, r, c // 2]))[c % 2]) * float(scale[e, r, c // 16].float())
    torch.testing.assert_close(
        ew._nvfp4_modelopt(packed, scale, second).float(), want * second.view(n, 1, 1), rtol=8e-3, atol=1e-6
    )
    torch.testing.assert_close(
        ew._nvfp4_ct(packed, scale, 1 / second).float(), want * second.view(n, 1, 1), rtol=8e-3, atol=1e-6
    )


# --- recognizing a layer's format in a checkpoint ----------------------------------------------------


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    """Write ``tensors`` (and a config) as a two-shard safetensors checkpoint and point the reader at it."""

    def write(tensors: dict[str, torch.Tensor], config: dict | None = None):
        names = sorted(tensors)
        shards = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
        weight_map = {}
        for file, group in shards.items():
            safetensors_torch.save_file({k: tensors[k].contiguous() for k in group}, str(tmp_path / file))
            weight_map.update(dict.fromkeys(group, file))
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
        (tmp_path / "config.json").write_text(json.dumps(config or {}))
        monkeypatch.setattr(ew, "_CHECKPOINT", {"model": str(tmp_path)})
        return tmp_path

    return write


def _block(name: str = "model.layers.1.mlp.experts") -> SimpleNamespace:
    block = SimpleNamespace()
    block.__dict__["_ie_module_name"] = name
    return block


def _decode(packed: ew._Packed, expert: int) -> torch.Tensor:
    return packed.decode(expert, torch.device("cpu"))[0]


def test_inkling_layers_are_recognized_as_nvfp4_and_mxfp8_and_decode_per_expert(checkpoint):
    pytest.importorskip("vllm")
    E, I, H = 3, 32, 64  # noqa: E741
    t = {}
    p = "model.llm.layers.{}.mlp.experts."
    for proj, rows, cols in (("w13", 2 * I, H), ("w2", H, I)):
        t[p.format(1) + f"{proj}_weight"] = torch.randint(
            0, 256, (E, rows, cols // 2), dtype=torch.uint8, generator=_gen(8)
        )
        t[p.format(1) + f"{proj}_weight_scale"] = torch.full((E, rows, cols // 16), 0.5).to(torch.float8_e4m3fn)
        t[p.format(1) + f"{proj}_weight_amax"] = torch.tensor([1.0, 2.0, 3.0])
        t[p.format(1) + f"{proj}_weight_outer_scale_denominator"] = torch.tensor([4.0])
        t[p.format(2) + f"{proj}_weight"] = torch.randn(E, rows, cols, generator=_gen(9)).to(torch.float8_e4m3fn)
        t[p.format(2) + f"{proj}_weight_scale"] = torch.full((E, rows, cols // 32), 127, dtype=torch.uint8)
    t["model.visual.backbone.layers.1.mlp.c_fc.weight"] = torch.zeros(2, 2)  # another stack's layer 1
    checkpoint(t)

    nv = _block("model.llm.layers.1.mlp")
    assert ew.checkpoint_format(nv) == "nvfp4"
    w = ew.from_checkpoint(nv, torch.device("cpu"))
    assert (w.n_experts, w.d_expert, w.d_model) == (E, I, H) and w.quantized
    want = ew._nvfp4(
        *(t[p.format(1) + f"w13_weight{s}"][2:3] for s in ("", "_scale", "_amax")),
        t[p.format(1) + "w13_weight_outer_scale_denominator"],
    )
    torch.testing.assert_close(w.w13(2), want[0])

    mx = _block("model.llm.layers.2.mlp")
    assert ew.checkpoint_format(mx) == "mxfp8"
    w = ew.from_checkpoint(mx, torch.device("cpu"))
    torch.testing.assert_close(w.w2(1).float(), t[p.format(2) + "w2_weight"][1].float(), rtol=0, atol=0)
    bank = w.w13_bank(torch.tensor([0, 2]))
    torch.testing.assert_close(bank[1], w.w13(2))


def test_gpt_oss_layers_are_mxfp4_with_their_biases(checkpoint):
    pytest.importorskip("transformers")
    E, I, H = 4, 32, 64  # noqa: E741
    p = "model.layers.1.mlp.experts."
    t = {
        p + "gate_up_proj_blocks": torch.randint(
            0, 256, (E, 2 * I, H // 32, 16), dtype=torch.uint8, generator=_gen(10)
        ),
        p + "gate_up_proj_scales": torch.full((E, 2 * I, H // 32), 127, dtype=torch.uint8),
        p + "gate_up_proj_bias": torch.randn(E, 2 * I, generator=_gen(11)).bfloat16(),
        p + "down_proj_blocks": torch.randint(0, 256, (E, H, I // 32, 16), dtype=torch.uint8, generator=_gen(12)),
        p + "down_proj_scales": torch.full((E, H, I // 32), 126, dtype=torch.uint8),
        p + "down_proj_bias": torch.randn(E, H, generator=_gen(13)).bfloat16(),
        "model.layers.1.mlp.router.weight": torch.zeros(E, H),
    }
    checkpoint(t)
    block = _block()
    assert ew.checkpoint_format(block) == "mxfp4"
    w = ew.from_checkpoint(block, torch.device("cpu"))
    assert (w.n_experts, w.d_expert, w.d_model) == (E, I, H)
    torch.testing.assert_close(
        w.w13(3), ew._mxfp4(t[p + "gate_up_proj_blocks"][3:4], t[p + "gate_up_proj_scales"][3:4])[0]
    )
    torch.testing.assert_close(w.b13, t[p + "gate_up_proj_bias"])
    torch.testing.assert_close(w.b2, t[p + "down_proj_bias"])


def test_per_expert_fp8_block_concatenates_gate_then_up(checkpoint):
    pytest.importorskip("transformers")
    E, I, H = 3, 8, 16  # noqa: E741
    p = "model.layers.1.mlp.experts."
    t = {}
    for e in range(E):
        for proj, rows, cols in (("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I)):
            t[f"{p}{e}.{proj}.weight"] = torch.randn(rows, cols, generator=_gen(20 + e)).to(torch.float8_e4m3fn)
            t[f"{p}{e}.{proj}.weight_scale_inv"] = torch.rand(rows // 4, cols // 4, generator=_gen(30 + e)) + 0.5
    checkpoint(t, {"quantization_config": {"quant_method": "fp8", "weight_block_size": [4, 4]}})
    block = _block()
    assert ew.checkpoint_format(block) == "fp8_block"
    w = ew.from_checkpoint(block, torch.device("cpu"))
    assert (w.n_experts, w.d_expert, w.d_model) == (E, I, H)

    def one(name: str) -> torch.Tensor:
        return ew._fp8_block(t[name + ".weight"][None], t[name + ".weight_scale_inv"][None], (4, 4))[0]

    torch.testing.assert_close(w.w13(2), torch.cat([one(f"{p}2.gate_proj"), one(f"{p}2.up_proj")]))
    torch.testing.assert_close(w.w2(1), one(f"{p}1.down_proj"))


def test_unquantized_per_expert_tensors_are_read_whole_for_a_sharded_block(checkpoint):
    """Under tensor or expert parallel a bf16 block holds a shard; the reader takes every expert from the file."""
    E, I, H = 3, 8, 16  # noqa: E741
    p = "model.layers.1.mlp.experts."
    t = {}
    for e in range(E):
        for proj, rows, cols in (("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I)):
            t[f"{p}{e}.{proj}.weight"] = torch.randn(rows, cols, generator=_gen(40 + e)).to(torch.bfloat16)
    checkpoint(t)
    block = _block()
    assert ew.checkpoint_format(block) == "dense"
    w = ew.from_checkpoint(block, torch.device("cpu"))
    assert (w.n_experts, w.d_expert, w.d_model) == (E, I, H)
    torch.testing.assert_close(
        w.w13(2).float(), torch.cat([t[f"{p}2.gate_proj.weight"], t[f"{p}2.up_proj.weight"]]).float()
    )
    torch.testing.assert_close(w.w2(1).float(), t[f"{p}1.down_proj.weight"].float())


def test_qweight_experts_are_gptq_or_awq_as_the_config_says(checkpoint):
    E, I, H, G = 2, 16, 32, 2  # noqa: E741
    p = "model.layers.1.mlp.experts."
    t, want = {}, {}
    for e in range(E):
        for proj, rows, cols in (("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I)):
            q = torch.randint(0, 16, (rows, cols), generator=_gen(70 + e))
            zero = torch.full((rows, G), 8)
            scale = torch.rand(rows, G, generator=_gen(80 + e)) + 0.1
            t[f"{p}{e}.{proj}.qweight"] = _pack_rows(q).T.contiguous()
            t[f"{p}{e}.{proj}.qzeros"] = _pack_rows((zero - 1).T.contiguous())
            t[f"{p}{e}.{proj}.scales"] = scale.T.contiguous().half()
            want[f"{e}.{proj}"] = _grouped(q, zero, scale.half().float(), torch.arange(cols) // (cols // G))
    checkpoint(t, {"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 16}})
    block = _block()
    assert ew.checkpoint_format(block) == "gptq"
    w = ew.from_checkpoint(block, torch.device("cpu"))
    assert (w.n_experts, w.d_expert, w.d_model) == (E, I, H)
    torch.testing.assert_close(
        w.w13(1).float(), torch.cat([want["1.gate_proj"], want["1.up_proj"]]), rtol=8e-3, atol=1e-3
    )
    torch.testing.assert_close(w.w2(0).float(), want["0.down_proj"], rtol=8e-3, atol=1e-3)

    checkpoint(t, {"quantization_config": {"quant_method": "awq", "bits": 4}})
    assert ew.checkpoint_format(_block()) == "awq"
    # AutoRound names its packing: GPTQ's (the default) or AWQ's, both read by those decoders.
    for packing, fmt in ((None, "gptq"), ("auto_round:auto_awq", "awq"), ("auto_round:auto_gptq", "gptq")):
        checkpoint(t, {"quantization_config": {"quant_method": "auto-round", "bits": 4, "packing_format": packing}})
        assert ew.checkpoint_format(_block()) == fmt
    w = ew.from_checkpoint(_block(), torch.device("cpu"))
    assert w._w13.settings == {"bits": 4, "zero_offset": 1}  # auto_round:auto_gptq is GPTQ v1
    torch.testing.assert_close(w.w2(0).float(), want["0.down_proj"], rtol=8e-3, atol=1e-3)
    checkpoint(t, {"quantization_config": {"quant_method": "auto-round", "packing_format": "auto_round:gptq"}})
    with pytest.raises(NotImplementedError, match="auto_round:gptq"):
        ew.checkpoint_format(_block())


def test_gptq_reads_each_projections_width_from_its_shapes_not_the_config(checkpoint):
    """A mixed-precision export (AutoRound's ``int4-mixed``, GPTQModel's ``dynamic``) keeps the global ``bits``
    in the config and overrides it per layer; the packed shapes say what this layer is."""
    E, I, H, G = 2, 16, 32, 2  # noqa: E741
    p = "model.layers.1.mlp.experts."
    t, want = {}, {}
    for e in range(E):
        for proj, rows, cols in (("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I)):
            q = torch.randint(0, 256, (rows, cols), generator=_gen(170 + e))
            scale = torch.rand(rows, G, generator=_gen(180 + e)) + 0.1
            words = torch.zeros(cols // 4, rows, dtype=torch.int64)  # 8-bit: four values of K to a word
            for c in range(cols):
                words[c // 4] |= q[:, c].long() << (8 * (c % 4))
            zeros = torch.zeros(G, rows // 4, dtype=torch.int64)
            for r in range(rows):
                zeros[:, r // 4] |= 127 << (8 * (r % 4))  # 128, stored minus one
            t[f"{p}{e}.{proj}.qweight"], t[f"{p}{e}.{proj}.qzeros"] = _int32(words), _int32(zeros)
            t[f"{p}{e}.{proj}.scales"] = scale.T.contiguous()
            want[f"{e}.{proj}"] = _grouped(q, torch.full((rows, G), 128), scale, torch.arange(cols) // (cols // G))
    checkpoint(t, {"quantization_config": {"quant_method": "auto-round", "bits": 4, "group_size": 16}})
    w = ew.from_checkpoint(_block(), torch.device("cpu"))
    assert (w.n_experts, w.d_expert, w.d_model) == (E, I, H)
    assert w._w13.settings["bits"] == w._w2.settings["bits"] == 8
    torch.testing.assert_close(
        w.w13(1).float(), torch.cat([want["1.gate_proj"], want["1.up_proj"]]), rtol=8e-3, atol=1e-2
    )
    torch.testing.assert_close(w.w2(0).float(), want["0.down_proj"], rtol=8e-3, atol=1e-2)


def test_compressed_tensors_experts_read_their_bits_and_symmetry_from_the_config(checkpoint):
    pytest.importorskip("compressed_tensors")
    from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32

    E, I, H, G = 2, 16, 64, 2  # noqa: E741
    p = "model.layers.1.mlp.experts."
    t, want = {}, {}
    for e in range(E):
        for proj, rows, cols in (("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I)):
            q = torch.randint(-8, 8, (rows, cols), generator=_gen(90 + e), dtype=torch.int8)
            scale = torch.rand(rows, G, generator=_gen(95 + e)) + 0.1
            t[f"{p}{e}.{proj}.weight_packed"] = pack_to_int32(q, 4)
            t[f"{p}{e}.{proj}.weight_scale"] = scale.bfloat16()
            t[f"{p}{e}.{proj}.weight_shape"] = torch.tensor([rows, cols])
            want[f"{e}.{proj}"] = _grouped(q, None, scale.bfloat16().float(), torch.arange(cols) // (cols // G))
    group = {"weights": {"num_bits": 4, "symmetric": True, "strategy": "group", "group_size": H // G}}
    checkpoint(t, {"quantization_config": {"quant_method": "compressed-tensors", "config_groups": {"group_0": group}}})
    block = _block()
    assert ew.checkpoint_format(block) == "int_packed"
    w = ew.from_checkpoint(block, torch.device("cpu"))
    assert (w.n_experts, w.d_expert, w.d_model) == (E, I, H)
    torch.testing.assert_close(
        w.w13(0).float(), torch.cat([want["0.gate_proj"], want["0.up_proj"]]), rtol=8e-3, atol=1e-3
    )
    torch.testing.assert_close(w.w2(1).float(), want["1.down_proj"], rtol=8e-3, atol=1e-3)


def test_an_unknown_format_is_refused_naming_what_the_layer_carries(checkpoint):
    p = "model.layers.1.mlp.experts."
    checkpoint(
        {p + "0.gate_proj.qweight": torch.zeros(2, 2, dtype=torch.int32), p + "0.gate_proj.scales": torch.zeros(2)}
    )
    with pytest.raises(NotImplementedError, match=r"no decoder.*qweight"):
        ew.checkpoint_format(_block())


# --- bitsandbytes, HQQ, and MX stored per expert --------------------------------------------------

#: bitsandbytes' NF4 codebook, as ``create_normal_map`` builds it and a checkpoint's ``quant_map`` stores it.
NF4 = (
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
    0.7229568362236023, 1.0,
)  # fmt: skip


def _blob(state: dict) -> torch.Tensor:
    """A dict as bitsandbytes saves the non-tensor part of a ``QuantState``: its JSON, one byte per uint8."""
    return torch.tensor(list(json.dumps(state).encode()), dtype=torch.uint8)


def _bnb4_layer(rows: int, cols: int, seed: int, double: bool) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """One NF4 linear as transformers saves it, written from the format's definition, and its value."""
    blocksize, nested_blocksize = 64, 4
    numel = rows * cols
    codes = torch.randint(0, 16, (numel,), generator=_gen(seed))
    blocks = -(-numel // blocksize)
    absmax = torch.rand(blocks, generator=_gen(seed + 1)) + 0.5
    packed = torch.zeros(-(-numel // 2), dtype=torch.int64)
    for i in range(numel):  # element 2j in the high nibble of byte j
        packed[i // 2] |= int(codes[i]) << (4 if i % 2 == 0 else 0)
    state = {"quant_type": "nf4", "blocksize": blocksize, "dtype": "bfloat16", "shape": [rows, cols]}
    t = {"weight": packed.to(torch.uint8).reshape(-1, 1), "weight.quant_map": torch.tensor(NF4)}
    scale = absmax
    if double:
        # The absmax itself as uint8 codes into a 256-entry map, times a scale per four blocks, plus an offset.
        nested_map = torch.linspace(-1, 1, 256)
        absmax_codes = torch.randint(0, 256, (blocks,), generator=_gen(seed + 2), dtype=torch.uint8)
        nested = torch.rand(-(-blocks // nested_blocksize), generator=_gen(seed + 3)) + 0.5
        offset = 0.75
        scale = torch.tensor(
            [
                float(nested_map[int(absmax_codes[b])]) * float(nested[b // nested_blocksize]) + offset
                for b in range(blocks)
            ]
        )
        t.update({"weight.absmax": absmax_codes, "weight.nested_absmax": nested, "weight.nested_quant_map": nested_map})
        state.update(nested_blocksize=nested_blocksize, nested_dtype="float32", nested_offset=offset)
    else:
        t["weight.absmax"] = absmax
    t["weight.quant_state.bitsandbytes__nf4"] = _blob(state)
    want = torch.tensor([NF4[int(codes[i])] * float(scale[i // blocksize]) for i in range(numel)]).reshape(rows, cols)
    return t, want


@pytest.mark.parametrize("double", [False, True], ids=["single", "double_quant"])
def test_bitsandbytes_4bit_experts_are_codebook_entries_times_their_blocks_absmax(checkpoint, double):
    """Qwen1.5-MoE and Mixtral 4-bit uploads store each expert's projection this way (``weight`` packed
    ``[numel / 2, 1]``, ``weight.absmax``, ``weight.quant_map``, the shape in ``weight.quant_state.*``). The
    shapes (20 x 24, 24 x 10) leave the last absmax block and the last nested block partial."""
    E, I, H = 2, 10, 24  # noqa: E741
    p = "model.layers.1.mlp.experts."
    t, want = {}, {}
    for e in range(E):
        for j, (proj, rows, cols) in enumerate((("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I))):
            layer, want[f"{e}.{proj}"] = _bnb4_layer(rows, cols, 200 + 10 * e + 3 * j, double)
            t.update({f"{p}{e}.{proj}.{k}": v for k, v in layer.items()})
    checkpoint(t, {"quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": True}})
    block = _block()
    assert ew.checkpoint_format(block) == "bnb4"
    w = ew.from_checkpoint(block, torch.device("cpu"))
    assert (w.n_experts, w.d_expert, w.d_model) == (E, I, H)
    torch.testing.assert_close(w.w13(1).float(), torch.cat([want["1.gate_proj"], want["1.up_proj"]]), rtol=8e-3, atol=0)
    torch.testing.assert_close(w.w2(0).float(), want["0.down_proj"], rtol=8e-3, atol=0)


def test_bitsandbytes_4bit_matches_the_library_when_it_is_installed():
    """The library's own quantizer and dequantizer, NF4 and FP4, with and without double quantization."""
    bnb = pytest.importorskip("bitsandbytes.functional")
    for quant_type in ("nf4", "fp4"):
        for double in (False, True):
            weight = torch.randn(48, 80, generator=_gen(230))
            packed, state = bnb.quantize_4bit(weight, blocksize=64, quant_type=quant_type, compress_statistics=double)
            raw = {"weight": packed, **{f"weight.{k}": v for k, v in state.as_dict(packed=True).items()}}
            args, settings = ew._expert_args("bnb4", raw)
            got = ew._bnb4(**{k: v[None] for k, v in args.items()}, **settings)[0]
            torch.testing.assert_close(got, bnb.dequantize_4bit(packed, state).float(), rtol=0, atol=0)


def test_bitsandbytes_int8_experts_are_scaled_by_their_rows_absmax(checkpoint):
    E, I, H = 2, 8, 16  # noqa: E741
    p = "model.layers.1.mlp.experts."
    t = {}
    for e in range(E):
        for proj, rows, cols in (("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I)):
            t[f"{p}{e}.{proj}.weight"] = torch.randint(
                -127, 128, (rows, cols), generator=_gen(240 + e), dtype=torch.int8
            )
            t[f"{p}{e}.{proj}.SCB"] = torch.rand(rows, generator=_gen(250 + e)) + 0.5
            t[f"{p}{e}.{proj}.weight_format"] = torch.tensor(0, dtype=torch.uint8)  # "row"
    checkpoint(t, {"quantization_config": {"quant_method": "bitsandbytes", "load_in_8bit": True}})
    block = _block()
    assert ew.checkpoint_format(block) == "bnb8"
    w = ew.from_checkpoint(block, torch.device("cpu"))

    def value(name: str) -> torch.Tensor:
        return t[name + ".weight"].float() * t[name + ".SCB"][:, None] / 127

    torch.testing.assert_close(
        w.w13(1).float(), torch.cat([value(f"{p}1.gate_proj"), value(f"{p}1.up_proj")]), rtol=8e-3, atol=0
    )
    torch.testing.assert_close(w.w2(0).float(), value(f"{p}0.down_proj"), rtol=8e-3, atol=0)


def _hqq_encode(value: object) -> torch.Tensor:
    """hqq's ``encode_safetensor_type``: how a quantized linear's metadata goes into a safetensors file."""
    if isinstance(value, str):
        return torch.tensor([ord(c) for c in value], dtype=torch.uint8)
    if isinstance(value, bool):
        return torch.tensor(int(value), dtype=torch.uint8)
    if isinstance(value, int):
        return torch.tensor(value, dtype=torch.int32)
    return torch.tensor(value)


def _hqq_layer(rows: int, cols: int, seed: int, nbits: int, axis: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """One HQQ linear as transformers saves it, from hqq's definition: the matrix as groups of 8 (a row per
    group on axis 1, a column per group on axis 0), ``(q - zero) * scale``, then the rows of ``q`` split in
    ``k`` equal slices packed into one word, slice ``i`` in the ``i``-th highest field (3-bit: ten fields of
    an int32, the rows zero-padded to a multiple of ten)."""
    group = 8
    shape = (rows, cols)
    gshape = (rows * cols // group, group) if axis == 1 else (group, rows * cols // group)
    q = torch.randint(0, 2**nbits, gshape, generator=_gen(seed))
    sshape = (gshape[0], 1) if axis == 1 else (1, gshape[1])
    scale = torch.rand(sshape, generator=_gen(seed + 1)) + 0.1
    zero = torch.rand(sshape, generator=_gen(seed + 2)) * 2**nbits
    if nbits == 3:
        padded = torch.zeros(-(-gshape[0] // 10) * 10, gshape[1], dtype=torch.int64)
        padded[: gshape[0]] = q
        step = padded.shape[0] // 10
        packed = sum(padded[i * step : (i + 1) * step] << (27 - 3 * i) for i in range(10)).to(torch.int32)
        packing = "3bit_32"
    else:
        k = 8 // nbits
        step = gshape[0] // k
        packed = sum(q[i * step : (i + 1) * step] << (8 - nbits * (i + 1)) for i in range(k)).to(torch.uint8)
        packing = f"{nbits}bit_u8"
    meta = {"nbits": nbits, "group_size": group, "axis": axis, "packing": packing, "view_as_float": False}
    t = {"W_q": packed, "scale": scale.half(), "zero": zero.half(), "shape": torch.tensor(shape)}
    t.update({k: _hqq_encode(v) for k, v in meta.items()})
    want = ((q.float() - zero.half().float()) * scale.half().float()).reshape(shape)
    return t, want


@pytest.mark.parametrize(("nbits", "axis"), [(4, 1), (4, 0), (3, 1), (2, 0), (8, 1)])
def test_hqq_experts_unpack_their_row_slices_and_apply_zero_and_scale_per_group(checkpoint, nbits, axis):
    E, I, H = 2, 8, 48  # noqa: E741  (3-bit, axis 1: 48 groups of 8, padded to 50 rows)
    p = "model.layers.1.mlp.experts."
    t, want = {}, {}
    for e in range(E):
        for j, (proj, rows, cols) in enumerate((("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I))):
            layer, want[f"{e}.{proj}"] = _hqq_layer(rows, cols, 300 + 10 * e + 3 * j, nbits, axis)
            t.update({f"{p}{e}.{proj}.{k}": v for k, v in layer.items()})
    checkpoint(t, {"quantization_config": {"quant_method": "hqq"}})
    block = _block()
    assert ew.checkpoint_format(block) == "hqq"
    w = ew.from_checkpoint(block, torch.device("cpu"))
    assert (w.n_experts, w.d_expert, w.d_model) == (E, I, H)
    torch.testing.assert_close(
        w.w13(1).float(), torch.cat([want["1.gate_proj"], want["1.up_proj"]]), rtol=8e-3, atol=1e-2
    )
    torch.testing.assert_close(w.w2(0).float(), want["0.down_proj"], rtol=8e-3, atol=1e-2)


def test_hqq_matches_the_library_when_it_is_installed():
    """hqq's own quantizer and ``dequantize``, every packing, both axes, and ``view_as_float``."""
    hqq = pytest.importorskip("hqq.core.quantize")
    for nbits in (8, 4, 3, 2, 1):
        for axis in (1, 0):
            for as_float in (False, True):
                linear = torch.nn.Linear(128, 96, bias=False)
                cfg = hqq.BaseQuantizeConfig(nbits=nbits, group_size=64, axis=axis, view_as_float=as_float)
                layer = hqq.HQQLinear(linear, cfg, compute_dtype=torch.float32, device="cpu")
                raw = {k: v for k, v in layer.state_dict().items() if isinstance(v, torch.Tensor)}
                args, settings = ew._expert_args("hqq", raw)
                got = ew._hqq(**{k: v[None] for k, v in args.items()}, **settings)[0]
                torch.testing.assert_close(got, layer.dequantize().float(), rtol=0, atol=0)


def test_per_expert_mx_formats_are_told_from_scaled_and_int_packed_by_their_uint8_scale(checkpoint):
    """compressed-tensors' MXFP8 / MXFP4 (AutoRound's MX exports among them) save ``weight`` + ``weight_scale``
    and ``weight_packed`` + ``weight_scale`` -- the names an FP8 channel scale and an int4 pack use. The
    scale's dtype (uint8 e8m0) is the difference, and reading one as the other is a plausible wrong matrix.
    The reference is compressed-tensors' own unpacking."""
    pytest.importorskip("transformers")
    ct = pytest.importorskip("compressed_tensors.compressors.nvfp4.helpers")
    from compressed_tensors.compressors.mx_utils import decompress_mx_scale

    E, I, H = 2, 32, 64  # noqa: E741
    p = "model.layers.1.mlp.experts."
    t8, t4, want8, want4 = {}, {}, {}, {}
    for e in range(E):
        for proj, rows, cols in (("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I)):
            name = f"{p}{e}.{proj}"
            scale = torch.randint(120, 132, (rows, cols // 32), generator=_gen(400 + e), dtype=torch.uint8)
            per_col = decompress_mx_scale(scale).float().repeat_interleave(32, -1)
            values = torch.randn(rows, cols, generator=_gen(410 + e)).to(torch.float8_e4m3fn)
            t8[name + ".weight"], t8[name + ".weight_scale"] = values, scale
            want8[f"{e}.{proj}"] = values.float() * per_col
            packed = torch.randint(0, 256, (rows, cols // 2), generator=_gen(420 + e), dtype=torch.uint8)
            t4[name + ".weight_packed"], t4[name + ".weight_scale"] = packed, scale
            want4[f"{e}.{proj}"] = ct.unpack_fp4_from_uint8(packed, rows, cols, torch.float32) * per_col
    for t, want, fmt in ((t8, want8, "mxfp8_ct"), (t4, want4, "mxfp4_ct")):
        checkpoint(t, {"quantization_config": {"quant_method": "compressed-tensors"}})
        block = _block()
        assert ew.checkpoint_format(block) == fmt
        w = ew.from_checkpoint(block, torch.device("cpu"))
        assert (w.n_experts, w.d_expert, w.d_model) == (E, I, H)
        torch.testing.assert_close(w.w13(1).float(), torch.cat([want["1.gate_proj"], want["1.up_proj"]]))
        torch.testing.assert_close(w.w2(0).float(), want["0.down_proj"])


def test_a_gguf_checkpoint_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(ew, "_CHECKPOINT", {"model": "/models/qwen3-30b-a3b-Q4_K_M.gguf"})
    with pytest.raises(NotImplementedError, match="GGUF"):
        ew.checkpoint_format(_block())


# --- gpt-oss's activation, and its experts on the eager backend --------------------------------------


def test_the_swigluoai_activation_is_vllms():
    vllm_activation = pytest.importorskip("vllm.model_executor.layers.activation")
    from interp_engine.vllm_capture.moe_experts import _swigluoai

    x = torch.randn(5, 16, generator=_gen(40)) * 6  # wide enough to reach both clamps
    ref = vllm_activation.SwigluOAIAndMul.forward_native(SimpleNamespace(alpha=1.702, limit=7.0), x)
    torch.testing.assert_close(_swigluoai(x), ref)


def test_gpt_oss_expert_act_on_eager_recombines_to_the_blocks_output():
    """gpt-oss's experts are transposed (``[E, d_model, 2 * d_expert]``), biased, and interleave gate and up.

    Pushing the captured activations back through each slot's down projection, its bias and the routing
    weight must give what the block returned -- which fails on any of the three read the wrong way."""
    pytest.importorskip("transformers")
    from synthetic_families import shrunk_gpt_oss

    from interp_engine import capture

    model = shrunk_gpt_oss()
    for p in model.hf_model.parameters():
        torch.nn.init.normal_(p, std=0.2)
    tokens = torch.tensor([[1, 5, 9, 2, 33, 7]])
    cache = capture(model, tokens, ["expert_act.1", "mlp_in.1", "mlp_out.1"])
    acts = cache["expert_act", 1].reshape(6, 2, -1)
    assert acts.shape[-1] == 32
    block = model.hf_model.model.layers[1].mlp
    with torch.no_grad():
        _, scores, indices = block.router(cache["mlp_in", 1].reshape(6, -1))
        ex = block.experts
        out = torch.zeros(6, ex.hidden_size)
        for t in range(6):
            for s in range(2):
                e = int(indices[t, s])
                out[t] += scores[t, e if scores.shape[-1] == ex.num_experts else s] * (
                    acts[t, s] @ ex.down_proj[e] + ex.down_proj_bias[e]
                )
    torch.testing.assert_close(out, cache["mlp_out", 1].reshape(6, -1), rtol=1e-4, atol=1e-4)


def test_an_unservable_expert_point_is_refused_by_the_client_with_the_workers_reason():
    """The warmup probe's verdict reaches the caller as a ValueError before any request is sent,
    rather than as a worker exception wrapped in a generic RPC failure."""
    pytest.importorskip("vllm")
    from interp_engine.vllm_backend import VLLMModel

    probed = SimpleNamespace(
        _resolvable={"expert_act.3": "NotImplementedError: no decoder for this checkpoint's experts"}
    )
    with pytest.raises(ValueError, match=r"Capture: expert_act\.3 cannot be served.*no decoder"):
        VLLMModel._refuse_unservable_experts(probed, ["resid_post.3", "expert_indices.3", "expert_act.3"], "Capture")
    VLLMModel._refuse_unservable_experts(probed, ["expert_indices.3", "expert_act.4"], "Capture")  # served


def test_a_block_stored_up_then_gate_reads_back_gate_then_up():
    """vLLM's FlashInfer CUTLASS backend (bf16 MoE on Blackwell) stores ``w13`` as ``[up; gate]``. Read
    as stored, every activation is ``act(up) * gate``: the right magnitude, the wrong neuron (cos ~0.15
    on granite-3.0-1b-a400m). The per-expert reads and the sorted bank must both put it back."""
    n, d, k = 4, 3, 5
    gate_up = torch.randn(n, 2 * d, k)
    stored = torch.cat([gate_up[:, d:], gate_up[:, :d]], dim=1)
    w2 = torch.randn(n, k, d)
    w = ew.from_block(stored, w2, None, None, up_first=True)
    plain = ew.from_block(gate_up, w2, None, None)
    for e in range(n):
        assert torch.equal(w.w13(e), gate_up[e])
        assert torch.equal(w.w2(e), plain.w2(e))
    for ids in (torch.tensor([1, 2]), torch.tensor([0, 3])):
        assert torch.equal(w.w13_bank(ids), gate_up[ids])
    assert torch.equal(stored, torch.cat([gate_up[:, d:], gate_up[:, :d]], dim=1)), "the block was written"
