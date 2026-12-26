# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

pack.py（打包协议）与 vptq_ops（e4m3 编解码）相关的单元测试，覆盖 2bit 索引打包/反解。
"""

import pytest
import torch
from torch import nn

from msmodelslim.core.quantization_algorithm.vptq.encoder import VptqEncoder
from msmodelslim.core.quantization_algorithm.vptq.encoder_config import VptqEncoderConfig, VptqPackSpec
from msmodelslim.core.quantization_algorithm.vptq.quantizer import VptqQuantizer
from msmodelslim.core.quantization_algorithm.vptq.pack import (
    infer_vptq_tile,
    pack_vptq_2bit,
    unpack_vptq_2bit,
    w2a8_bits_per_weight,
)
from msmodelslim.core.quantization_algorithm.vptq.vptq_ops import e4m3_decode
from msmodelslim.core.quantization_schema.const import mxfp8_per_block_sym
from msmodelslim.utils.exception import SchemaValidateError
import msmodelslim.core.quantization_schema as qir

CONFIG = VptqEncoderConfig()
TILE_OUT, TILE_IN, V_VEC, K_CLUST = CONFIG.tile_out, CONFIG.tile_in, CONFIG.vector_len, CONFIG.codebook_size

OUT, IN = 128, 512
NT = IN // TILE_IN
TB = OUT // TILE_OUT
N_PAIR = TILE_OUT // V_VEC

# 掩掉 E4M3 的 NaN 位型，保证反解结果是有限值
_E4M3_NAN_MASK = 0x7E


def _idx(batch=1):
    gen = torch.Generator().manual_seed(7)
    return torch.randint(0, K_CLUST, (batch, TB, N_PAIR, IN), dtype=torch.uint8, generator=gen)


def _cb(batch=1, nt=NT, tb=TB):
    gen = torch.Generator().manual_seed(11)
    bits = torch.randint(0, 255, (batch, nt, tb, K_CLUST * V_VEC), dtype=torch.uint8, generator=gen)
    bits &= _E4M3_NAN_MASK
    return e4m3_decode(bits).view(batch, nt, tb, K_CLUST, V_VEC)


class TestPackVptq2Bit:
    """索引/码本的落盘形状与位级可逆性。"""

    def test_pack_shapes_when_single_expert(self):
        packed = pack_vptq_2bit(_idx(), _cb())

        # 版本 3 协议：索引 [N/32, K/16, 16, 8]，码本 [N/32, K/32, K, V]
        assert packed["weight_index"].shape == (1, OUT // 32, IN // 16, 16, 8)
        assert packed["weight_index"].dtype == torch.uint8
        assert packed["weight_codebook"].shape == (1, OUT // 32, IN // 32, K_CLUST, V_VEC)
        assert packed["weight_codebook"].dtype == torch.uint8

    def test_pack_raises_when_k_exceeds_four_bits(self):
        cb = torch.zeros(1, NT, TB, 32, V_VEC, dtype=torch.float32)

        with pytest.raises(ValueError, match="codebook_size"):
            pack_vptq_2bit(_idx(), cb)

    def test_unpack_reconstructs_per_protocol(self):
        idx, cb = _idx(), _cb()
        packed = pack_vptq_2bit(idx, cb)
        got = unpack_vptq_2bit(packed["weight_index"][0], packed["weight_codebook"][0])

        assert got.shape == (OUT, IN)
        # 按版本 3 协议独立重建：T=idx[n32,k16,ki,b]，j=16*k16+ki，r=32*n32+4*b
        pk = packed["weight_index"][0]
        expect = torch.empty(OUT, IN, dtype=torch.float32)
        for n32 in range(OUT // 32):
            for k16 in range(IN // 16):
                for ki in range(16):
                    j = 16 * k16 + ki
                    k32 = k16 // 2
                    for b in range(8):
                        t = int(pk[n32, k16, ki, b])
                        r = 32 * n32 + 4 * b
                        expect[r : r + 2, j] = cb[0, k32, n32, t & 0x0F]
                        expect[r + 2 : r + 4, j] = cb[0, k32, n32, t >> 4]
        assert torch.equal(got, expect)

    def test_unpack_returns_batch_dim_when_input_batched(self):
        idx, cb = _idx(batch=2), _cb(batch=2)
        idx[1] = idx[0]
        cb[1] = cb[0]
        packed = pack_vptq_2bit(idx, cb)

        got = unpack_vptq_2bit(packed["weight_index"], packed["weight_codebook"])

        assert got.shape == (2, OUT, IN)
        assert torch.equal(got[0], got[1])

    def test_squeeze_matches_batched_result_when_single_expert(self):
        idx, cb = _idx(), _cb()
        packed = pack_vptq_2bit(idx, cb)

        squeezed = unpack_vptq_2bit(packed["weight_index"][0], packed["weight_codebook"][0])
        batched = unpack_vptq_2bit(packed["weight_index"], packed["weight_codebook"])

        assert squeezed.shape == (OUT, IN)
        assert torch.equal(squeezed, batched[0])

    def test_unpack_infers_tile_from_shapes_not_env(self):
        """tile 口径由落盘形状推断，不依赖进程内的默认配置。"""
        out, in_features = 256, 512
        tile_out, tile_in = 32, 32
        nt, tb = in_features // tile_in, out // tile_out
        n_pair = tile_out // V_VEC
        idx = torch.randint(
            0, K_CLUST, (1, tb, n_pair, in_features), dtype=torch.uint8, generator=torch.Generator().manual_seed(3)
        )
        cb = _cb(batch=1, nt=nt, tb=tb).contiguous()
        packed = pack_vptq_2bit(idx, cb)

        got = unpack_vptq_2bit(packed["weight_index"][0], packed["weight_codebook"][0])

        assert got.shape == (out, in_features)
        assert infer_vptq_tile(packed["weight_index"][0], packed["weight_codebook"][0]) == (tile_out, tile_in, K_CLUST)

    def test_bits_per_weight_uses_inferred_tile(self):
        assert w2a8_bits_per_weight(K_CLUST, 32, 32) == pytest.approx(2.25)

    def test_bits_per_weight_matches_effective_width(self):
        # 4bit 索引 / 2 个权重 = 2 bpw，再叠加 tile 共享码本的开销
        assert w2a8_bits_per_weight(K_CLUST, 16, 32) == pytest.approx(2.5)
        assert w2a8_bits_per_weight(K_CLUST) == pytest.approx(2.25)

    def test_unpack_non_default_tile_out(self):
        """自适应降级到 tile_out=16 的产物也能按形状反推并正确解码。"""
        out, in_features = 48, 128
        tile_out, tile_in = 16, 32
        nt, tb = in_features // tile_in, out // tile_out
        n_pair = tile_out // V_VEC
        cfg = VptqEncoderConfig(
            tile_out=tile_out, tile_in=tile_in, vector_len=V_VEC, codebook_size=K_CLUST, group=in_features
        )
        idx = torch.randint(
            0, K_CLUST, (1, tb, n_pair, in_features), dtype=torch.uint8, generator=torch.Generator().manual_seed(5)
        )
        cb = _cb(batch=1, nt=nt, tb=tb).contiguous()
        packed = pack_vptq_2bit(idx, cb, cfg)
        assert packed["weight_index"].shape == (1, tb, in_features // 16, 16, n_pair // 2)

        got = unpack_vptq_2bit(packed["weight_index"][0], packed["weight_codebook"][0])

        assert got.shape == (out, in_features)
        assert infer_vptq_tile(packed["weight_index"][0], packed["weight_codebook"][0]) == (tile_out, tile_in, K_CLUST)

    def test_unpack_explicit_spec_must_match_shape(self):
        idx, cb = _idx(), _cb()
        packed = pack_vptq_2bit(idx, cb)

        with pytest.raises(ValueError, match="tile_out"):
            unpack_vptq_2bit(packed["weight_index"][0], packed["weight_codebook"][0], tile_out=16)
        with pytest.raises(ValueError, match="codebook_size"):
            unpack_vptq_2bit(packed["weight_index"][0], packed["weight_codebook"][0], codebook_size=8)

    def test_unpack_accepts_float8_codebook_view(self):
        """Saver 交付的 float8_e4m3fn 视图必须按位模式解码，结果与 uint8 位码一致。"""
        idx, cb = _idx(), _cb()
        packed = pack_vptq_2bit(idx, cb)
        uint8_view = packed["weight_codebook"]
        float8_view = uint8_view.view(torch.float8_e4m3fn)

        got_u8 = unpack_vptq_2bit(packed["weight_index"][0], uint8_view[0])
        got_f8 = unpack_vptq_2bit(packed["weight_index"][0], float8_view[0])

        assert torch.equal(got_u8, got_f8)
        assert got_f8.dtype == torch.float32

    def test_unpack_rejects_invalid_index_dtype(self):
        idx, cb = _idx(), _cb()
        packed = pack_vptq_2bit(idx, cb)

        with pytest.raises(TypeError, match="索引"):
            unpack_vptq_2bit(packed["weight_index"][0].to(torch.int16), packed["weight_codebook"][0])

    def test_unpack_rejects_invalid_codebook_dtype(self):
        idx, cb = _idx(), _cb()
        packed = pack_vptq_2bit(idx, cb)

        with pytest.raises(TypeError, match="码本"):
            unpack_vptq_2bit(packed["weight_index"][0], packed["weight_codebook"][0].to(torch.int16))

    def test_pack_rejects_shape_inconsistent_with_spec(self):
        """索引/码本形状与 pack_spec 不一致时在编码前明确报错。"""
        idx, cb = _idx(), _cb()
        cfg = VptqEncoderConfig(tile_out=16, tile_in=32, vector_len=V_VEC, codebook_size=K_CLUST, group=IN)

        with pytest.raises(ValueError, match="tile_out"):
            pack_vptq_2bit(idx, cb, cfg)

    def test_pack_rejects_input_not_multiple_of_index_block(self):
        """tile_in < 16 时索引分块对齐仍须满足：输入宽 8 拒绝，16 通过。"""
        cfg = VptqEncoderConfig(tile_out=32, tile_in=8, vector_len=2, codebook_size=K_CLUST, group=8)
        idx8 = torch.zeros(1, 1, 16, 8, dtype=torch.uint8)
        cb8 = torch.zeros(1, 1, 1, K_CLUST, V_VEC)
        with pytest.raises(ValueError, match="16"):
            pack_vptq_2bit(idx8, cb8, cfg)

        idx16 = torch.zeros(1, 1, 16, 16, dtype=torch.uint8)
        cb16 = torch.zeros(1, 2, 1, K_CLUST, V_VEC)
        packed = pack_vptq_2bit(idx16, cb16, cfg)
        assert packed["weight_index"].shape == (1, 1, 1, 16, 8)
        assert packed["weight_codebook"].shape == (1, 1, 2, K_CLUST, V_VEC)


class TestSpecAndConfigConstruction:
    """VptqPackSpec / VptqEncoderConfig 在构造阶段即校验，非法值直接失败。"""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"tile_out": 32, "tile_in": 32, "codebook_size": 16, "vector_len": 2, "vector_axis": "in"},
            {"tile_out": 32, "tile_in": 32, "codebook_size": 17, "vector_len": 2},
            {"tile_out": 32, "tile_in": 32, "codebook_size": 0, "vector_len": 2},
            {"tile_out": 6, "tile_in": 32, "codebook_size": 16, "vector_len": 2},
            {"tile_out": 4, "tile_in": 32, "codebook_size": 16, "vector_len": 4},
            {"tile_out": 32, "tile_in": 32, "codebook_size": 16, "vector_len": 0},
            {"tile_out": 0, "tile_in": 32, "codebook_size": 16, "vector_len": 2},
        ],
    )
    def test_pack_spec_rejects_invalid_fields_at_construction(self, kwargs):
        with pytest.raises((SchemaValidateError, ValueError)):
            VptqPackSpec(**kwargs)

    def test_pack_spec_accepts_valid_defaults(self):
        spec = VptqPackSpec(tile_out=32, tile_in=32, codebook_size=16, vector_len=2)

        assert (spec.vector_axis, spec.codebook_dtype) == ("out", "uint8")
        assert spec.tile() == (32, 32, 16)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"grid": 3, "codebook_size": 16},
            {"codebook_size": 8, "grid": 4},
            {"group": 12, "tile_in": 8},
            {"tile_out": 6, "vector_len": 2},
            {"tile_out": 4, "vector_len": 4},
            {"tile_out": 16, "vector_len": 3},
            {"lloyd_iters": -1},
            {"restarts": 0},
            {"tile_in": 0},
        ],
    )
    def test_encoder_config_rejects_invalid_fields_at_construction(self, kwargs):
        with pytest.raises((SchemaValidateError, ValueError)):
            VptqEncoderConfig(**kwargs)


class TestShapeAlignment:
    """supports / adapted_to / encode 必须与打包协议的输入维对齐保持一致。"""

    def _tile8_cfg(self):
        return VptqEncoderConfig(tile_out=32, tile_in=8, vector_len=2, codebook_size=K_CLUST, group=8)

    def test_supports_and_adapted_to_reject_width_not_aligned_to_index_block(self):
        cfg = self._tile8_cfg()

        assert cfg.supports(32, 8) is False
        assert cfg.adapted_to(32, 8) is None
        assert cfg.supports(32, 16) is True
        assert cfg.adapted_to(32, 16) is not None

    def test_pack_spec_and_encode_agree_on_width_8_and_16(self):
        cfg = self._tile8_cfg()
        assert cfg.pack_spec().supports_shape(32, 8) is False
        assert cfg.pack_spec().supports_shape(32, 16) is True

        encoder = VptqEncoder(VptqEncoderConfig(tile_out=32, tile_in=8, group=8, lloyd_iters=2), rounds=1)
        w8, x8 = torch.randn(32, 8), torch.randn(4, 8)
        with pytest.raises(ValueError, match="16"):
            encoder.encode([w8], [x8])

        w16, x16 = torch.randn(32, 16), torch.randn(4, 16)
        encoded = encoder.encode([w16], [x16])[0]
        packed_index = encoded.tensors["weight_index"]
        assert packed_index.shape == (1, 1, 16, 8)

    def test_quantizer_rejects_unaligned_width_and_accepts_aligned(self):
        encoder = VptqEncoder(VptqEncoderConfig(tile_out=32, tile_in=8, group=8, lloyd_iters=2), rounds=1)

        model8 = nn.Sequential(nn.Linear(8, 32, bias=False))
        with pytest.raises(ValueError, match="32, 8"):
            VptqQuantizer(encoder).quantize(model8, [("0", torch.randn(4, 8))])

        model16 = nn.Sequential(nn.Linear(16, 32, bias=False))
        VptqQuantizer(encoder).quantize(model16, [("0", torch.randn(4, 16))])
        assert isinstance(model16[0], qir.W2A8VptqFakeQuantLinear)


def _linear(out_features, in_features, seed=0):
    gen = torch.Generator().manual_seed(seed)
    linear = nn.Linear(in_features, out_features, bias=False)
    linear.weight.data = torch.randn(linear.weight.shape, generator=gen)
    return linear


class TestEncoderPacking:
    """encoder 产出必须满足 AscendV1 三件套的形状/dtype 契约。"""

    def test_encode_produces_ascendv1_triplet(self):
        hidden, inter, tokens = 512, 512, 8
        linear = _linear(inter, hidden)
        x = torch.randn(tokens, hidden, generator=torch.Generator().manual_seed(1))

        encoder = VptqEncoder(rounds=1)
        encoded = encoder.encode([linear.weight.detach()], [x])[0]
        ir = VptqQuantizer(encoder).build_module(encoded, linear)

        assert encoded.rebuilt.dtype == torch.float32
        assert encoded.rebuilt.shape == (inter, hidden)
        # 版本 3 协议形状
        assert ir.weight_index.shape == (inter // 32, hidden // 16, 16, 8)
        assert ir.weight_codebook.shape == (inter // 32, hidden // 32, K_CLUST, V_VEC)
        assert ir.weight_scale.shape == (inter,)
        # 三件套必须能按落盘协议无损反解回稠密权重
        dense = unpack_vptq_2bit(ir.weight_index, ir.weight_codebook)
        assert dense.shape == (inter, hidden)
        assert torch.isfinite(dense).all()

    def test_bf16_mode_returns_no_module(self):
        linear = _linear(OUT, IN)
        x = torch.randn(8, IN, generator=torch.Generator().manual_seed(1))

        encoder = VptqEncoder(rounds=1, save_mode="bf16")
        encoded = encoder.encode([linear.weight.detach()], [x])[0]

        assert VptqQuantizer(encoder).build_module(encoded, linear) is None
        assert encoded.tensors == {}
        assert encoded.rebuilt.shape == (OUT, IN)


class TestActivationQuant:
    """W2A8 的 A8 必须真的挂在 IR 上：报数是 8bit 激活，实跑也得是。"""

    def _ir_and_x(self):
        linear = _linear(OUT, IN)
        x = torch.randn(8, IN, generator=torch.Generator().manual_seed(3))
        encoder = VptqEncoder(rounds=1)
        encoded = encoder.encode([linear.weight.detach()], [x])[0]
        return VptqQuantizer(encoder).build_module(encoded, linear), x

    def test_ir_fixes_per_block_act_scheme(self):
        """vptq 只处理权重：IR 的激活口径固定 mxfp8/per_block，不对外配置。"""
        ir, _ = self._ir_and_x()

        assert ir.x_q_scheme == mxfp8_per_block_sym

    def test_forward_quantizes_activation_per_block(self):
        ir, x = self._ir_and_x()

        from msmodelslim.core.quantization_schema.auto import AutoFakeQuantActivation
        from msmodelslim.core.quantization_schema.qal import QParam

        x_a8 = AutoFakeQuantActivation.create(QParam(scheme=mxfp8_per_block_sym, ext={"axes": -1}))(x)

        weight = ir.dequantize_weight(x.dtype)
        assert torch.allclose(ir(x), nn.functional.linear(x_a8, weight), atol=2e-3, rtol=2e-3)
        # 一旦哪天 A8 被摘掉，这条会立刻红：说明前向确实不是 A16
        assert not torch.allclose(ir(x), nn.functional.linear(x, weight), atol=1e-5)


class TestIRMetadataAndCache:
    """IR 元数据按落盘布局恢复，且同设备更换权重后缓存必须失效。"""

    def _ir(self, generator_seed=0):
        gen = torch.Generator().manual_seed(generator_seed)
        idx = torch.randint(0, K_CLUST, (TB, IN // 16, 16, 8), dtype=torch.uint8, generator=gen)
        cb = torch.randint(0, 128, (TB, NT, K_CLUST, V_VEC), dtype=torch.uint8, generator=gen)
        scale = torch.rand(OUT, dtype=torch.float32, generator=gen)
        return qir.W2A8VptqFakeQuantLinear(idx, cb, scale, vector_len=V_VEC)

    def test_metadata_follows_standard_layout(self):
        ir = self._ir()

        assert ir.in_features == IN
        assert ir.out_features == OUT
        assert ir.codebook_size == K_CLUST

    def test_metadata_from_kv_compat_codebook(self):
        """兼容视图 [Tb, nt, K*V] 也要恢复 K 和 in_features，而不是把末维 K*V 当 K。"""
        gen = torch.Generator().manual_seed(1)
        idx = torch.randint(0, K_CLUST, (TB, IN // 16, 16, 8), dtype=torch.uint8, generator=gen)
        cb_kv = torch.randint(0, 128, (TB, NT, K_CLUST * V_VEC), dtype=torch.uint8, generator=gen)
        ir = qir.W2A8VptqFakeQuantLinear(idx, cb_kv, torch.ones(OUT), vector_len=V_VEC)

        assert ir.in_features == IN
        assert ir.codebook_size == K_CLUST

    def test_load_state_dict_same_device_invalidates_cache(self):
        ir = self._ir(0)
        first = ir.dequantize_weight().clone()

        other = self._ir(1)
        ir.load_state_dict(other.state_dict())
        second = ir.dequantize_weight()

        assert not torch.equal(first, second)
        assert torch.equal(second, other.dequantize_weight())
