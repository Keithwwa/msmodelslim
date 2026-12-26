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

W2A8 落盘闸门：跑完整处理器链路后，写出的 AscendV1 三件套必须可被独立解码还原。

链路：VptqProcessor -> VptqQuantizer -> VptqEncoder.encode -> 码本 IR(index/codebook/scale)
      -> AscendV1 `{prefix}.packed_indices / .codebooks / .out_dim_scale`
      -> 加载侧 infer_vptq_tile 反推 tile + unpack_vptq_2bit 重建

tile/半字节/码本轴序的任何错误都会表现为重建结果与 IR 前向不一致，而不是
"指标正常、部署输出跑飞"。
"""

import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantization_algorithm.vptq import (
    VptqEncoder,
    VptqProcessor,
    VptqProcessorConfig,
)
from msmodelslim.core.quantization_algorithm.vptq.pack import unpack_vptq_2bit
from msmodelslim.core.quantization_schema.qal import QDType, QScope
from msmodelslim.core.quantization_schema.w2a8_vptq import W2A8VptqFakeQuantLinear

HIDDEN, INTER, TOKENS = 512, 512, 8


class _LinearBlock(nn.Module):
    """只有一个 Linear 的最小层，用来跑通处理器链路。"""

    def __init__(self, out_features, in_features, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        linear = nn.Linear(in_features, out_features, bias=False)
        linear.weight.data = torch.randn(linear.weight.shape, generator=gen)
        self.proj = linear

    def forward(self, x):
        return self.proj(x)


def _run_processor(out_features=INTER, in_features=HIDDEN):
    """跑一遍通用处理器，返回 (码本 IR, 原权重, 输入)。"""
    block = _LinearBlock(out_features, in_features)
    original = block.proj.weight.detach().clone()
    x = torch.randn(TOKENS, in_features, generator=torch.Generator().manual_seed(1))

    processor = VptqProcessor(block, VptqProcessorConfig(), encoder=VptqEncoder(rounds=1))
    request = BatchProcessRequest(name="model.layers.0", module=block, datas=[((x,), {})])
    processor.preprocess(request)
    processor.process(request)
    return block.proj, original, x


def _rebuild(ir: W2A8VptqFakeQuantLinear) -> torch.Tensor:
    """按 AscendV1 加载口径重建 [O, I] 稠密权重。"""
    dense = unpack_vptq_2bit(ir.weight_index, ir.weight_codebook, vector_len=2)
    return dense * ir.weight_scale.view(-1, 1)


def _fake_quant_per_block(x: torch.Tensor) -> torch.Tensor:
    """独立复现 A8：MXFP8 per-block（块宽 32）动态伪量化。"""
    from msmodelslim.core.quantization_schema.auto import AutoFakeQuantActivation
    from msmodelslim.core.quantization_schema.const import mxfp8_per_block_sym
    from msmodelslim.core.quantization_schema.qal import QParam

    quantizer = AutoFakeQuantActivation.create(QParam(scheme=mxfp8_per_block_sym, ext={"axes": -1}))
    return quantizer(x)


class TestAscendV1Layout:
    def test_tensor_shapes_and_dtypes(self):
        ir, _, _ = _run_processor()

        assert isinstance(ir, W2A8VptqFakeQuantLinear)
        assert ir.weight_index.dtype == torch.uint8
        assert ir.weight_index.shape == (INTER // 32, HIDDEN // 16, 16, 8)
        assert ir.weight_codebook.dtype == torch.uint8 and ir.weight_codebook.dim() == 4
        assert ir.weight_scale.dtype == torch.float32 and ir.weight_scale.shape == (INTER,)

        # 版本 3 协议的 tile 口径由落盘形状推断（tile_out = n_b*2V、tile_in = 输入维 // nt）
        assert ir.weight_index.shape[1] * 16 == HIDDEN
        assert ir.weight_index.shape[0] * 32 == INTER

    def test_rebuild_matches_ir_forward(self):
        ir, _, x = _run_processor()
        natural = _rebuild(ir)

        # 激活侧是 A8，参考实现必须先把 x 走一遍同一套 mxfp8 per-block 离散化
        assert torch.allclose(
            ir(x), torch.nn.functional.linear(_fake_quant_per_block(x), natural), atol=2e-3, rtol=2e-3
        )

    def test_activation_side_is_a8_per_block(self):
        """W2A8 的 "A8" 必须真的落在前向上：否则报数是 W2A8、实跑是 W16A16。"""
        ir, _, x = _run_processor()

        assert ir.x_q_scheme.scope == QScope.PER_BLOCK
        assert ir.x_q_scheme.dtype == QDType.MXFP8
        assert not torch.allclose(ir(x), torch.nn.functional.linear(x, _rebuild(ir)), atol=1e-5)

    def test_rebuild_is_close_to_dense_weight(self):
        ir, original, _ = _run_processor()
        rebuilt = _rebuild(ir)

        reference = original.float()
        relative = (rebuilt - reference).norm() / reference.norm()
        # 随机高斯是最坏情况；2.25bpw 下相对范数误差落在 0.3~0.4 量级即说明链路正常
        assert relative < 0.45

    def test_square_and_wide_linear_follow_same_path(self):
        """粒度只看 Linear 形状，不看它在模型里属于专家还是 dense。"""
        square, _, _ = _run_processor(out_features=INTER, in_features=HIDDEN)
        wide, _, _ = _run_processor(out_features=HIDDEN, in_features=HIDDEN)

        assert square.weight_index.shape == (INTER // 32, HIDDEN // 16, 16, 8)
        assert wide.weight_index.shape == (HIDDEN // 32, HIDDEN // 16, 16, 8)
