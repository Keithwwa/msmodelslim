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

VPTQ 量化器的轻量回归：不依赖 NPU / 模型结构。
"""

import pytest
import torch
from torch import nn

import msmodelslim.core.quantization_schema as qir
from msmodelslim.core.quantization_algorithm.vptq.encoder import VptqEncoder
from msmodelslim.core.quantization_algorithm.vptq.quantizer import VptqQuantizer


def _model(out_features: int = 64, in_features: int = 64) -> nn.Sequential:
    model = nn.Sequential(nn.Linear(in_features, out_features))
    with torch.no_grad():
        model[0].weight.normal_(generator=torch.Generator().manual_seed(0))
    return model


def test_quantize_replaces_linear_with_ir_module():
    """码本模式：原 nn.Linear 被替换成量化 IR，三件套挂在模块上。"""
    model = _model()
    activation = torch.randn(8, 64, generator=torch.Generator().manual_seed(1))

    VptqQuantizer(VptqEncoder(rounds=1)).quantize(model, [("0", activation)])

    assert isinstance(model[0], qir.W2A8VptqFakeQuantLinear)
    assert model[0].weight_index.dtype == torch.uint8
    assert model[0].weight_scale.dtype == torch.float32


def test_quantize_bf16_mode_writes_back_to_linear():
    """bf16 模式：不产生码本，重建权重直接拷回原 Linear。"""
    model = _model()
    weight_before = model[0].weight.detach().clone()
    activation = torch.randn(8, 64, generator=torch.Generator().manual_seed(1))

    VptqQuantizer(VptqEncoder(rounds=1, save_mode="bf16")).quantize(model, [("0", activation)])

    assert isinstance(model[0], nn.Linear)
    assert not torch.equal(model[0].weight, weight_before)


def test_quantize_rejects_unsupported_shape():
    """形状无法被 W2A8 落盘协议表达时，编码前明确报错（含模块名与维度）。"""
    model = _model(out_features=64, in_features=48)
    activation = torch.randn(8, 48, generator=torch.Generator().manual_seed(1))

    with pytest.raises(ValueError, match="0.*64, 48"):
        VptqQuantizer(VptqEncoder(rounds=1)).quantize(model, [("0", activation)])


def test_quantize_rejects_non_linear():
    model = nn.Sequential(nn.ReLU())
    with pytest.raises(TypeError):
        VptqQuantizer(VptqEncoder(rounds=1)).quantize(model, [("0", None)])
