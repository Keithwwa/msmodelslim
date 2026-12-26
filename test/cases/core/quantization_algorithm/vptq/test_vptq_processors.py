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

VPTQ 处理器：Linear 遍历、按 Linear 采激活、形状自适应（可降级则降级，不可表达则报错）。

真实 VPTQ 的数值口径见 `test_w2a8_ascendv1.py` 与 `test_vptq_pack.py`；这里用
小模型 + rounds=1 验证调度行为（每层遍历、替换、前向、自适应降级）。
"""

import pytest
import torch
from torch import nn
import torch.nn.functional as F
from pydantic import ValidationError

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core import quantization_schema as qir
from msmodelslim.core.quantization_algorithm.vptq import (
    VptqEncoder,
    VptqProcessor,
    VptqProcessorConfig,
)
from msmodelslim.utils.exception import SchemaValidateError

HIDDEN, INTER, N_EXPERTS = 64, 32, 4


class FakeExpert(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.w1 = nn.Linear(HIDDEN, INTER, bias=False)
        self.w2 = nn.Linear(INTER, HIDDEN, bias=False)
        self.w3 = nn.Linear(HIDDEN, INTER, bias=False)
        for lin in (self.w1, self.w2, self.w3):
            lin.weight.data = torch.randn(lin.weight.shape, generator=gen)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class FakeMoE(nn.Module):
    """前向里循环调用每个专家，与真实 MoE 一致，因此 Linear hook 能采到各自输入。"""

    def __init__(self, n_experts=N_EXPERTS):
        super().__init__()
        self.experts = nn.ModuleList([FakeExpert(seed=i) for i in range(n_experts)])

    def forward(self, x):
        out = torch.zeros_like(x)
        for expert in self.experts:
            out = out + expert(x)
        return out


class FakeLayer(nn.Module):
    def __init__(self, n_experts=N_EXPERTS):
        super().__init__()
        self.ffn = FakeMoE(n_experts)
        self.dense = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, x):
        return self.dense(self.ffn(x))


def _request(name="model.layers.0", n_experts=N_EXPERTS, tokens=8):
    return BatchProcessRequest(name=name, module=FakeLayer(n_experts), datas=[((torch.randn(tokens, HIDDEN),), {})])


def _run(config=None, request=None):
    # rounds=1 仅测试注入，yaml 不可达
    processor = VptqProcessor(request.module, config or VptqProcessorConfig(), encoder=VptqEncoder(rounds=1))
    processor.preprocess(request)
    processor.process(request)
    return processor


class TestProcessorFlow:
    def test_every_linear_is_replaced(self):
        request = _request()

        _run(request=request)

        for expert in request.module.ffn.experts:
            for tag in ("w1", "w2", "w3"):
                assert isinstance(getattr(expert, tag), qir.W2A8VptqFakeQuantLinear)
        assert isinstance(request.module.dense, qir.W2A8VptqFakeQuantLinear)

    def test_quantized_layer_still_forwardable(self):
        request = _request(tokens=3)

        _run(request=request)

        assert request.module(torch.randn(3, HIDDEN)).shape == (3, HIDDEN)

    def test_shared_module_is_visited_once(self):
        """同一 Linear 被挂两处时只量化一次，避免重复编码与覆盖。"""
        request = BatchProcessRequest(name="l", module=_SharedLinear(), datas=[((torch.randn(2, 64),), {})])

        _run(request=request)

        # 只替换第一次出现的挂载点；第二处仍是原 Linear（同一对象不会被编码两次）
        assert isinstance(request.module.a, qir.W2A8VptqFakeQuantLinear)
        assert isinstance(request.module.b, nn.Linear)

    def test_exclude_strips_mtp_layers(self):
        request = _request(name="model.layers.0.mtp")

        _run(request=request)

        assert isinstance(request.module.dense, nn.Linear)


class TestShapeAdaptation:
    """参数不可配之后，形状不匹配必须降级；无法用协议表达的形状在编码前明确报错。"""

    def test_non_512_input_is_adapted_not_skipped(self):
        module = _OneLinear(96, 96)
        request = BatchProcessRequest(name="m.layers.0", module=module, datas=[((torch.randn(8, 96),), {})])

        _run(request=request)

        assert isinstance(module.proj, qir.W2A8VptqFakeQuantLinear)

    def test_adapted_tile_out_is_decodable(self):
        """默认 32×32 之外（如 out_features=48 降到 tile_out=16）的产物必须能反解。"""
        from msmodelslim.core.quantization_algorithm.vptq.pack import infer_vptq_tile, unpack_vptq_2bit

        module = _OneLinear(48, 64)
        request = BatchProcessRequest(name="m.layers.0", module=module, datas=[((torch.randn(8, 64),), {})])

        _run(request=request)

        ir = module.proj
        assert isinstance(ir, qir.W2A8VptqFakeQuantLinear)
        assert infer_vptq_tile(ir.weight_index, ir.weight_codebook) == (16, 32, 16)
        dense = unpack_vptq_2bit(ir.weight_index, ir.weight_codebook)
        assert dense.shape == (48, 64)
        assert torch.equal(ir.dequantize_weight(), dense * ir.weight_scale.view(-1, 1))

    def test_input_not_divisible_by_tile_errors_before_encoding(self):
        module = _OneLinear(100, 100)
        request = BatchProcessRequest(name="m.layers.0", module=module, datas=[((torch.randn(8, 100),), {})])

        with pytest.raises(ValueError, match="proj.*100, 100"):
            _run(request=request)


class TestProcessorConfig:
    def test_module_selection_defaults(self):
        config = VptqProcessorConfig()

        assert config.include == ["*"]
        assert config.exclude == ["*mtp*"]

    def test_dump_round_trips(self):
        config = VptqProcessorConfig(include=["*layers.0"])

        dumped = config.model_dump()

        assert VptqProcessorConfig(**dumped).include == ["*layers.0"]

    def test_encoder_is_not_a_config_field(self):
        """编码器实现固定在内部，yaml 不开放 encoder 字段。"""
        with pytest.raises((SchemaValidateError, ValidationError)):
            VptqProcessorConfig(encoder="other-algo")

    def test_quantization_hypers_are_rejected(self):
        """码本结构与求解超参仍不可配，避免"配得动但没测过"。"""
        with pytest.raises((SchemaValidateError, ValidationError)):
            VptqProcessorConfig(tile_out=16)
        with pytest.raises((SchemaValidateError, ValidationError)):
            VptqProcessorConfig(rounds=1)


class _SharedLinear(nn.Module):
    """同一个 Linear 挂在两个属性下。"""

    def __init__(self):
        super().__init__()
        shared = nn.Linear(64, 64, bias=False)
        self.a = shared
        self.b = shared

    def forward(self, x):
        return self.a(x) + self.b(x)


class _OneLinear(nn.Module):
    def __init__(self, out_features, in_features):
        super().__init__()
        self.proj = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x):
        return self.proj(x)


class _SkipExpertMoE(nn.Module):
    """只走前 n_active 个专家：其余专家拿不到激活（模拟 MoE 稀疏路由）。"""

    def __init__(self, n_experts=N_EXPERTS, n_active=1):
        super().__init__()
        self.experts = nn.ModuleList([FakeExpert(seed=i) for i in range(n_experts)])
        self.n_active = n_active

    def forward(self, x):
        out = torch.zeros_like(x)
        for expert in self.experts[: self.n_active]:
            out = out + expert(x)
        return out


class TestHessianAlignment:
    """Hessian 构造口径与 W2A8 Stage C 对齐的行为。"""

    def test_w2_hessian_input_is_recomputed_from_w1_w3(self):
        """w2 的 Hessian 输入必须是 silu(x·w1ᵀ)⊙(x·w3ᵀ)，而不是 hook 抓到的前向输入。

        模型前向里 w2 吃的是 ``silu(w1 x) * w3 x``，与 W2A8 的 ``U`` 只差常数 1，
        但真实 MoE 还有 swiglu 截断与路由权重；复算保证与 Stage C 同源。
        """
        request = _request(n_experts=1, tokens=8)
        processor = VptqProcessor(request.module, VptqProcessorConfig(), encoder=VptqEncoder(rounds=1))
        processor.preprocess(request)

        inputs = dict(processor._collect_inputs(processor._units, request.name))

        expert = request.module.ffn.experts[0]
        x = inputs["ffn.experts.0.w1"]
        expected = F.silu(x @ expert.w1.weight.T) * (x @ expert.w3.weight.T)
        got = inputs["ffn.experts.0.w2"]

        assert got.shape == expected.shape
        assert torch.allclose(got, expected.to(torch.float32), atol=1e-6)

    def test_w1_w3_share_one_activation_object(self):
        """同专家的 w1/w3 必须拿到同一对象，否则共享 Hessian 去重不会生效。"""
        request = _request(n_experts=1, tokens=4)
        processor = VptqProcessor(request.module, VptqProcessorConfig(), encoder=VptqEncoder(rounds=1))
        processor.preprocess(request)

        inputs = dict(processor._collect_inputs(processor._units, request.name))

        assert inputs["ffn.experts.0.w1"] is inputs["ffn.experts.0.w3"]

    def test_unrouted_expert_yields_none_not_borrowed_activation(self):
        """未被路由命中的专家返回 None（零 Hessian），不再借用其他专家的激活。"""

        class _Layer(nn.Module):
            def __init__(self, moe):
                super().__init__()
                self.ffn = moe

            def forward(self, x):
                return self.ffn(x)

        module = _SkipExpertMoE(n_active=1)
        request = BatchProcessRequest(
            name="model.layers.0", module=_Layer(module), datas=[((torch.randn(8, HIDDEN),), {})]
        )
        processor = VptqProcessor(request.module, VptqProcessorConfig(), encoder=VptqEncoder(rounds=1))
        processor.preprocess(request)

        inputs = dict(processor._collect_inputs(processor._units, request.name))

        assert inputs["ffn.experts.0.w1"] is not None
        assert inputs["ffn.experts.1.w1"] is None
        assert inputs["ffn.experts.2.w2"] is None

    def test_unrouted_expert_is_still_quantized(self):
        """零 Hessian 不等于跳过：未命中的专家仍要落成量化 IR。"""

        class _Layer(nn.Module):
            def __init__(self, moe):
                super().__init__()
                self.ffn = moe

            def forward(self, x):
                return self.ffn(x)

        module = _SkipExpertMoE(n_active=1)
        request = BatchProcessRequest(
            name="model.layers.0", module=_Layer(module), datas=[((torch.randn(8, HIDDEN),), {})]
        )

        _run(request=request)

        for expert in module.experts:
            for tag in ("w1", "w2", "w3"):
                assert isinstance(getattr(expert, tag), qir.W2A8VptqFakeQuantLinear)


class TestExpertW2Matching:
    """w2 复算依赖它：写错会让 w2 的 Hessian 退化成前向真实输入（含 clamp/路由权重）。"""

    @pytest.mark.parametrize(
        "name, prefix",
        [
            ("ffn.experts.0.w2", "ffn.experts.0."),
            ("experts.3.w2", "experts.3."),
            ("mtp.0.ffn.experts.12.w2", "mtp.0.ffn.experts.12."),
        ],
    )
    def test_expert_w2_re_extracts_prefix(self, name, prefix):
        from msmodelslim.core.quantization_algorithm.vptq.processor import _EXPERT_W2_RE

        match = _EXPERT_W2_RE.match(name)

        assert match is not None
        assert match.group(1) == prefix

    def test_expert_w2_re_excludes_shared_and_non_w2(self):
        from msmodelslim.core.quantization_algorithm.vptq.processor import _EXPERT_W2_RE

        assert _EXPERT_W2_RE.match("ffn.shared_experts.w2") is None
        assert _EXPERT_W2_RE.match("ffn.experts.7.w1") is None
