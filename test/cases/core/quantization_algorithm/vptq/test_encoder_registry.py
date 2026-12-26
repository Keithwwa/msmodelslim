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

编码器扩展点：验证"新增一个算法只需新增一个文件，不改现有架构"。

本文件用 30 行的 ``_HalfEncoder``（把权重乘 0.5、不落任何张量）作为最小实现，
证明 processor / quantizer 只依赖 :class:`Encoder`：

  * 没有修改 processor.py / quantizer.py / 算子模块；
  * ``VptqProcessor(..., encoder=create_encoder("test-half"))`` 就能切换过去；
  * 产物不含可落盘张量时，quantizer 自动走 bf16 回退（不替换模块）——
    说明装配只取决于产物形态，不取决于编码器类型。
"""

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantization_algorithm.vptq import (
    EncodedResult,
    Encoder,
    VptqProcessor,
    VptqProcessorConfig,
    VptqQuantizer,
    available_encoders,
    create_encoder,
    register_encoder,
)

TOKENS, IN, OUT = 3, 8, 4


@dataclass(frozen=True)
class _HalfConfig:
    """演示用配置：普通 frozen dataclass，不继承任何基类、不实现任何约定方法。"""

    factor: float = 0.5


@register_encoder("test-half")
class _HalfEncoder(Encoder):
    """最小实现：重建权重 = factor * W，不产出可落盘张量。"""

    def __init__(self, config: Any = _HalfConfig()):
        super().__init__(config)

    def encode(
        self,
        weights: Sequence[torch.Tensor],
        activations: Sequence[Optional[torch.Tensor]],
        config: Optional[Any] = None,
        hessians: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> List[EncodedResult]:  # noqa: ARG002
        target = self.config if config is None else config
        return [EncodedResult(tensors={}, rebuilt=w * target.factor, config=target) for w in weights]


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(IN, OUT, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def _toy_request() -> BatchProcessRequest:
    return BatchProcessRequest(name="layers.0", module=_Toy(), datas=[((torch.randn(TOKENS, IN),), {})])


class TestRegistry:
    def test_builtin_vptq_is_available(self):
        assert "vptq" in available_encoders()
        assert isinstance(create_encoder("vptq"), Encoder)

    def test_default_name_is_vptq(self):
        assert create_encoder().name == "vptq"

    def test_unknown_name_lists_candidates(self):
        with pytest.raises(ValueError, match="未注册的编码器"):
            create_encoder("no-such-encoder")

    def test_duplicate_name_is_rejected(self):
        with pytest.raises(ValueError, match="已被"):

            @register_encoder("test-half")
            class _Duplicate(Encoder):
                def encode(self, weights, activations, config=None, hessians=None):
                    raise NotImplementedError

    def test_non_encoder_is_rejected(self):
        with pytest.raises(TypeError, match="Encoder"):

            @register_encoder("not-an-encoder")
            class _NotAnEncoder:
                pass


class TestAdapterSeam:
    """quantizer / processor 对新算法零改动。"""

    def test_quantizer_accepts_any_encoder(self):
        model = _Toy()
        before = model.proj.weight.detach().clone()

        VptqQuantizer(create_encoder("test-half")).quantize(model, [("proj", torch.randn(TOKENS, IN))])

        assert torch.allclose(model.proj.weight, before * 0.5)
        # tensors 为空 -> quantizer 走 bf16 回退，保持 nn.Linear
        assert isinstance(model.proj, nn.Linear)

    def test_processor_accepts_injected_encoder(self):
        """processor 只接受显式注入的编码器（yaml 不开放 encoder 字段）。"""
        request = _toy_request()
        before = request.module.proj.weight.detach().clone()

        processor = VptqProcessor(request.module, VptqProcessorConfig(), encoder=create_encoder("test-half"))
        processor.preprocess(request)
        processor.process(request)

        assert torch.allclose(request.module.proj.weight, before * 0.5)
        assert processor.encoder.name == "test-half"

    def test_default_encoder_is_builtin_vptq(self):
        """不注入时固定使用内置 VPTQ 实现。"""
        request = _toy_request()
        processor = VptqProcessor(request.module, VptqProcessorConfig())

        assert processor.encoder.name == "vptq"


class TestBuildModuleContract:
    """装配在 quantizer 里，只认产物与配置字段，与编码器类型无关。"""

    def test_missing_layout_fields_raise_type_error(self):
        """产物非空但配置缺 vector_len / codebook_size 时给出明确错误。"""
        result = EncodedResult(
            tensors={"weight_index": torch.zeros(1, dtype=torch.uint8)},
            rebuilt=torch.zeros(OUT, IN),
            config=create_encoder("test-half").config,
        )

        with pytest.raises(TypeError, match="vector_len"):
            VptqQuantizer(create_encoder("test-half")).build_module(result, nn.Linear(IN, OUT))

    def test_empty_tensors_means_bf16_fallback(self):
        result = EncodedResult(tensors={}, rebuilt=torch.zeros(OUT, IN), config=create_encoder("test-half").config)

        assert VptqQuantizer(create_encoder("test-half")).build_module(result, nn.Linear(IN, OUT)) is None
