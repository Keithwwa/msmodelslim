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

W2A8 量化（可扩展的编码器族）。

  processor.py        VptqProcessor / VptqProcessorConfig（逐层调度，yaml `type: vptq`）
  quantizer.py        VptqQuantizer（自适应 → 编码 → 装配 IR → 写回；装配逻辑在此）
  encoder_base.py     Encoder / EncodedResult + 编码器注册表
  encoder.py          VptqEncoder（VPTQ 实现：只产码本三件套，注册名 "vptq"）
  encoder_config.py   VptqTileSpec / VptqEncoderConfig / VptqPackSpec（落盘编解码共享规格）+ 内部默认参数
  pack.py             W2A8 4bit 索引打包 / 反解 / 形状推断（与解码共用 VptqPackSpec）
  vptq_ops.py         VPTQ 算法算子（E4M3 网格质心 + GPTQ 列反馈）

不同码本算法的差异**只**在 :meth:`Encoder.encode` 这一段——编码器不碰 IR、不碰
``nn.Module``，产物 → 模块的装配固定在 :meth:`VptqQuantizer.build_module` 里。
接入一套新算法：

  1. 写 ``MyEncoder(Encoder)``：实现 ``encode``，返回 ``EncodedResult``
     （``tensors`` 为空表示没有可落盘结构，quantizer 会走 bf16 回退）；配置是
     它自己的对象（VPTQ 是 pydantic 模型，构造阶段校验），不继承任何公共基类；
  2. 模块里加 ``@register_encoder("my_algo")``；
  3. yaml 写 ``encoder: my_algo``。

前置的旋转阶段（Hadamard / 随机置换）复用现有 ``quantization_algorithm.quarot``，
本包只负责"旋转之后怎么编码"。新算法若产物结构不同，需要同步新增对应的 schema IR
与 format 读写实现；若只是同一 IR 换了编码求解方式，则只改本包即可。
"""

__all__ = [
    "EncodedResult",
    "Encoder",
    "VptqEncoded",
    "VptqEncoder",
    "VptqEncoderConfig",
    "VptqPackSpec",
    "VptqProcessor",
    "VptqProcessorConfig",
    "VptqQuantizer",
    "available_encoders",
    "create_encoder",
    "register_encoder",
]

from .encoder_base import (
    EncodedResult,
    Encoder,
    available_encoders,
    create_encoder,
    register_encoder,
)
from .encoder import VptqEncoded, VptqEncoder
from .encoder_config import VptqEncoderConfig, VptqPackSpec
from .processor import VptqProcessor, VptqProcessorConfig
from .quantizer import VptqQuantizer
