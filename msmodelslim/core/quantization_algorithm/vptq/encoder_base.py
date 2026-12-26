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

编码器抽象基类：**一个编码器 = 一次编码**。

:meth:`Encoder.encode` 的输入是**一批同形状矩阵**（单个矩阵就是长度为 1 的批）：
码本逐矩阵独立求解，合批只把算子喂胖，不改变任何矩阵的结果。因此编码入口只有
一个，不存在"单个 / 批量"两套名字。

不同码本算法的差异**全部**落在"给定 ``(W, X)`` 怎么求码本、怎么重建"这一段，即
:meth:`Encoder.encode`。所以 :class:`Encoder` 只回答一个问题："这批矩阵的码本
长什么样"，不产出模块、不碰 ``nn.Module``、不 import 任何 IR 类型。

"产物怎么变成模块、怎么替换进模型"是装配问题，和码本算法无关，统一放在
:class:`~.quantizer.VptqQuantizer` 里——它认识 ``W2A8VptqFakeQuantLinear``，
编码器不认识。

两个对象的分工：

  * :class:`EncodedResult` —— 一次编码的产物（张量 + 重建权重 + 生效配置）；
  * :class:`Encoder`       —— 把 ``(W, X)`` 变成 :class:`EncodedResult`，到此为止。

配置**刻意不抽象**：每个算法族用自己的配置对象（VPTQ 用
:class:`~.encoder_config.VptqEncoderConfig`），基类只在 ``self.config`` 上做两件事
——原样返回，或者按形状换成降级副本（``adapted_config``）。接新算法不必先继承一个
"配置基类"，只要提供一个能自己判断形状的配置对象。

命名说明：本包只做**编码**侧，解码在 ``quantization_format`` 里，因此抽象只到
``Encoder`` 为止，不引入"编解码器"这类同时覆盖两个方向的概念。

注意这里**没有** ``nn.Linear`` 之外的模型知识：编码器不遍历模型、不判断层名、
不决定谁被量化，那是 processor 的事。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Dict, List, Optional, Sequence, Tuple, Type

import torch


@dataclass
class EncodedResult:
    """一个 ``nn.Linear`` 的编码产物。

    tensors: 需要随 checkpoint 落盘的张量，键名由算法族自己定义。
             空字典表示"没有可落盘的结构"，调用方应回退到写回重建权重。
    rebuilt: ``[O, I]`` 重建权重（fp32），用于误差统计与 bf16 回退。
    config:  本次编码实际生效的配置对象（算法族自己的类型，可能已按形状降级）。
    stats:   不参与落盘的附加信息（误差、命中率等），仅用于日志与消融。
    """

    tensors: Dict[str, torch.Tensor]
    rebuilt: torch.Tensor
    config: Any
    stats: Dict[str, Any] = field(default_factory=dict)


class Encoder(ABC):
    """权重编码器抽象基类：**只负责算码本**。

    子类只需实现 :meth:`encode`，把一批 ``(W, X)`` 变成一批 :class:`EncodedResult`；
    ``adapted_config`` / ``describe`` 都有默认实现，只在算法族有额外语义时覆盖。

    配置是**实例属性**（``self.config``），类型由子类自己决定——基类不定义配置基类，
    也不假设它有哪些方法，因此不同算法族的配置对象可以长得完全不一样。

    刻意**不**提供 ``build_module``：产物 → IR 的装配是 schema 层的事，与"用哪种
    方法求码本"正交，统一放在 :class:`~.quantizer.VptqQuantizer` 里。编码器因此
    不依赖 ``quantization_schema``，换算法时也不用关心 IR 类型。

    构造约定：必须能**无参构造**（配置参数各有默认值）。注册表按名字实例化时
    不传任何参数，因此默认值决定了 yaml 不暴露任何超参时的行为。
    """

    name: ClassVar[str] = ""

    def __init__(self, config: Any) -> None:
        self.config = config

    # ------------------------------------------------------------ 必须实现
    @abstractmethod
    def encode(
        self,
        weights: Sequence[torch.Tensor],
        activations: Sequence[Optional[torch.Tensor]],
        config: Optional[Any] = None,
        hessians: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> List[EncodedResult]:
        """编码一批**同形状**的 ``[O, I]`` 权重，返回等长产物列表。

        weights / activations 一一对应且长度相同；按形状分组是调用方（quantizer）
        的事，编码器不替调用方拆分。单个矩阵传 ``[w]`` / ``[x]`` 即可。不做任何
        模块变换。算法本身逐矩阵求解时，实现里自行循环即可（批量只是让算子变胖）。

        hessians 可选：与 weights 一一对应的预聚合 Hessian（如多卡 all_reduce 后的
        全量校准统计）；给定时代替由 ``activations`` 现算的 ``XᵀX``。
        """

    # ------------------------------------------------------------ 默认实现
    def adapted_config(self, out_features: int, in_features: int) -> Optional[Any]:
        """形状自适应后的配置；``None`` 表示该矩阵形状无法被协议表达（调用方应报错）。

        默认实现不降级：原样返回 ``self.config``。需要按形状换 tile / group 的
        算法族覆盖本方法（VPTQ 交给 ``VptqEncoderConfig.adapted_to``）。
        """
        return self.config

    def describe(self, config: Optional[Any] = None) -> str:
        """一行可读描述，用于日志。默认只给注册名。"""
        return self.name


# ---------------------------------------------------------------- 注册表
# 刻意不用 QABCRegistry：那套按 "ABC + dispatch_key" 分派，适合 IR 这种"类型即键"
# 的场景；编码器是**用户可见的字符串**（yaml 的 encoder 字段），需要"列出全部可用
# 名字 + 拼错时给出候选"的错误信息，用一张普通字典更直接。
#
# 注册时机：实现模块在 import 时自我注册（见 encoder.py 的装饰器）。因此只要从
# ``vptq`` 包入口使用，注册表就是完整的。
_ENCODERS: Dict[str, Type[Encoder]] = {}


def register_encoder(name: str) -> Callable[[Type[Encoder]], Type[Encoder]]:
    """把实现类登记到 ``name`` 下。

    用法::

        @register_encoder("vptq")
        class VptqEncoder(Encoder): ...
    """
    key = (name or "").strip().lower()
    if not key:
        raise ValueError("编码器注册名不能为空")

    def decorator(cls: Type[Encoder]) -> Type[Encoder]:
        if not issubclass(cls, Encoder):
            raise TypeError(f"{cls.__name__} 必须继承 Encoder")
        exists = _ENCODERS.get(key)
        if exists is not None and exists is not cls:
            raise ValueError(f"编码器名 {key!r} 已被 {exists.__name__} 占用")
        cls.name = key
        _ENCODERS[key] = cls
        return cls

    return decorator


def available_encoders() -> Tuple[str, ...]:
    """已注册的编码器名（排序后），用于错误提示与文档生成。"""
    return tuple(sorted(_ENCODERS))


def create_encoder(name: str = "vptq", **kwargs: Any) -> Encoder:
    """按名字构造编码器；``kwargs`` 透传给实现类的构造函数。

    实现类必须能无参构造（配置有默认值），因此 ``create_encoder()`` 等价于
    "用出厂配置"，这也是 yaml 不暴露超参时的路径。
    """
    key = (name or "vptq").strip().lower()
    cls: Optional[Type[Encoder]] = _ENCODERS.get(key)
    if cls is None:
        known = ", ".join(available_encoders()) or "<空>"
        raise ValueError(f"未注册的编码器 {name!r}；可用: {known}")
    return cls(**kwargs)
