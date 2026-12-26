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

``nn.Linear`` 的量化流程：形状自适应 → 编码器算码本 → 装配 → 写回，整批进行——
一层里同形状的 Linear 合成一批交给编码器，再逐个装回原位。

分工刻意如此：

  * :class:`~.encoder_base.Encoder` **只算码本**：输入一批 ``(W, X)``，输出一批
    :class:`~.encoder_base.EncodedResult`（张量 + 重建权重）。它不 import
    ``quantization_schema``，也不知道模块长什么样。
  * 本类的 :meth:`VptqQuantizer.build_module` 负责**装配**：把产物包成
    ``W2A8VptqFakeQuantLinear``，或返回 ``None`` 表示 bf16 回退。

装配放在这里是因为它只取决于**落盘格式与 IR**，与"用哪种方法求码本"正交：
换一套码本算法不需要改本文件，换一份 IR 也不需要改编码器。

本包只处理权重：不对激活做任何量化/校准，也不暴露激活口径配置。激活侧的口径
由 IR 自行决定（W2A8 的 A8 是动态激活，见 :class:`W2A8VptqFakeQuantLinear`）。

写回有两种形态，都由产物本身决定：

  * 码本模式：``EncodedResult.tensors`` 非空 → 装成 IR 并替换模块；
  * bf16 直通：``tensors`` 为空 → 把 ``rebuilt`` 拷回原 ``nn.Linear``。
"""

from typing import Dict, Iterable, List, Optional, Tuple

import os

import torch
from torch import nn

from msmodelslim.utils.logging import get_logger

from .encoder_base import EncodedResult, Encoder

#: 单次合批编码的矩阵个数上限。默认 **32**，与 W2A8 ``EXPERT_BATCH`` 一致。
#:
#: 为什么必须与 W2A8 相同：``build_hinv`` 的阻尼 ``mu = d.mean()`` 是**整批一个标量**，
#: 批组成变了 mu 就变，U 随之改变，最终码字会翻转。实测 B=1 时两侧 nrmse 为 0，
#: B=4~32 时跳到 8%~10%，所以批大小属于"结果口径"而非性能参数。
#:
#: 显存代价：4096 维 H 的 fp32 工作区约 ``B*I*I*4`` 字节，B=32 时约 2.1GB，加上
#: k-means 距离张量，910B4(32GB) 上单卡跑 4096 维专家可能 OOM。显存不足时可
#: ``MMS_VPTQ_ENCODE_BATCH=8`` 调小——注意这会改变产物数值，仅用于冒烟验证。
_ENCODE_BATCH = int(os.environ.get("MMS_VPTQ_ENCODE_BATCH", "32"))


def _free_device_cache() -> None:
    """编码批次之间归还显存。

    910B4 单卡只有 32GB。一层 256 个专家 Linear 的位运算全部落在 AICPU，
    显存碎片会随批次数累积，实测到第 35 层触发 OOM，进而导致 AICPU
    算子超时整组退出。每批结束后显式同步并释放，把峰值压回单批水平。
    """
    try:
        if torch.npu.is_available():
            torch.npu.synchronize()
            torch.npu.empty_cache()
    except Exception:  # nosec B110
        pass


class VptqQuantizer:
    """把任意 :class:`Encoder` 的码本装配成 IR，应用到一个个 ``nn.Linear`` 上。"""

    def __init__(self, encoder: Encoder) -> None:
        if not isinstance(encoder, Encoder):
            raise TypeError(f"VptqQuantizer 需要 Encoder，收到 {type(encoder).__name__}")
        self.encoder = encoder

    @torch.no_grad()
    def quantize(
        self,
        root: nn.Module,
        targets: Iterable[Tuple[str, Optional[torch.Tensor]]],
        *,
        hessians: Optional[Dict[str, Optional[torch.Tensor]]] = None,
    ) -> None:
        """量化 ``root`` 下的一批 Linear 并把结果写回模型。

        root:    当前层的根模块（量化器按 ``rel_name`` 定位并替换子模块）。
        targets: ``[(rel_name, activation), ...]``，``rel_name`` 为相对 ``root`` 的
                 点分名（空串表示 ``root`` 自身），``activation`` 为该 Linear 的
                 输入激活 ``[N, I]``。
        hessians: 可选的 ``{rel_name: H}`` 预聚合 Hessian 映射（多卡 shared 单元
                 经 all_reduce 汇总后的全量校准统计）。传入时编码器使用给定
                 Hessian 代替本地激活构造 Hessian，``activation`` 可不传。

        同形状的按 ``_ENCODE_BATCH`` 合批编码：每个矩阵的码本互相独立，合批只影响
        求解效率（省掉逐矩阵的 kernel 启动与同步），结果逐位相同。
        """
        pending: Dict[Tuple[int, int], List[Tuple[str, nn.Linear, torch.Tensor]]] = {}
        for rel_name, activation in targets:
            linear = root.get_submodule(rel_name) if rel_name else root
            if not isinstance(linear, nn.Linear):
                raise TypeError(f"{rel_name or '<root>'}: 量化对象不是 nn.Linear")

            out_features, in_features = linear.weight.shape

            config = self.encoder.adapted_config(out_features, in_features)
            if config is None:
                raise ValueError(
                    f"{rel_name or '<root>'}: 形状 [{out_features}, {in_features}] 无法被 {self.encoder.describe()} "
                    "的 W2A8 落盘协议表达（要求 in_features 能被 tile_in 与索引分块宽 16 整除、"
                    "out_features 能被 tile_out 候选整除、且 pack_spec 校验通过），"
                    "请在编码前调整矩阵形状或从 include 中排除该模块"
                )
            if activation is not None and activation.numel() == 0:
                # 空张量等价于"没有激活"，统一收敛到 None
                activation = None
            if config is not self.encoder.config:
                get_logger().info("%s: 自适应配置 %s", rel_name, self.encoder.describe(config))
            # 同形状必然得到同一份自适应配置，因此按 [O, I] 分组即可
            # 注: 不在此处转 fp32。整层数百个单元的 fp32 副本同时常驻会挤爆显存,
            # 改为在下方按批即时转换, 峰值只与 _ENCODE_BATCH 有关。
            #
            # ``activation is None`` 表示"该专家未被校准语料路由命中"，不是"缺数据"：
            # 与 W2A8 的空 mask 一致，编码器按零 Hessian 求解码本（GPTQ 无补偿），
            # 仍要落成量化 IR，否则这些专家的精度口径会与同层其他专家不一致。
            pending.setdefault((out_features, in_features), []).append((rel_name, linear, activation))

        for group in pending.values():
            config = self.encoder.adapted_config(*group[0][1].weight.shape)
            for start in range(0, len(group), _ENCODE_BATCH):
                chunk = group[start : start + _ENCODE_BATCH]
                refs = [item[1].weight.detach().to(torch.float32) for item in chunk]
                # 激活保持 CPU 原样传入：编码器内部按 ``w.device`` 统一搬运，这里再搬
                # 一次既多余（CPU→设备→设备），又会因跨设备 ``.to()`` 每次新建张量而
                # 使"w1/w3 共享同一份输入"的对象身份断裂，Hessian 去重随之失效。
                acts = [item[2] for item in chunk]
                hs = None
                if hessians is not None:
                    hs = [hessians[item[0]] for item in chunk]
                if hs is None:
                    results = self.encoder.encode(refs, acts, config)
                else:
                    results = self.encoder.encode(refs, acts, config, hessians=hs)
                del refs, acts
                if hs is not None:
                    del hs
                for (rel_name, linear, _), result in zip(chunk, results):
                    module = self.build_module(result, linear)
                    if module is None:
                        linear.weight.data.copy_(result.rebuilt.to(linear.weight.dtype))
                    else:
                        self._replace(root, rel_name, module)
                del results
                _free_device_cache()

    # ------------------------------------------------------------ 装配
    def build_module(self, result: EncodedResult, reference: nn.Module) -> Optional[nn.Module]:
        """把编码产物装配成 :class:`W2A8VptqFakeQuantLinear`。

        两种形态都由产物本身决定：

          * ``result.tensors`` 非空 → 码本模式，装成量化 IR；
          * ``result.tensors`` 为空 → 没有可落盘结构（bf16 直通），返回 ``None``，
            调用方据此把 ``result.rebuilt`` 写回原 ``nn.Linear``。
        """
        if not result.tensors:
            return None

        cfg = result.config
        vector_len = getattr(cfg, "vector_len", None)
        codebook_size = getattr(cfg, "codebook_size", None)
        if vector_len is None or codebook_size is None:
            raise TypeError(f"{type(cfg).__name__} 缺少 vector_len / codebook_size，无法装配 W2A8VptqFakeQuantLinear")

        import msmodelslim.core.quantization_schema as qir  # 运行期导入：仅码本模式需要

        bias = None
        if getattr(reference, "bias", None) is not None:
            bias = reference.bias.data
        return qir.W2A8VptqFakeQuantLinear(
            result.tensors["weight_index"],
            result.tensors["weight_codebook"],
            result.tensors["weight_scale"],
            bias=bias,
            vector_len=vector_len,
            codebook_size=codebook_size,
        )

    @staticmethod
    def _replace(root: nn.Module, rel_name: str, module: nn.Module) -> None:
        """把量化后的模块挂回原位。"""
        parent_rel, _, attr = rel_name.rpartition(".")
        parent = root.get_submodule(parent_rel) if parent_rel else root
        setattr(parent, attr or rel_name, module)
