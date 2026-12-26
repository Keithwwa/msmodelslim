#!/usr/bin/env python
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

W2A8 伪量化 IR：权重为 VPTQ 2bit 码本索引，激活固定为 MXFP8 per-block 动态量化。

一个 W2A8 权重由三个张量完整描述：
    weight_index    [Tb, K/16, 16, n_b]     uint8        每字节两个 4bit 码字编号
    weight_codebook [Tb, nt, K, V]          uint8/E4M3   位码（tile 共享码本，兼容视图 [nt, Tb, K*V]）
    weight_scale    [O]                     float32      行尺度 s_v

重建：W[o, j] = s_v[o] * codebook[o//tile_out, j//tile_in, k(o, j), v]，
再按 perm 把编码列 j 还原到原始输入列 perm[j]（无置换时为恒等）。
其中 tile_out / tile_in 不在描述文件里，由索引/码本形状在加载侧推断。

A8 是**动态激活**，不是可选开关：AscendV1 的 ``W2A8`` 只描述权重三件套，
激活侧的量/反量化参数由部署时现算，既不需要校准、也不进落盘产物。
因此本 IR 的 ``forward`` 自己完成激活伪量化——如果这里省掉，
"量化时按 W2A8 报数、实际跑的是 W16A16" 就会变成一件没人能发现的事。

激活口径固定为 ``mxfp8 / per_block / 对称 / minmax``（块宽 32 的 MX 共享指数，
与 ``linear_quant`` 走 mxfp8 激活时同口径），不提供配置入口。
"""
# pylint: disable=consider-using-from-import

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from msmodelslim.core.quantization_schema.auto import AutoFakeQuantActivation, AutoFakeQuantLinear
from msmodelslim.core.quantization_schema.const import mxfp8_per_block_sym
from msmodelslim.core.quantization_schema.qal import QParam
from msmodelslim.utils.logging import logger_setter


@logger_setter()
class W2A8VptqFakeQuantLinear(AutoFakeQuantLinear):
    """W2A8（VPTQ 2bit 码本权重）伪量化 IR。

    Args:
        weight_index:    [Tb, K/16, 16, n_b] uint8，4bit 码字索引打包
        weight_codebook: [Tb, nt, K, V] 或兼容视图 [Tb, nt, K*V] uint8 / E4M3 位码
        weight_scale:    [O] float32，行尺度
        bias:            可选偏置，保持原精度
        perm:            可选 [I] int32，编码列 -> 原始输入列；None 表示恒等
        vector_len:      向量长度 V（形状无法反推，必须显式随 IR 传递）
        codebook_size:   码字数 K；缺省从码本形状推断（4D 取倒数第二维，3D 取末维 // V）
    """

    def __init__(
        self,
        weight_index: torch.Tensor,
        weight_codebook: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        perm: Optional[torch.Tensor] = None,
        vector_len: int = 2,
        codebook_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        # 激活口径固定为 MXFP8 per-block（块宽 32、MX 共享指数）。它不需要落盘
        # scale：每个 block 的共享指数在部署时现算，因此"量化侧看到的离散化"
        # 与"部署侧看到的一致"。
        self.x_q_scheme = mxfp8_per_block_sym
        self._x_block_quantizer = None
        if weight_index.dim() != 4:
            raise ValueError(f"W2A8 weight_index 须为 [Tb,K/16,16,n_b]，实际 {tuple(weight_index.shape)}")
        if weight_codebook.dim() not in (3, 4):
            raise ValueError(
                f"W2A8 weight_codebook 须为 [Tb,nt,K,V] 或 [Tb,nt,K*V]，实际 {tuple(weight_codebook.shape)}"
            )
        # 码本结构元信息：形状本身无法唯一分离 (K, V)，必须显式随 IR 传递，
        # 否则换了 vector_len 之后 from_ir 会按默认值解错。
        self.vector_len = int(vector_len)
        if self.vector_len <= 0:
            raise ValueError(f"W2A8 vector_len 须为正，实际 {self.vector_len}")
        if codebook_size is None:
            if weight_codebook.dim() == 4:
                # 规范布局 [Tb, nt, K, V]：K 在倒数第二维，末维是 V
                inferred_k = int(weight_codebook.shape[-2])
            else:
                # 兼容布局 [Tb, nt, K*V]：末维为 K*V
                kv = int(weight_codebook.shape[-1])
                if kv % self.vector_len:
                    raise ValueError(f"W2A8 码本末维 {kv} 无法被 vector_len={self.vector_len} 整除")
                inferred_k = kv // self.vector_len
            self.codebook_size = inferred_k
        else:
            self.codebook_size = int(codebook_size)
        if self.codebook_size <= 0:
            raise ValueError(f"W2A8 codebook_size 须为正，实际 {self.codebook_size}")
        self.weight_index = nn.Parameter(weight_index.detach().to(torch.uint8), requires_grad=False)
        # 码本可能是 E4M3（规范交付 dtype）或 uint8 位码，两者只能按字节视图互转，
        # 不能用 .to() 做数值转换，否则会破坏原始位模式。
        _cb = weight_codebook.detach()
        if _cb.dtype == torch.float8_e4m3fn:
            _cb = _cb.view(torch.uint8)
        _cb = _cb.to(torch.uint8)
        # 统一成规范布局 [Tb, nt, K, V]，兼容视图 [Tb, nt, K*V] 在此展开
        if _cb.dim() == 3:
            _cb = _cb.reshape(*_cb.shape[:-1], self.codebook_size, self.vector_len).contiguous()
        self.weight_codebook = nn.Parameter(_cb, requires_grad=False)
        self.weight_scale = nn.Parameter(weight_scale.detach().float().reshape(-1), requires_grad=False)
        self.bias = nn.Parameter(bias.detach(), requires_grad=False) if bias is not None else None
        # 输入列置换：None 表示恒等。索引/码本是按置换后的列序打包的，
        # 解码方必须据此还原；它不能丢，因此作为 IR 的一等字段随产物落盘。
        self.perm = (
            nn.Parameter(perm.detach().to(torch.int32).reshape(-1), requires_grad=False) if perm is not None else None
        )
        self._weight_cache: Optional[torch.Tensor] = None

    @property
    def out_features(self) -> int:
        return int(self.weight_scale.numel())

    @property
    def in_features(self) -> int:
        """索引 [Tb, I//16, 16, n_b] 的输入维：输入分块数 × 块宽。"""
        return int(self.weight_index.shape[-3]) * int(self.weight_index.shape[-2])

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        """load_state_dict 更换权重后清理反量化缓存，避免同设备继续返回旧权重。"""
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._weight_cache = None

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """反解出 [O, I] 稠密权重（fp32），按需缓存。

        索引/码本是按 `perm` 后的列序打包的，返回前必须还原到原始输入列序，
        否则 bf16 回退路径（本 IR 的 forward）会与前向语义错位。
        """
        if self._weight_cache is None or self._weight_cache.device != self.weight_index.device:
            from msmodelslim.core.quantization_algorithm.vptq.pack import (
                unpack_vptq_2bit,
            )  # 运行期导入，避免 ir -> core 的环

            w = unpack_vptq_2bit(self.weight_index.data, self.weight_codebook.data, vector_len=self.vector_len)
            w = w * self.weight_scale.data.view(-1, 1)
            if self.perm is not None:
                w = w[:, torch.argsort(self.perm.data)]
            self._weight_cache = w
        return self._weight_cache if dtype is None else self._weight_cache.to(dtype)

    def clear_cache(self) -> None:
        """丢弃反量化缓存。

        该缓存是普通属性（非 Parameter / buffer），``module.to('meta')`` 不会迁移或释放
        它。逐层 hydrate 的推理里若不主动清理，每层都会在设备上残留一份稠密权重，
        累积十几层后即耗尽 HBM。
        """
        self._weight_cache = None

    def fake_quant_activation(self, x: torch.Tensor) -> torch.Tensor:
        """对激活做 MXFP8 per-block 动态伪量化/反量化（等价于部署时的 A8 输入）。

        量化参数只由当前激活自己决定，因此这里逐次现算，不缓存、不跨 batch 聚合
        ——这正是它不需要校准数据的原因。块量化直接复用 scheme 在注册表里对应的
        :class:`AutoFakeQuantActivation`，与 ``linear_quant`` 走 mxfp8 激活时是
        同一份实现——两处各写一遍 block 量化，块边界或共享指数的算法一改就会分叉。
        """
        quantizer = self._x_block_quantizer
        if quantizer is None:
            quantizer = AutoFakeQuantActivation.create(QParam(scheme=self.x_q_scheme, ext={"axes": -1}))
            # 绕过 nn.Module.__setattr__：块量化器不是 IR 的一部分，注册成子模块会让
            # saver 的 named_modules 遍历多出一个无落盘映射的节点。
            object.__setattr__(self, "_x_block_quantizer", quantizer)
        return quantizer(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.dequantize_weight(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(self.fake_quant_activation(x), weight, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, quant=W2A8, "
            f"act={self.x_q_scheme.dtype.value}/{self.x_q_scheme.scope.value}"
        )
