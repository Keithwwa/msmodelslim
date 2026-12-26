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

VPTQ 编码器：把 ``(W, X)`` 编码成码本三件套。

职责边界：本类**只做权重编码**——输入一批同形状的 ``[O, I]`` 权重与各自的校准
激活，输出等长产物（码本三件套 + 重建权重）。把产物包装成量化模块、替换进模型、
写回原 ``nn.Linear``，都是 :class:`~.quantizer.VptqQuantizer` 的事。

算法流程与 ``W2A8/stageC_vptq/vptq_quantize.quantize_layer`` 逐段对应，区别只在
原算法是"逐专家循环"，这里是"按形状合批一次喂给算子"，数值结果逐位相同：

  1. 行归一 ``s_v = absmax/448``                —— :meth:`VptqEncoder._row_normalize`
  2. 逐矩阵 ``H = X_eᵀ X_e``（共享输入去重）     —— :meth:`VptqEncoder._hessians`
  3. 列尺度（可关）+ 阻尼 Cholesky 求 ``H⁻¹``     —— :meth:`VptqEncoder._column_scale`
                                                    :meth:`VptqEncoder._hessian_inverse`
  4. tile k-means + 两轮列反馈（一次吃整批）      —— :meth:`VptqEncoder._solve`
  5. 乘回 ``s_v``、拆包成三件套                  —— :meth:`VptqEncoder._assemble`

算法本体（k-means / GPTQ 列反馈 / E4M3 网格质心）在 ``vptq_ops`` 里，打包在 ``pack`` 里。
本文件只负责把框架给的 ``(W, X)`` 组织成算子需要的形状，再把结果拆回产物。

本类是 :class:`~.encoder_base.Encoder` 的一个实现，通过 ``@register_encoder("vptq")``
登记。接入另一套算法时**不要改本文件**：另写一个继承 ``Encoder`` 的子类即可，
quantizer 与 processor 都只依赖抽象基类。
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from . import vptq_ops
from . import encoder_config as config_module
from .encoder_base import EncodedResult, Encoder, register_encoder
from .encoder_config import (
    ALPHA,
    DEFAULT_ENCODER_CONFIG,
    ENABLE_NORM,
    ROUNDS,
    ROW_NORM,
    SAVE_MODE,
    VptqEncoderConfig,
)

#: 行归一的分母：E4M3 的有限最大值，归一后落在 E4M3 可表示区间内。
ROW_NORM_DENOM = 448.0

#: 产物形态：``codebook`` 输出三件套；``bf16`` 只输出重建权重（仅调试用）。
SAVE_MODE_CODEBOOK = "codebook"
SAVE_MODE_BF16 = "bf16"


@dataclass(frozen=True)
class _Hessians:
    """一批矩阵的 Hessian。

    batch:  ``[B, I, I]``，按样本顺序展开，逐矩阵分解时直接使用。
    unique: ``[U, I, I]``，按输入对象身份去重后的 Hessian，共享输入只分解一次。
    order:  ``[B]``，每个样本对应的 ``unique`` 下标；无需去重时两者均为 ``None``。
    """

    batch: torch.Tensor
    unique: Optional[torch.Tensor] = None
    order: Optional[torch.Tensor] = None


@dataclass
class VptqEncoded(EncodedResult):
    """一个 Linear 的编码产物（:class:`EncodedResult` 的 VPTQ 具名别名）。

    tensors: 需要随 checkpoint 落盘的张量（``weight_index`` / ``weight_codebook``
             / ``weight_scale``）；bf16 模式下为空。
    rebuilt: [O, I] fp32 重建权重，用于误差统计与 bf16 回退。
    config:  本次编码实际生效的配置（含形状自适应后的 tile / group）。
    """


@register_encoder("vptq")
class VptqEncoder(Encoder):
    """VPTQ 编码器：tile 共享码本 + Hessian 加权列反馈。

    对外只有 :meth:`encode` 一个算法入口：给定权重与校准激活，返回
    :class:`VptqEncoded`。它不感知 ``nn.Module``，也不知道产物最终挂在哪里——
    装配是 :class:`~.quantizer.VptqQuantizer` 的事。
    """

    def __init__(
        self,
        config: VptqEncoderConfig = DEFAULT_ENCODER_CONFIG,
        *,
        rounds: int = ROUNDS,
        save_mode: str = SAVE_MODE,
        row_norm: bool = ROW_NORM,
        enable_norm: bool = ENABLE_NORM,
        alpha: float = ALPHA,
    ) -> None:
        super().__init__(config)
        self.rounds = rounds
        self.save_mode = save_mode
        self.row_norm = row_norm
        self.enable_norm = enable_norm
        self.alpha = alpha

    # ------------------------------------------------------------ 配置
    @staticmethod
    def _as_vptq_config(config: Any) -> VptqEncoderConfig:
        """把基类上的配置对象收窄回本算法族的具体类型。"""
        if not isinstance(config, VptqEncoderConfig):
            raise TypeError(
                f"VptqEncoder 需要 VptqEncoderConfig，收到 {type(config).__name__}；"
                "接入其它算法请继承 Encoder 并提供自己的配置对象"
            )
        return config

    def adapted_config(self, out_features: int, in_features: int) -> Optional[VptqEncoderConfig]:
        """按矩阵形状降级（tile_out / group），无法支持时返回 ``None``。"""
        return self.config.adapted_to(out_features, in_features)

    def describe(self, config: Optional[Any] = None) -> str:
        return self._as_vptq_config(self.config if config is None else config).describe()

    # ------------------------------------------------------------ 编码
    @torch.no_grad()
    def encode(
        self,
        weights: Sequence[torch.Tensor],
        activations: Sequence[Optional[torch.Tensor]],
        config: Optional[Any] = None,
        hessians: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> List[VptqEncoded]:
        """一次编码：一批同形状 ``[O, I]`` 权重 + 各自输入激活 → 等长产物列表。

        weights:     同形状权重序列，``[O, I]``，任意浮点 dtype。
        activations: 与 weights 一一对应的输入激活 ``[N_i, I]``；``None`` 表示该矩阵
                     未被校准语料路由命中，按零 Hessian 处理（与 W2A8 ``mask[:, e]``
                     为空时的行为一致）：码本仍按 COO 点云拟合，GPTQ 侧无补偿。
        config:      本次编码使用的配置；缺省取编码器自带配置。
        hessians:    可选的预聚合 Hessian 序列（与 weights 一一对应），用于多卡
                     shared 单元汇总全量校准统计后编码；给定时代替本地激活现算的
                     ``XᵀX``。

        单个矩阵是长度为 1 的批。产物形态由 ``save_mode`` 决定，不做任何模块变换。
        """
        cfg = self._as_vptq_config(self.config if config is None else config)
        self._validate(weights, activations)
        # 编码前按打包协议校验矩阵形状对齐（tile_out/tile_in 与索引分块宽），
        # 与 VptqEncoderConfig.supports / adapted_to、pack_vptq_2bit 共用同一份检查。
        out_features, in_features = (int(v) for v in weights[0].shape)
        cfg.check_shape(out_features, in_features)

        w = torch.stack([t.detach().to(torch.float32) for t in weights])  # [B, O, I]
        scale, wn = self._row_normalize(w)
        hs = self._hessians(activations, w.shape[-1], w.device, hessians=hessians)
        hd_raw = hs.batch.diagonal(dim1=1, dim2=2)
        col_s, km_hd = self._column_scale(wn, hd_raw)
        u = self._hessian_inverse(hs, col_s)
        what, packed = self._solve(wn, km_hd, col_s, u, cfg)
        return self._assemble(what, packed, scale, cfg)

    # ------------------------------------------------------------ 各阶段
    @staticmethod
    def _validate(weights: Sequence[torch.Tensor], activations: Sequence[Optional[torch.Tensor]]) -> None:
        """入口校验：非空、等长、同形状。激活允许为 ``None``（零 Hessian）。"""
        if not weights:
            raise ValueError("encode 需要至少一个权重")
        if len(weights) != len(activations):
            raise ValueError("weights 与 activations 数量必须一致")
        shape = tuple(weights[0].shape)
        for weight in weights:
            if tuple(weight.shape) != shape:
                raise ValueError(f"encode 只接受同形状的一批权重：{shape} 与 {tuple(weight.shape)} 混在一起")

    def _row_normalize(self, w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """行归一：``s_v = absmax/448``，把权重压进 E4M3 可表示区间。"""
        if self.row_norm:
            scale = w.abs().amax(dim=2, keepdim=True) / ROW_NORM_DENOM  # [B, O, 1]
        else:
            scale = torch.ones(w.shape[0], w.shape[1], 1, dtype=torch.float32, device=w.device)
        return scale, w / scale

    def _hessians(
        self,
        activations: Sequence[Optional[torch.Tensor]],
        in_features: int,
        device: torch.device,
        hessians: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> _Hessians:
        """逐矩阵 ``H = X_eᵀ X_e``。

        同一份输入对象喂给多个 Linear（专家 w1/w3 共享 x）时 Hessian 完全相同，
        这里按对象身份只算一次，分解阶段也据此去重，专家层能省掉三分之一的分块
        Cholesky。各专家的 token 数不同，``XᵀX`` 本身无法合并。

        ``None`` 的激活表示该专家未被路由命中，对应全零 Hessian：``build_hinv`` 会把
        整条对角视为死列并置零/置一，GPTQ 反馈项随之为零，与 W2A8 的空 mask 一致。

        ``hessians`` 给定时直接使用预聚合 Hessian（如多卡 shared 单元 all_reduce 汇总
        全量校准统计的结果），不再从本地激活计算 ``XᵀX``。
        """
        if hessians is not None:
            if len(hessians) != len(activations):
                raise ValueError("hessians 与 activations 数量必须一致")
            shared = []
            for h in hessians:
                if h is None or h.numel() == 0:
                    shared.append(torch.zeros(in_features, in_features, device=device, dtype=torch.float32))
                else:
                    shared.append(h.to(device=device, dtype=torch.float32))
            return _Hessians(batch=torch.stack(shared))

        unique: Dict[int, torch.Tensor] = {}
        shared: List[torch.Tensor] = []
        has_zero = False
        for act in activations:
            if act is None or act.numel() == 0:
                has_zero = True
                shared.append(torch.zeros(in_features, in_features, device=device, dtype=torch.float32))
                continue
            key = id(act)
            if key not in unique:
                x = act.to(device=device, dtype=torch.float32)
                unique[key] = x.t() @ x
            shared.append(unique[key])
        batch = torch.stack(shared)  # [B, I, I]
        # 去重分解要求"每个样本都命中某个唯一 Hessian"。有零 Hessian 时无法用
        # index_select 表达，退回整批分解（零矩阵的死列处理在 build_hinv 内）。
        if has_zero or len(unique) == len(activations):
            return _Hessians(batch=batch)
        keys = list(unique)  # dict 保序 = 首次出现的顺序
        order = torch.tensor([keys.index(id(act)) for act in activations], device=device)
        return _Hessians(batch=batch, unique=torch.stack([unique[key] for key in keys]), order=order)

    def _column_scale(self, wn: torch.Tensor, hd_raw: torch.Tensor) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """可选列尺度 ``s_j``（交付口径关闭）；k-means 用 ``s_j²·diag(H)`` 加权。"""
        if not self.enable_norm:
            return None, hd_raw
        col_s = vptq_ops.col_scale(wn.square().mean(2).sqrt(), hd_raw, wn.abs().amax(2), self.alpha)
        return col_s, hd_raw * col_s.square()

    @staticmethod
    def _hessian_inverse(hs: _Hessians, col_s: Optional[torch.Tensor]) -> torch.Tensor:
        """阻尼 Cholesky 求 GPTQ 需要的 ``H⁻¹``（上三角 ``U``）。

        只返回 ``U``：``build_hinv`` 同时给出的对角会被死列处理改写成 1（防奇异），
        而 k-means 的指派权重必须用**原始**对角（未命中路由的专家 ``H = 0`` 要对到
        权重 0 而不是 1），因此调用方一律用 :meth:`_column_scale` 里的 ``hd_raw``。
        """
        if col_s is None and hs.order is not None:
            # 共享 Hessian：只对唯一的那几份做分解，再按样本顺序展开
            u_unique = vptq_ops.build_hinv(hs.unique)[1]
            return u_unique.index_select(0, hs.order)
        return vptq_ops.build_hinv(hs.batch, scale=col_s)[1]

    def _solve(
        self,
        wn: torch.Tensor,
        km_hd: torch.Tensor,
        col_s: Optional[torch.Tensor],
        u: torch.Tensor,
        cfg: VptqEncoderConfig,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """一个算子吃一整批：tile k-means + ``rounds`` 轮列反馈。

        ``hinv`` 形如 ``(对角, U)``，算子内部只用 ``U``；第一项给原始对角以保持
        ``build_hinv`` 的签名语义（它本来返回的就是这一对）。
        """
        with config_module.using_encoder_config(cfg):
            res = vptq_ops.quantize_matrix_batch(
                wn,
                km_hd,
                col_s,
                hinv=(km_hd, u),
                rounds=self.rounds,
                return_packed=self.save_mode == SAVE_MODE_CODEBOOK,
                config=cfg,
            )
        if self.save_mode == SAVE_MODE_CODEBOOK:
            what, packed = res
            return what, packed
        return res, None

    @staticmethod
    def _assemble(
        what: torch.Tensor, packed: Optional[Dict[str, torch.Tensor]], scale: torch.Tensor, cfg: VptqEncoderConfig
    ) -> List[VptqEncoded]:
        """乘回行尺度 ``s_v``；码本模式拆出三件套，bf16 模式只给重建权重。"""
        results: List[VptqEncoded] = []
        for i in range(what.shape[0]):
            rebuilt = what[i] * scale[i]
            if packed is None:
                results.append(VptqEncoded(tensors={}, rebuilt=rebuilt, config=cfg))
                continue
            results.append(
                VptqEncoded(
                    tensors={
                        "weight_index": packed["weight_index"][i],
                        "weight_codebook": packed["weight_codebook"][i],
                        # 行尺度落盘为 [O] fp32；bf16 回退不需要它
                        "weight_scale": scale[i].reshape(-1).to(torch.float32),
                    },
                    rebuilt=rebuilt,
                    config=cfg,
                )
            )
        return results
