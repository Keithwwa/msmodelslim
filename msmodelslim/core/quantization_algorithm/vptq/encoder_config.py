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

VPTQ 编码器配置：决定码本切分与产物字节布局的全部形状参数。

为什么单独抽一个对象：

  * 这些参数必须随产物一起被解码方知道（`weight_index` / `weight_codebook` 的
    形状完全由 tile 决定），因此属于"编码器配置"，不是"求解器超参"；
  * 码本算子（`vptq_ops` / `pack`）有一批内部辅助函数需要这些参数，但不想为了一个 grid
    参数穿透 6 层调用栈，于是用 ContextVar 承载"当前生效配置"。

边界：放"码本如何切分"的参数。求解过程（初始化方式、迭代次数）里与码本形状
强耦合的少量参数（grid / lloyd_iters / restarts / scale_init）也放这里，因为它们
直接决定码本点数与初始化网格，属于同一份可复现契约；许可优化类的开关
（ROUNDS / ROW_NORM / ENABLE_NORM / ALPHA / SAVE_MODE）固化在本模块末尾，
yaml 不暴露，避免"能配但没测过"的组合。

配置校验统一在 pydantic 模型构造阶段完成：

  * :class:`VptqTileSpec` 承载编码器与落盘规格共用的切分 / 向量长度约束；
  * :class:`VptqPackSpec` 额外承载落盘协议专属约束（4bit 索引 K<=16、向量方向、
    码本 dtype）；
  * :class:`VptqEncoderConfig` 额外承载编码算法专属约束（初始化网格、反馈块宽等）。

本类是 VPTQ 自己的配置对象，不继承任何公共基类；:class:`~.encoder_base.Encoder` 只
把它当 ``self.config`` 持有，基类不假设它有哪些方法。新增算法可另写自己的配置对象，
不必修改这里。
"""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from msmodelslim.utils.exception import SchemaValidateError

#: 行 tile 的候选降级序列。``tile_out // vector_len`` 必须为偶数才能按字节打包，
#: 4 是满足该条件的最小值（4 // 2 = 2）。
_TILE_OUT_CHOICES = (32, 16, 8, 4)
#: 4bit 索引最多 16 个码字（落盘协议硬约束）。
_MAX_CODEBOOK_SIZE = 16
#: 索引存储沿输入列的分块宽度：索引形状 ``[O//tile_out, I//PACK_K_BLOCK, PACK_K_BLOCK, n_b]``。
PACK_K_BLOCK = 16


class VptqTileSpec(BaseModel):
    """VPTQ 码本切分与向量布局的公共约束（编码器与落盘规格共用）。

    tile_out / tile_in: 码本共享范围（输出行 × 输入列）。
    vector_len:         向量长度 V（沿输出行方向拼接）。

    构造阶段即校验：三者均为正、``tile_out`` 须被 ``vector_len`` 整除，且
    ``tile_out // vector_len`` 须为偶数（每字节打包两个码字）。
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tile_out: int = Field(gt=0, description="码本共享的输出行数。")
    tile_in: int = Field(gt=0, description="码本共享的输入列数。")
    vector_len: int = Field(gt=0, description="向量长度 V（沿输出行拼接）。")

    @model_validator(mode="after")
    def _validate_tile_layout(self) -> "VptqTileSpec":
        if self.tile_out % self.vector_len != 0:
            raise ValueError(f"tile_out({self.tile_out}) 须被 vector_len({self.vector_len}) 整除")
        # 落盘时每字节两个码字、每个码字覆盖 vector_len 行，故行对数须为偶数
        if (self.tile_out // self.vector_len) % 2 != 0:
            raise ValueError(
                f"tile_out // vector_len 须为偶数（每字节打包两个码字）: {self.tile_out} // {self.vector_len}"
            )
        return self

    def supports_out_features(self, out_features: int) -> bool:
        """输出维是否能被 tile_out 整块铺满。"""
        return out_features > 0 and out_features % self.tile_out == 0

    def supports_in_features(self, in_features: int) -> bool:
        """输入维是否同时满足 tile_in 与索引分块宽 ``PACK_K_BLOCK`` 的对齐。

        打包协议把输入列按 ``PACK_K_BLOCK``（16）切成索引块，因此 ``tile_in`` 小于
        16 时（例如 ``tile_in=8``）输入维仍须是 16 的整数倍。
        """
        return in_features > 0 and in_features % self.tile_in == 0 and in_features % PACK_K_BLOCK == 0

    def check_in_features(self, in_features: int) -> None:
        """校验输入维对齐（编码与打包共用同一份检查）。"""
        if in_features <= 0:
            raise ValueError(f"W2A8 输入维须为正，收到 {in_features}")
        if in_features % self.tile_in != 0:
            raise ValueError(f"W2A8 输入维 {in_features} 须被 tile_in({self.tile_in}) 整除")
        if in_features % PACK_K_BLOCK != 0:
            raise ValueError(f"W2A8 输入维 {in_features} 须被索引分块宽 {PACK_K_BLOCK} 整除")

    def check_shape(self, out_features: int, in_features: int) -> None:
        """编码 / 打包前共用的矩阵形状对齐检查。"""
        if out_features <= 0:
            raise ValueError(f"W2A8 输出维须为正，收到 {out_features}")
        if out_features % self.tile_out != 0:
            raise ValueError(f"W2A8 输出维 {out_features} 须被 tile_out({self.tile_out}) 整除")
        self.check_in_features(in_features)


class VptqPackSpec(VptqTileSpec):
    """W2A8 落盘协议（vq2_mixed_gs32_source 版本 3）的编解码共享规格。

    tile_out / tile_in: 码本共享范围（输出行 × 输入列）。
    codebook_size:      每 tile 码字数 K，4bit 索引要求 ``K <= 16``。
    vector_len:         向量长度 V（沿输出行方向拼接）。
    vector_axis:        向量拼接方向，协议仅支持 ``"out"``（沿输出行）。
    codebook_dtype:     码本存储视图，``"uint8"`` 位码或 ``"float8_e4m3fn"`` 交付视图。

    所有字段在构造阶段校验，非法值直接抛出 ``SchemaValidateError``。
    """

    codebook_size: int = Field(ge=1, le=_MAX_CODEBOOK_SIZE, description="每 tile 码字数 K（4bit 索引上限 16）。")
    vector_axis: Literal["out"] = Field(default="out", description="向量拼接方向，协议仅支持 out。")
    codebook_dtype: Literal["uint8", "float8_e4m3fn"] = Field(
        default="uint8", description="码本存储视图：uint8 位码或 float8_e4m3fn 交付视图。"
    )

    def tile(self) -> Tuple[int, int, int]:
        """返回 ``(tile_out, tile_in, codebook_size)`` 三元组。"""
        return self.tile_out, self.tile_in, self.codebook_size

    def supports_shape(self, out_features: int, in_features: int) -> bool:
        """矩阵形状是否能被本规格的落盘协议表达。

        除 ``out_features`` 被 ``tile_out``、``in_features`` 被 ``tile_in`` 整除外，
        还要求 ``in_features`` 被索引分块宽 ``PACK_K_BLOCK`` 整除。
        """
        return self.supports_out_features(out_features) and self.supports_in_features(in_features)


class VptqEncoderConfig(VptqTileSpec):
    """VPTQ 编码器的码本结构配置。

    tile_out / tile_in: 码本的共享范围（tile_out 行 × tile_in 列共用一套码本）。
    vector_len:         向量沿 out-channel 的长度（VPTQ 的 V），2 即行对。
    codebook_size:      每 tile 码字数（K），同时决定索引位宽 ceil(log2(K))。
    grid:               边界盒网格边长，须满足 grid*grid == codebook_size。
    lloyd_iters:        Lloyd 迭代次数。
    group:              误差反馈块宽（沿输入维，与 tile 解耦，须被 tile_in 整除）。
    restarts:           逐 tile 多启动次数（确定性起点，不引入随机状态）。
    scale_init:         是否用按列 RMS 分层的初始化替换边界盒网格。
    """

    tile_out: int = Field(default=32, gt=0, description="码本共享的输出行数。")
    tile_in: int = Field(default=32, gt=0, description="码本共享的输入列数。")
    vector_len: int = Field(default=2, gt=0, description="向量长度 V（沿输出行拼接）。")
    codebook_size: int = Field(default=16, ge=1, le=256, description="每 tile 码字数 K。")
    grid: int = Field(default=4, gt=0, description="初始化边界盒网格边长。")
    lloyd_iters: int = Field(default=12, ge=0, description="Lloyd 迭代次数。")
    group: int = Field(default=512, gt=0, description="误差反馈块宽（沿输入维）。")
    restarts: int = Field(default=1, ge=1, description="逐 tile 多启动次数。")
    scale_init: bool = Field(default=False, description="是否使用按列 RMS 分层的初始化。")

    @model_validator(mode="after")
    def _validate_encoder_constraints(self) -> "VptqEncoderConfig":
        if self.grid * self.grid != self.codebook_size:
            raise ValueError(
                f"codebook_size({self.codebook_size}) 须为完全平方数"
                f"（初始化网格为 sqrt(K)×sqrt(K)，推导得到 grid={self.grid}）"
            )
        if self.group % self.tile_in != 0:
            raise ValueError(f"group({self.group}) 须被 tile_in({self.tile_in}) 整除")
        return self

    def supports(self, out_features: int, in_features: int) -> bool:
        """矩阵形状是否满足本配置的整除要求（含 tile / group / 索引分块对齐）。

        与 :meth:`adapted_to` 共用同一套判断：``out_features`` 被 ``tile_out`` 整除、
        ``in_features`` 被 ``group`` 整除且满足 :meth:`VptqTileSpec.supports_in_features`，
        且本配置能构造出合法的 W2A8 落盘规格（如 ``codebook_size <= 16``）。
        """
        if out_features <= 0 or in_features <= 0:
            return False
        if out_features % self.tile_out != 0 or in_features % self.group != 0:
            return False
        if not self.supports_in_features(in_features):
            return False
        try:
            spec = self.pack_spec()
        except (SchemaValidateError, ValueError):
            return False
        return spec.supports_shape(out_features, in_features)

    def describe(self) -> str:
        return f"vptq({self.tile_out}x{self.tile_in}, V={self.vector_len}, K={self.codebook_size}, group={self.group})"

    def pack_spec(self) -> VptqPackSpec:
        """本配置对应的 W2A8 落盘规格（与解码侧共用同一份 VptqPackSpec）。"""
        return VptqPackSpec(
            tile_out=int(self.tile_out),
            tile_in=int(self.tile_in),
            codebook_size=int(self.codebook_size),
            vector_len=int(self.vector_len),
        )

    def adapted_to(self, out_features: int, in_features: int) -> Optional["VptqEncoderConfig"]:
        """按矩阵形状给出可用的配置；无法支持时返回 ``None``。

        降级只改两处：

        * ``tile_out`` 取能整除 ``out_features`` 的最大候选（行方向必须整块铺满）；
        * ``group`` 取不超过 ``self.group``、能被 ``tile_in`` 整除且整除
          ``in_features`` 的最大值（跨块误差反馈要求块对齐）。

        ``tile_in`` / ``vector_len`` / ``codebook_size`` 不降级：它们决定落盘字节
        布局，跟着矩阵形状变会让同一份产物的解码口径难以解释，且这几个值在所有
        目标模型的输入维上本来就是对齐的。

        形状对齐统一复用 :meth:`VptqTileSpec.supports_in_features`
        （tile_in 与索引分块宽 ``PACK_K_BLOCK``）：``out_features`` 无法被任何
        ``tile_out`` 候选整除、``in_features`` 不满足对齐、或降级后配置无法被
        W2A8 落盘协议表达（``pack_spec()`` 构造失败）时返回 ``None``，让调用方在
        编码前明确报错。
        """
        if out_features <= 0 or in_features <= 0:
            return None
        if not self.supports_in_features(in_features):
            return None

        tile_out = next((t for t in _TILE_OUT_CHOICES if out_features % t == 0), None)
        if tile_out is None:
            return None

        group = 0
        for candidate in range(min(self.group, in_features), self.tile_in - 1, -self.tile_in):
            if in_features % candidate == 0:
                group = candidate
                break
        if group == 0:
            return None

        candidate = (
            self
            if (tile_out == self.tile_out and group == self.group)
            else VptqEncoderConfig(**{**self.model_dump(), "tile_out": tile_out, "group": group})
        )
        if not candidate.supports(out_features, in_features):
            return None
        return candidate


DEFAULT_ENCODER_CONFIG = VptqEncoderConfig()

# ---------------------------------------------------------------- 当前生效配置
# 量化是逐层串行的，用 ContextVar 让"入口函数显式传 config、内部辅助函数按当前配置
# 取参"两件事同时成立，避免为了一个 grid 参数穿透 6 层调用栈。
_CURRENT_CONFIG: "ContextVar[VptqEncoderConfig]" = ContextVar(
    "vptq_current_encoder_config", default=DEFAULT_ENCODER_CONFIG
)


def current_encoder_config() -> VptqEncoderConfig:
    """返回当前作用域生效的编码器配置。"""
    return _CURRENT_CONFIG.get()


@contextmanager
def using_encoder_config(config: VptqEncoderConfig) -> Iterator[VptqEncoderConfig]:
    """在 with 块内把 `config` 设为当前配置，退出时必定复位。"""
    token = _CURRENT_CONFIG.set(config)
    try:
        yield config
    finally:
        _CURRENT_CONFIG.reset(token)


# ---------------------------------------------------------------- 内部默认参数
#: 求解轮数（GPTQ 误差反馈重跑次数）。
ROUNDS = 2
#: 是否做行尺度归一（absmax/448）。
ROW_NORM = True
#: 是否做 Hessian 加权列尺度（交付口径为关闭）。
ENABLE_NORM = False
#: 列尺度混合系数，仅在 ``ENABLE_NORM`` 为真时有意义。
ALPHA = 0.0
#: 产物形态：``codebook`` 输出三件套；``bf16`` 直接回写重建权重（仅调试用）。
SAVE_MODE = "codebook"
