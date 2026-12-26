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

W2A8 落盘打包协议：4bit 码字索引打包、E4M3 码本编码与反解。

布局常量与版本 3 协议（`vq2_mixed_gs32_source`）：

  * ``weight_index``    ``[O//tile_out, I//16, 16, n_b]`` uint8，4bit 码字 / 字节 2 个，
                        其中 ``n_b = tile_out // (2 * vector_len)``；
  * ``weight_codebook`` ``[O//tile_out, I//tile_in, K, V]`` E4M3 位码（N tile 在前）；
  * 重建：``W[o, j] = out_dim_scale[o] * codebook[o//tile_out, j//tile_in, k(o,j), o % V]``。

tile / 码本规格由 :class:`VptqPackSpec` 统一描述，编码与解码共用同一份规格：
解码入口既可从 ``weight_index`` / ``weight_codebook`` 的落盘形状推断 tile 口径
（默认 ``tile_out=tile_in=32, V=2, K=16``；``tile_out`` 自适应到 16/8/4 时 ``n_b``
相应为 4/2/1，同样可反解），也可显式传入各字段做一致性校验。

本模块只负责**落盘布局**（打包 / 反解 / 形状推断 / 等效位宽），不依赖聚类与
Hessian 数值原语；改打包布局不会牵连量化求解代码。
"""

from typing import Dict, Optional, Tuple

import torch

from .vptq_ops import e4m3_decode, e4m3_encode, snap_fp8
from .encoder_config import (
    DEFAULT_ENCODER_CONFIG,
    PACK_K_BLOCK,
    VptqEncoderConfig,
    VptqPackSpec,
    current_encoder_config,
)

#: 默认规格（tile_out=tile_in=32, V=2）下的落盘常量：
#: 索引尾两维 (16, 8) = 16 个输入列 × 8 个打包字节（每字节 2 个 4bit 码字）。
PACK_INDEX_SHAPE_TAIL = (PACK_K_BLOCK, 8)
PACK_TILE_OUT = int(DEFAULT_ENCODER_CONFIG.tile_out)
PACK_TILE_IN = int(DEFAULT_ENCODER_CONFIG.tile_in)


def spec_from_config(config: VptqEncoderConfig) -> VptqPackSpec:
    """由编码器配置构造落盘规格（pack 侧共用）。"""
    return config.pack_spec()


def _dtype_name(dtype: torch.dtype) -> str:
    return "float8_e4m3fn" if dtype == torch.float8_e4m3fn else str(dtype).replace("torch.", "")


def _check_index_dtype(index: torch.Tensor) -> None:
    if index.dtype != torch.uint8:
        raise TypeError(f"W2A8 索引须为 uint8 位码，收到 dtype={index.dtype}")


def _check_codebook_dtype(codebook: torch.Tensor) -> None:
    if codebook.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise TypeError(f"W2A8 码本须为 uint8 位码或 float8_e4m3fn，收到 dtype={codebook.dtype}")


def _read_codebook_shape(codebook: torch.Tensor, index_rank: int, vector_len: int) -> Tuple[int, int, int]:
    """解析码本 ``(Tb, nt, K)``。

    规范交付视图与索引同秩（``index_rank``）：``[..., Tb, nt, K, V]``；
    兼容视图比索引少 1 秩（``index_rank - 1``）：``[..., Tb, nt, K*V]``。
    """
    if codebook.dim() == index_rank:
        tb, nt, k, v = codebook.shape[-4:]
        if int(v) != vector_len:
            raise ValueError(f"W2A8 码本最后一维须为 V={vector_len}（向量方向 out），实际 {v}")
        return int(tb), int(nt), int(k)
    if codebook.dim() == index_rank - 1:
        tb, nt, kv = codebook.shape[-3:]
        if int(kv) % vector_len:
            raise ValueError(f"W2A8 码本最后一维 {kv} 无法按 vector_len={vector_len} 还原 K*V")
        return int(tb), int(nt), int(kv) // vector_len
    raise ValueError(
        f"W2A8 码本须为 [..., Tb, nt, K, V]（与索引同秩）或 [..., Tb, nt, K*V]（比索引少 1 秩），"
        f"实际索引 {index_rank} 维、码本形状 {tuple(codebook.shape)}"
    )


def _resolve_vector_len(codebook: torch.Tensor, index_rank: int, vector_len: Optional[int]) -> int:
    if vector_len is None:
        if codebook.dim() == index_rank:
            vector_len = int(codebook.shape[-1])
        else:
            vector_len = int(DEFAULT_ENCODER_CONFIG.vector_len)
    V = int(vector_len)
    if V <= 0:
        raise ValueError(f"W2A8 vector_len 须为正，实际 {V}")
    return V


def resolve_vptq_spec(
    index: torch.Tensor,
    codebook: torch.Tensor,
    vector_len: Optional[int] = None,
    *,
    tile_out: Optional[int] = None,
    tile_in: Optional[int] = None,
    codebook_size: Optional[int] = None,
    vector_axis: str = "out",
    codebook_dtype: Optional[str] = None,
) -> VptqPackSpec:
    """从落盘张量推断 W2A8 规格；显式字段必须与形状推断一致。

    索引末四维 ``[n_tile, k16, ki_n, n_b]``：
      * ``tile_out = n_b * 2 * vector_len``（每字节 2 个码字，每码字覆盖 V 行）；
      * ``in_dim = k16 * ki_n``，``tile_in = in_dim // nt``（``nt`` 取码本输入 tile 数）。

    码本 ``[..., Tb, nt, K, V]`` 为规范交付视图，``[..., Tb, nt, K*V]`` 为兼容视图；
    码本 dtype 须为 ``uint8`` 位码或 ``float8_e4m3fn`` 交付视图（两者均按字节位模式解码），
    显式 ``codebook_dtype`` 须与张量 dtype 一致。
    向量长度 V 缺省从 4D 码本最后一维推断，``K*V`` 兼容视图回退默认值 2（需显式给出）。
    """
    _check_index_dtype(index)
    _check_codebook_dtype(codebook)
    if index.dim() not in (4, 5):
        raise ValueError(f"W2A8 索引须为 [Tb,K/16,16,n_b]（可带 batch 维），实际 {tuple(index.shape)}")
    index_rank = index.dim()
    V = _resolve_vector_len(codebook, index_rank, vector_len)
    n_tile, k16n, ki_n, n_b = (int(v) for v in index.shape[-4:])
    if n_tile <= 0 or k16n <= 0 or ki_n <= 0 or n_b <= 0:
        raise ValueError(f"W2A8 索引形状非法: {tuple(index.shape)}")
    inferred_tile_out = n_b * 2 * V
    in_dim = k16n * ki_n
    tb, nt, k = _read_codebook_shape(codebook, index_rank, V)
    if tb != n_tile:
        raise ValueError(f"码本 N tile 数 {tb} 与索引 {n_tile} 不匹配")
    if nt <= 0 or in_dim % nt != 0:
        raise ValueError(f"码本输入 tile 数 {nt} 与输入维 {in_dim} 不匹配")
    inferred_tile_in = in_dim // nt
    if tile_out is not None and int(tile_out) != inferred_tile_out:
        raise ValueError(f"tile_out={tile_out} 与索引形状推断值 {inferred_tile_out} 不一致")
    if tile_in is not None and int(tile_in) != inferred_tile_in:
        raise ValueError(f"tile_in={tile_in} 与码本/索引推断值 {inferred_tile_in} 不一致")
    if codebook_size is not None and int(codebook_size) != k:
        raise ValueError(f"codebook_size={codebook_size} 与码本推断值 {k} 不一致")
    inferred_cb_dtype = _dtype_name(codebook.dtype)
    if codebook_dtype is not None and codebook_dtype != inferred_cb_dtype:
        raise ValueError(f"codebook_dtype={codebook_dtype!r} 与码本张量 dtype={inferred_cb_dtype} 不一致")
    return VptqPackSpec(
        tile_out=inferred_tile_out,
        tile_in=inferred_tile_in,
        codebook_size=k,
        vector_len=V,
        vector_axis=vector_axis,
        codebook_dtype=inferred_cb_dtype,
    )


# ------------------------------------------------------------------ W2A8 落盘
def pack_vptq_2bit(
    idx: torch.Tensor, cb: torch.Tensor, config: Optional[VptqEncoderConfig] = None
) -> Dict[str, torch.Tensor]:
    """VPTQ 指派索引 + 码本 -> vq2_mixed_gs32_source 版本 3 的落盘结构。

    Args:
        idx: [B, Tb, n_pair, in_dim] uint8，每个 (专家, 行 tile, 行对, 输入列) 的码字编号
        cb:  [B, nt, Tb, K, V] float32，码本（须已 snap 到 E4M3 网格）
        config: 编码器配置；缺省取当前生效配置。tile_out / tile_in / K / V 须与张量形状一致

    Returns:
        dict:
            weight_index:    [B, out_dim//tile_out, in_dim//16, 16, n_b] uint8
                             四轴依次为输出行块、输入列存储块、块内输入列、该列的打包字节。
                             解码: T=idx[n_tile,k16,ki,b]，b 覆盖输出行
                             [tile_out*n_tile + 2V*b, +2V)，低半字节对应前一对行。
            weight_codebook: [B, out_dim//tile_out, in_dim//tile_in, K, V] uint8
                             (E4M3 位码，以 float8_e4m3fn 呈现)。N tile 在前。

    位宽口径：索引 4bit / 向量（向量含 V 个权重）-> 2 bpw；
    码本 K*V 个 fp8 / (tile_out*tile_in) 个权重 -> 附加 0.25 ~ 0.5 bpw。
    """
    sp = current_encoder_config() if config is None else config
    spec = spec_from_config(sp)
    if idx.dim() != 4 or cb.dim() != 5:
        raise ValueError(
            f"W2A8 pack 输入须为 idx[B,Tb,n_pair,I] 与 cb[B,nt,Tb,K,V]，实际 {tuple(idx.shape)} / {tuple(cb.shape)}"
        )
    B, Tb, n_pair, in_dim = (int(v) for v in idx.shape)
    B_cb, nt, Tb_cb, K, V = (int(v) for v in cb.shape)
    if B_cb != B or Tb_cb != Tb:
        raise ValueError(f"W2A8 索引/码本 batch 或 N tile 不一致: {tuple(idx.shape)} / {tuple(cb.shape)}")
    if V != spec.vector_len:
        raise ValueError(f"W2A8 码本向量长度 {V} 与规格 vector_len={spec.vector_len} 不一致")
    if n_pair * V != spec.tile_out:
        raise ValueError(
            f"W2A8 行对数 {n_pair} × V={V} 与规格 tile_out={spec.tile_out} 不一致（索引形状 {tuple(idx.shape)}）"
        )
    if nt * spec.tile_in != in_dim:
        raise ValueError(
            f"W2A8 码本输入 tile 数 {nt} × tile_in={spec.tile_in} 与输入维 {in_dim} 不一致（索引形状 {tuple(idx.shape)}）"
        )
    if K != spec.codebook_size:
        raise ValueError(f"W2A8 码本码字数 {K} 与规格 codebook_size={spec.codebook_size} 不一致")
    spec.check_in_features(in_dim)
    n_b = n_pair // 2
    q = idx.view(B, Tb, n_b, 2, in_dim).to(torch.int16)
    # 注: 原位运算 << / | 在 NPU 上落到 AICPU 标量执行, 大张量会触发超时, 故用等价乘法
    packed = (q[:, :, :, 0, :] + q[:, :, :, 1, :] * 16).to(torch.uint8)
    # [B, Tb, n_b, I] -> [B, Tb, I//16, 16, n_b]
    # 规范要求 T = packed[n_tile, k16, ki, b] 且 j = 16*k16 + ki，
    # 即输入列维在字节维之前，故先转置再按 (I//16, 16) 拆列。
    packed = packed.permute(0, 1, 3, 2).contiguous()  # [B, Tb, I, n_b]
    packed = packed.reshape(B, Tb, in_dim // PACK_K_BLOCK, PACK_K_BLOCK, n_b).contiguous()
    # 码本必须精确落在 E4M3 网格上, 否则 e4m3_encode 会引入额外误差
    assert torch.equal(snap_fp8(cb), cb), "码本存在未 snap 到 E4M3 网格的质心"  # nosec B101
    # [B, nt, Tb, K, V]：规范顺序是 N tile（Tb）在前、K tile（nt）在后
    codes = e4m3_encode(cb).reshape(B, nt, Tb, K, V)
    codes = codes.permute(0, 2, 1, 3, 4).contiguous()  # [B, Tb, nt, K, V]
    return {"weight_index": packed, "weight_codebook": codes}


def infer_vptq_tile(
    index: torch.Tensor,
    codebook: torch.Tensor,
    vector_len: Optional[int] = None,
    *,
    tile_out: Optional[int] = None,
    tile_in: Optional[int] = None,
    codebook_size: Optional[int] = None,
    vector_axis: str = "out",
    codebook_dtype: Optional[str] = None,
) -> Tuple[int, int, int]:
    """由落盘形状反推 `(tile_out, tile_in, K)`，不依赖进程内的量化配置。

    规范形状（默认 32×32 tile）：
        索引 ``[Tb, K/16, 16, n_b]``；码本 ``[Tb, K/tile_in, K_clust, V]``；
    ``n_b = tile_out // (2 * V)``、``tile_in = (K/16 分块数 * 16) // nt``。
    向量长度 V 可从 4D 码本末维推断（3D 兼容视图需显式给出，默认 2）；
    也可显式传入 tile / codebook_size / codebook_dtype 做一致性校验。
    """
    spec = resolve_vptq_spec(
        index,
        codebook,
        vector_len=vector_len,
        tile_out=tile_out,
        tile_in=tile_in,
        codebook_size=codebook_size,
        vector_axis=vector_axis,
        codebook_dtype=codebook_dtype,
    )
    return spec.tile()


def unpack_vptq_2bit(
    index: torch.Tensor,
    codebook: torch.Tensor,
    vector_len: Optional[int] = None,
    *,
    tile_out: Optional[int] = None,
    tile_in: Optional[int] = None,
    codebook_size: Optional[int] = None,
    vector_axis: str = "out",
    codebook_dtype: Optional[str] = None,
) -> torch.Tensor:
    """vq2_mixed_gs32_source 版本 3 落盘结构 -> D 域重建权重（未乘行尺度 s_v）。

    tile 口径由形状推断（见 :func:`resolve_vptq_spec`），因此同一份产物在任何
    量化配置下都能正确反解；也可显式传入 tile / codebook_size / codebook_dtype 校验。

    Args:
        index:    [B, out_dim//tile_out, in_dim//16, 16, n_b] 或去掉 batch 维 uint8
        codebook: [B, out_dim//tile_out, in_dim//tile_in, K, V] 或去掉 batch 维；
                  E4M3 位码（``float8_e4m3fn`` 交付视图或 ``uint8`` 位码）均可，
                  float8 视图按位模式 ``view(uint8)`` 解码，不做数值转换
        vector_len: 向量长度 V；None 时从 4D 码本末维推断，否则默认 2
        tile_out / tile_in / codebook_size: 可选显式规格，须与形状推断一致
        vector_axis: 向量拼接方向，协议固定为 ``"out"``
        codebook_dtype: 可选显式码本类型（``"uint8"`` / ``"float8_e4m3fn"``），须与张量 dtype 一致

    Returns:
        [B, out_dim, in_dim] 或 [out_dim, in_dim] float32
    """
    spec = resolve_vptq_spec(
        index,
        codebook,
        vector_len=vector_len,
        tile_out=tile_out,
        tile_in=tile_in,
        codebook_size=codebook_size,
        vector_axis=vector_axis,
        codebook_dtype=codebook_dtype,
    )
    V = spec.vector_len
    tile_out_v, tile_in_v, K = spec.tile()
    n_pair = tile_out_v // V
    squeeze = index.dim() == 4
    index_rank = index.dim()
    idx = index if index.dim() == 5 else index.unsqueeze(0)
    cb_tb, cb_nt, cb_k = _read_codebook_shape(codebook, index_rank, V)
    cb_rank = codebook.dim()
    if cb_rank == index_rank:
        cb_in = codebook if index_rank == 5 else codebook.unsqueeze(0)
    else:
        cb_kv = codebook if index_rank == 5 else codebook.unsqueeze(0)
        cb_in = cb_kv.reshape(*cb_kv.shape[:-1], cb_k, V).contiguous()
    if cb_in.shape[0] != idx.shape[0]:
        raise ValueError(f"W2A8 索引/码本 batch 维不一致: {idx.shape[0]} vs {cb_in.shape[0]}")
    B = idx.shape[0]
    tb = int(idx.shape[-4])
    k16n, ki_n, n_b = (int(v) for v in idx.shape[-3:])
    in_dim = k16n * ki_n
    # 注: uint8 位运算在 NPU 上走 AICPU, 大张量易超时; 反解非热路径, 放 CPU 计算
    _ic = idx.cpu()
    # [B, Tb, k16n, 16, n_b] -> [B, Tb, n_b, k16n, 16] -> [B, Tb, n_b, I]
    packed = _ic.permute(0, 1, 4, 2, 3).reshape(B, tb, n_b, in_dim).contiguous()
    pair = torch.stack((packed & 0x0F, packed >> 4), dim=3).to(idx.device)  # [B,Tb,n_b,2,I]
    idx5 = pair.reshape(B, tb, n_pair, in_dim).long()  # [B, Tb, n_pair, I]
    # E4M3 交付视图按位模式转 uint8 后再查 LUT，避免 float8 数值被当作码字下标
    cb_bits = cb_in if cb_in.dtype == torch.uint8 else cb_in.view(torch.uint8)
    cb = e4m3_decode(cb_bits).reshape(B, tb, cb_nt, cb_k, V)
    b_ar = torch.arange(B, device=idx.device).view(B, 1, 1, 1)
    t_ar = torch.arange(tb, device=idx.device).view(1, tb, 1, 1)
    n_ar = (torch.arange(in_dim, device=idx.device) // tile_in_v).view(1, 1, 1, in_dim)
    vals = cb[b_ar, t_ar, n_ar, idx5]  # [B, Tb, n_pair, I, V]
    D = vals.permute(0, 1, 2, 4, 3).reshape(B, tb, tile_out_v, in_dim)
    D = D.reshape(B, tb * tile_out_v, in_dim)
    return D[0] if squeeze else D


def w2a8_bits_per_weight(
    K: Optional[int] = None,
    tile_out: Optional[int] = None,
    tile_in: Optional[int] = None,
    config: Optional[VptqEncoderConfig] = None,
) -> float:
    """W2A8 等效位宽：索引位宽 / V + K*V 个 fp8 / tile 权重。

    默认取当前规格；解码已落盘产物时请传入形状推断出的值（或直接传 config），
    否则 tile 口径不同会算错 bpw。
    """
    sp = current_encoder_config() if config is None else config
    to = sp.tile_out if tile_out is None else tile_out
    ti = sp.tile_in if tile_in is None else tile_in
    kk = sp.codebook_size if K is None else K
    idx_bits = max(1, (kk - 1).bit_length())
    return idx_bits / sp.vector_len + kk * sp.vector_len * 8.0 / (to * ti)
