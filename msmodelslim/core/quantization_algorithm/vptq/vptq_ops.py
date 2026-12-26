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

VPTQ v2 核心算子: FP8 E4M3 LUT 编解码 + Hessian 加权 k-means + GPTQ 式误差反馈扫描。

对应 script/vptq_v2_design.md 的量化方案(与官方 microsoft/VPTQ 的 out-向量语义对齐):
  * 向量长度 v=2, 沿 out-channel 拼(同一 in 列上相邻两个输出行 2r/2r+1; V=2 时即行对);
  * tile = tile_out × tile_in 权重(默认 32×32=1024, 由配置决定; 原设计稿为 16×32=512),
    tile 内共享 1 套码本(K 个 2D 质心, 默认 K=16), 质心分量全部落在 FP8 E4M3 网格(253 个有限值)上;
  * enable_norm 列尺度 s_j(无 bias): D = W'/s, H_D = diag(s)·H·diag(s) 折算,
    k-means 指派权重 = H_D 对角 = s_j²·h_j; s 只折进权重数值, 不落盘不参与推理;
  * 码本初始化: tile 点云 2D 边界盒 4x4 均匀网格 + FP8 snap(GRQ 风格);
  * Lloyd 细化: 加权欧氏度量(向量的两分量是两行, Hessian 在行间无耦合),
    质心更新为加权均值后 FP8 snap, 空簇回填(用距自身质心最远的点重播);
  * 量化扫描: Hinv = chol(inv(H_D + damp*I), upper), 沿 in 维逐列扫描——码本是 tile 的
    (该列属于哪个 tile 就用哪套码本, 同列 tile_out//V 个 out-对同指派), 反馈是列序的
    (每 out 行一条独立误差流, 误差/u_jj 后反馈块内未量化列, 跨块 Err@Hinv 一次传播);
  * 两轮: 第 1 轮网格初始化; 第 2 轮在补偿后权重上从上一轮码本 warm start 再扫一遍。

# 码本编解码走 LUT/searchsorted：真值表在 CPU 上用 torch 的 fp8 dtype 构建，
# 设备侧只做查表，不依赖 CANN 的 fp8 计算能力。

打包落盘协议（pack / unpack / infer_vptq_tile / bits_per_weight）独立在 :mod:`~.pack`。
"""

import os
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from msmodelslim.utils.logging import get_logger

from .encoder_config import VptqEncoderConfig, current_encoder_config

# ------------------------------------------------------------------ e4m3fn
# 有序代表值表: 254 个有限值去掉 -0(保留 +0 的 0x00 码) -> 253 个;
# 同时给出每个代表值对应的真实 uint8 位码(解码 LUT 按位码索引)。


def _e4m3_table_pair() -> Tuple[torch.Tensor, torch.Tensor]:
    """构建 E4M3 有序代表值表与对应位码（CPU 侧一次性完成）。

    `codes.view(float8_e4m3fn)` 只是位视图 + CPU 解码，不会在 NPU 上执行
    fp8 运算；因此即使 CANN 不支持 fp8 dtype，本表也能正确构出来。
    """
    codes = torch.arange(256, dtype=torch.uint8)
    vals = codes.view(torch.float8_e4m3fn).to(torch.float32)
    finite = ~torch.isnan(vals)  # 去掉 ±NaN(2 个) -> 254
    v, c = vals[finite], codes[finite]
    perm = v.argsort(stable=True)  # 升序; 等值保持原码序(0x00 先于 0x80)
    v_s, c_s = v[perm], c[perm]
    keep = torch.ones(v_s.numel(), dtype=torch.bool)
    keep[1:] = v_s[1:] != v_s[:-1]  # 折叠相邻相等的 -0/+0
    return v_s[keep].contiguous(), c_s[keep].contiguous()


_E4M3_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}


def e4m3_table_pair(device: Union[torch.device, str] = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    key = str(device)
    if key not in _E4M3_CACHE:
        vals, codes = _e4m3_table_pair()
        _E4M3_CACHE[key] = (vals.to(device), codes.to(device))
    return _E4M3_CACHE[key]


def e4m3_encode(x: torch.Tensor) -> torch.Tensor:
    """float32 -> e4m3 uint8 位码, clamp(±448) + RNE(平局取偶尾数码)。NaN 输入未定义。"""
    tab, codes = e4m3_table_pair(x.device)  # [253] 升序
    xc = x.clamp(float(tab[0]), float(tab[-1]))  # 不原地, 保护调用方张量
    n = tab.numel()
    idx = torch.searchsorted(tab, xc)  # [0, n]
    lo = (idx - 1).clamp_(0, n - 1)
    hi = idx.clamp_(0, n - 1)
    dlo, dhi = (xc - tab[lo]).abs(), (xc - tab[hi]).abs()
    pick_hi = dlo > dhi
    tie = dlo == dhi
    # 平局 RNE: 取尾数偶数码; 位码 LSB 即尾数 LSB(跨阶码边界时 7->0 恰好也是偶)
    even_lo = (codes[lo] & 1) == 0
    pick_hi = torch.where(tie, ~even_lo, pick_hi)
    return torch.where(pick_hi, codes[hi], codes[lo])


_E4M3_LUT_CACHE: Dict[str, torch.Tensor] = {}


def _e4m3_decode_lut(device: Union[torch.device, str]) -> torch.Tensor:
    key = str(device)
    lut = _E4M3_LUT_CACHE.get(key)
    if lut is None:
        vals, codes = e4m3_table_pair("cpu")
        lut = torch.zeros(256, dtype=torch.float32)
        lut[codes.long()] = vals
        lut = lut.to(device)
        _E4M3_LUT_CACHE[key] = lut
    return lut


def e4m3_decode(codes: torch.Tensor) -> torch.Tensor:
    """e4m3 位码 -> float32(LUT gather)。NaN 码在本流程中不会出现，映射为 0。

    码本可以是 ``uint8`` 位码，也可以是规范交付的 ``float8_e4m3fn`` 视图；
    后者必须按字节视图 ``view(torch.uint8)`` 取位模式再查表，不能对 float8
    张量做 ``.long()`` 数值转换（1.0 会被当成码字 1，解出错误权重）。
    """
    if codes.dtype == torch.float8_e4m3fn:
        codes = codes.view(torch.uint8)
    elif codes.dtype != torch.uint8:
        raise TypeError(f"e4m3_decode 仅接受 uint8 位码或 float8_e4m3fn 视图，收到 dtype={codes.dtype}")
    return _e4m3_decode_lut(codes.device)[codes.long()]


def snap_fp8(x: torch.Tensor) -> torch.Tensor:
    """数值 -> 最近 FP8 网格值(float32)。"""
    return e4m3_decode(e4m3_encode(x))


# ------------------------------------------------------------------ k-means
def _grid_init(points: torch.Tensor, grid: Optional[int] = None) -> torch.Tensor:
    """[B,O,P,2] -> 每行边界盒 grid×grid 均匀网格质心 [B,O,K,2](FP8 网格上)。"""
    g_n = current_encoder_config().grid if grid is None else int(grid)
    B, out_dim, _, _ = points.shape
    lo = points.amin(dim=2)  # [B,O,2]
    hi = points.amax(dim=2)
    x0 = lo[:, :, 0:1].unsqueeze(-1)  # [B,O,1,1]
    x1 = hi[:, :, 0:1].unsqueeze(-1)
    y0 = lo[:, :, 1:2].unsqueeze(-1)
    y1 = hi[:, :, 1:2].unsqueeze(-1)
    g = torch.linspace(0, 1, g_n, device=points.device, dtype=points.dtype)
    gx = x0 + (x1 - x0) * g.view(1, 1, g_n, 1)  # [B,O,G,1]
    gy = y0 + (y1 - y0) * g.view(1, 1, 1, g_n)  # [B,O,1,G]
    cb = torch.stack([gx.expand(B, out_dim, g_n, g_n), gy.expand(B, out_dim, g_n, g_n)], dim=-1)
    return snap_fp8(cb.reshape(B, out_dim, g_n * g_n, 2))


def _rect_grid(points: torch.Tensor, nx: int, ny: int) -> torch.Tensor:
    """对 [B,O,P,V] 点云生成 nx×ny 边界盒网格。"""
    sp = current_encoder_config()
    B, out_dim = points.shape[:2]
    lo, hi = points.amin(dim=2), points.amax(dim=2)
    gx = torch.linspace(0, 1, nx, device=points.device, dtype=points.dtype)
    gy = torch.linspace(0, 1, ny, device=points.device, dtype=points.dtype)
    x = lo[..., 0, None, None] + (hi - lo)[..., 0, None, None] * gx.view(1, 1, nx, 1)
    y = lo[..., 1, None, None] + (hi - lo)[..., 1, None, None] * gy.view(1, 1, 1, ny)
    cb = torch.stack([x.expand(B, out_dim, nx, ny), y.expand(B, out_dim, nx, ny)], dim=-1)
    return snap_fp8(cb.reshape(B, out_dim, nx * ny, sp.vector_len))


def _stratified_init(points: torch.Tensor, transpose_grid: bool = False) -> torch.Tensor:
    """按 tile 内列 RMS 二分点云，各给一半码字；只影响离线初始化。"""
    sp = current_encoder_config()
    B, out_dim, P, V = points.shape
    assert V == sp.vector_len and P % sp.tile_in == 0, (  # nosec B101
        f"点云形状 {tuple(points.shape)} 与规格 tile_in={sp.tile_in} 不匹配"
    )
    n_pair = P // sp.tile_in
    by_col = points.view(B, out_dim, n_pair, sp.tile_in, sp.vector_len).permute(0, 1, 3, 2, 4)
    scale = by_col.square().mean(dim=(3, 4))
    order = scale.argsort(dim=2)
    half = sp.tile_in // 2

    def take(cols: torch.Tensor) -> torch.Tensor:
        idx = cols.unsqueeze(3).unsqueeze(4).expand(B, out_dim, cols.shape[2], n_pair, sp.vector_len)
        return by_col.gather(2, idx).reshape(B, out_dim, -1, sp.vector_len)

    low, high = take(order[:, :, :half]), take(order[:, :, half:])
    # 两半各分到 grid*grid/2 个格子；4x4 网格时即 2x4 / 4x2
    nx, ny = (sp.grid, sp.grid // 2) if transpose_grid else (sp.grid // 2, sp.grid)
    return torch.cat([_rect_grid(low, nx, ny), _rect_grid(high, nx, ny)], dim=2)


def _radial_init(points: torch.Tensor, offset: int = 0) -> torch.Tensor:
    """按二维向量模长分位选 K 个真实点，作为确定性的另一类启动。"""
    sp = current_encoder_config()
    B, out_dim, P, _ = points.shape
    K = sp.codebook_size
    order = points.square().sum(dim=3).argsort(dim=2)
    pos = torch.linspace(0, P - 1, K, device=points.device).round().long()
    pos = (pos + offset).clamp_max(P - 1)
    idx = order.gather(2, pos.view(1, 1, K).expand(B, out_dim, K))
    return snap_fp8(points.gather(2, idx.unsqueeze(3).expand(B, out_dim, K, sp.vector_len)))


def _distortion(
    points: torch.Tensor, cb: torch.Tensor, w11: torch.Tensor, w12: torch.Tensor, w22: torch.Tensor
) -> torch.Tensor:
    """返回每个 [B,O] tile 的加权失真。"""
    B, _, P, _ = points.shape

    def wv(w: torch.Tensor) -> torch.Tensor:
        return w.view(B, 1, P, 1) if w.dim() == 2 else w.unsqueeze(3)

    d = points.unsqueeze(3) - cb.unsqueeze(2)
    d1, d2 = d[..., 0], d[..., 1]
    dist = wv(w11) * d1.square() + 2 * wv(w12) * d1 * d2 + wv(w22) * d2.square()
    return dist.amin(dim=3).sum(dim=2)


def _kmeans_once(
    points: torch.Tensor,
    w11: torch.Tensor,
    w12: torch.Tensor,
    w22: torch.Tensor,
    iters: int,
    init: Optional[torch.Tensor],
    config: Optional[VptqEncoderConfig] = None,
) -> torch.Tensor:
    """单次确定性 Lloyd；外层 kmeans_group 负责多启动选择。

    points [B,out_dim,P,V]; w11/w12/w22 [B,P] 或 [B,out_dim,P] 每向量位置的 Hessian 2x2 块
    (v2 传 [B,O,P]: "行"维即 tile 维, 同列的 out-对权重 = H_D 对角)。
    返回码本 [B,out_dim,K,V](float32, 已 snap)。目标 min sum_p ||x_p - c_a(p)||^2_{H_p}。
    """
    sp = current_encoder_config() if config is None else config
    B, out_dim, P, _ = points.shape
    K = sp.codebook_size
    dev = points.device
    cb = _grid_init(points, sp.grid) if init is None else snap_fp8(init.clone())

    def _wv(w: torch.Tensor) -> torch.Tensor:
        return w.view(B, 1, P, 1) if w.dim() == 2 else w.unsqueeze(3)

    w11v, w12v, w22v = _wv(w11), _wv(w12), _wv(w22)
    for _ in range(iters):
        d = points.unsqueeze(3) - cb.unsqueeze(2)  # [B,O,P,K,2]
        d1, d2 = d[..., 0], d[..., 1]
        dist = w11v * d1 * d1 + 2 * w12v * d1 * d2 + w22v * d2 * d2  # [B,O,P,K]
        assign = dist.argmin(dim=3)  # [B,O,P]
        # 度量加权质心: 解 2x2 正规方程 S·c = b
        #   S = Σ H_p = [[S11,S12],[S12,S22]], b = Σ H_p x_p = [Σ(w11x1+w12x2), Σ(w12x1+w22x2)]
        onehot = torch.zeros(B, out_dim, P, K, device=dev, dtype=points.dtype)
        onehot.scatter_(3, assign.unsqueeze(3), 1.0)
        x1 = points[..., 0:1]  # [B,O,P,1] 对 K 广播
        x2 = points[..., 1:2]
        S11 = (onehot * w11v).sum(dim=2)
        S22 = (onehot * w22v).sum(dim=2)
        S12 = (onehot * w12v).sum(dim=2)
        A1 = (onehot * (w11v * x1 + w12v * x2)).sum(dim=2)
        A2 = (onehot * (w12v * x1 + w22v * x2)).sum(dim=2)
        det = S11 * S22 - S12 * S12
        eps = (S11 * S22).clamp_min(1e-30) * 1e-6
        ok = det > eps
        inv = torch.where(ok, 1.0 / det.clamp_min(1e-30), 0.0)
        c1 = inv * (S22 * A1 - S12 * A2)
        c2 = inv * (S11 * A2 - S12 * A1)
        # 退化(有权重但方程病态): 对角均值; 空簇: 保留原质心(随后由回填分支处理)
        has_w = (S11 + S22) > 0
        m1 = A1 / S11.clamp_min(1e-30)
        m2 = A2 / S22.clamp_min(1e-30)
        c1 = torch.where(ok & has_w, c1, torch.where(has_w, m1, cb[..., 0]))
        c2 = torch.where(ok & has_w, c2, torch.where(has_w, m2, cb[..., 1]))
        new_cb = snap_fp8(torch.stack([c1, c2], dim=-1))
        # 空簇回填: 每个空簇取一个互不相同的最远分配点重播(同样 snap 到网格)
        empty = ~has_w  # [B,O,K]
        if bool(empty.any()):
            pd = dist.gather(3, assign.unsqueeze(3)).squeeze(3)  # [B,O,P]
            top_idx = pd.topk(min(P, 32), dim=2).indices  # [B,O,S] 距离降序
            top_pts = points.gather(2, top_idx.unsqueeze(3).expand(B, out_dim, top_idx.shape[2], 2))
            rank = (empty.long().cumsum(dim=2) - 1).clamp(0, top_idx.shape[2] - 1)
            seed = top_pts.gather(2, rank.unsqueeze(3).expand(B, out_dim, K, 2))
            # 种子必须 snap 到 FP8 网格: 否则末轮仍为空的簇会把原始权重点带进码本,
            # 量化扫描选中该质心时 W_hat 出现非 FP8 值(违反码本 E4M3 规格)
            seed = snap_fp8(seed)
            new_cb = torch.where(empty.unsqueeze(3), seed, new_cb)
        cb = new_cb
    return cb


def kmeans_group(
    points: torch.Tensor,
    w11: torch.Tensor,
    w12: torch.Tensor,
    w22: torch.Tensor,
    iters: Optional[int] = None,
    init: Optional[torch.Tensor] = None,
    config: Optional[VptqEncoderConfig] = None,
) -> torch.Tensor:
    """K 码字 FP8 k-means；可选尺度分层初始化和逐 tile 多启动择优。

    warm-start 显式传入 init 时严格只跑该起点，保持轮间语义。默认配置下
    只调用一次 _kmeans_once，与历史实现逐位一致。
    """
    sp = current_encoder_config() if config is None else config
    iters = sp.lloyd_iters if iters is None else iters
    if init is not None or not sp.scale_init or sp.restarts == 1:
        start = _stratified_init(points) if init is None and sp.scale_init else init
        return _kmeans_once(points, w11, w12, w22, iters, start, config=sp)

    starts = [
        _grid_init(points, sp.grid),
        _stratified_init(points, False),
        _stratified_init(points, True),
        _radial_init(points),
    ]
    # 第五及以后启动使用偏移后的模长分位，不引入随机状态。
    for shift in range(1, max(1, sp.restarts - len(starts)) + 1):
        starts.append(_radial_init(points, shift))
    starts = starts[: sp.restarts]
    best = _kmeans_once(points, w11, w12, w22, iters, starts[0], config=sp)
    best_loss = _distortion(points, best, w11, w12, w22)
    for start in starts[1:]:
        cand = _kmeans_once(points, w11, w12, w22, iters, start, config=sp)
        loss = _distortion(points, cand, w11, w12, w22)
        use = loss < best_loss
        best = torch.where(use.unsqueeze(2).unsqueeze(3), cand, best)
        best_loss = torch.where(use, loss, best_loss)
    return best


# ------------------------------------------------------- Hessian 逆的 cholesky
#: 分块分解里尾块更新是 O(I³) 的主体，fp32 走 Vector 单元（910B 上实测约
#: 40 TFLOPS 已接近峰值），换 bf16 可走 Cube 单元。默认关闭，用环境变量
#: ``MMS_VPTQ_HINV_GEMM=bf16``（或 ``fp16``）打开——它只改求解路径的数值，属于可选的性能开关。
_HINV_GEMM_DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(os.environ.get("MMS_VPTQ_HINV_GEMM", "").lower())


def _gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if _HINV_GEMM_DTYPE is None:
        return a @ b
    return (a.to(_HINV_GEMM_DTYPE) @ b.to(_HINV_GEMM_DTYPE)).to(a.dtype)


#: Ascend 上 ``solve_triangular`` 的右端是整块 I × I，实测是分块分解的主要耗时
#: （4096 维 B=2：7.98 s → 0.54 s，快 14.8×）；换成"块三角求逆 + GEMM"后 O(I³)
#: 全部落在 GEMM 上，数值与原路径只差 3e-6（浮点顺序）。默认开启，
#: 设 ``MMS_VPTQ_HINV_SOLVE=off`` 可退回原生求解。
_HINV_SOLVE_GEMM = os.environ.get("MMS_VPTQ_HINV_SOLVE", "gemm").lower() not in ("off", "0", "false", "no")

#: Hessian 求逆的实现路径。
#:
#: * ``blocked``（默认）：分块 Cholesky + 全 GEMM。4096 维约 1.5s，是仓库原有的
#:   性能优化；数值与 LAPACK 等价，但浮点累加顺序不同（U 相对差 ~1e-3），
#:   会有约 0.6% 的元素码字翻转，产物不能与 W2A8 位级比对。
#: * ``lapack``：``torch.linalg.cholesky`` + ``cholesky_inverse``，与 W2A8 逐位一致。
#:   Ascend 上 cholesky 是逐元素实现（4096 维约 33s），全量单卡要数百小时，
#:   仅适合小规模验证与产物比对。
#:
#: 切换：``MMS_VPTQ_HINV_IMPL=lapack msmodelslim quant ...``
_HINV_IMPL = os.environ.get("MMS_VPTQ_HINV_IMPL", "blocked").lower()
if _HINV_IMPL not in ("blocked", "lapack"):
    raise ValueError(f"MMS_VPTQ_HINV_IMPL 只能是 blocked 或 lapack，收到 {_HINV_IMPL!r}")


def _tri_inv_lower(L: torch.Tensor, blk: int = 256) -> torch.Tensor:
    """下三角矩阵求逆（全 GEMM），返回 M 使 L M = I。"""
    B, in_dim, _ = L.shape
    M = torch.zeros_like(L)
    for i in range(0, in_dim, blk):
        i1 = min(i + blk, in_dim)
        n = i1 - i
        eye = torch.eye(n, device=L.device, dtype=L.dtype).expand(B, n, n).contiguous()
        Mii = torch.linalg.solve_triangular(L[:, i:i1, i:i1], eye, upper=False)
        M[:, i:i1, i:i1] = Mii
        if i:
            # M[i,:i] = -M_ii · L[i,:i] · M[:i,:i]
            M[:, i:i1, :i] = -_gemm(Mii, _gemm(L[:, i:i1, :i], M[:, :i, :i]))
    return M


def blocked_cholesky(
    H: torch.Tensor, blk: int = 256, safe: bool = False
) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """分块 Cholesky，H [B,I,I] 对称正定 -> L [B,I,I] 下三角，H = L Lᵀ。

    为什么不用 `torch.linalg.cholesky`：Ascend 后端的 cholesky 是逐元素实现，实测
    4096 维 fp32 单矩阵要 33 s（≈2 GFLOPS），而同一张卡的 GEMM 有几十 GFLOPS。
    这里把 out_dim(I³) 的主体放进 GEMM（尾块更新）与 `solve_triangular`（对角块求解），
    只有 blk×blk 的小对角块走真正的 cholesky，实测 4096 维降到 ~1.5 s。

    数值上与原实现等价（同一算法按块展开），批维 B 一并处理。

    ``safe=True`` 时对角块改用 ``cholesky_ex(check_errors=False)``，非正定不再触发
    设备断言（aivec trap 507035 当场杀进程），而是返回 ``(L, info)``——info 标记
    哪些矩阵分解失败。失败块与由它推出的三角逆用 0 填充，保证后续 GEMM 不被 NaN
    污染。返回类型随 ``safe`` 变化：默认只返回 ``L``，保持既有调用点不变。
    """
    B, in_dim, _ = H.shape
    L = torch.zeros_like(H)
    info_all = torch.zeros(B, dtype=torch.int32, device=H.device) if safe else None
    eye = None
    for j in range(0, in_dim, blk):
        j1 = min(j + blk, in_dim)
        a = H[:, j:j1, j:j1]
        if j:
            a = a - _gemm(L[:, j:j1, :j], L[:, j:j1, :j].transpose(1, 2))
        if safe:
            lj, info = torch.linalg.cholesky_ex(a, check_errors=False)
            info_all = torch.maximum(info_all, info.to(torch.int32))
            lj = torch.where(torch.isfinite(lj), lj, torch.zeros_like(lj))
        else:
            lj = torch.linalg.cholesky(a)  # [B,blk,blk]
        L[:, j:j1, j:j1] = lj
        if j1 < in_dim:
            rhs = H[:, j1:, j:j1]
            if j:
                rhs = rhs - _gemm(L[:, j1:, :j], L[:, j:j1, :j].transpose(1, 2))
            if eye is None or eye.shape[0] != lj.shape[1]:
                eye = torch.eye(lj.shape[1], device=H.device, dtype=H.dtype)
            # X = rhs·L_jj^-T  <=>  Xᵀ = L_jj^-1·rhsᵀ
            if _HINV_SOLVE_GEMM:
                lj_inv = torch.linalg.solve_triangular(lj, eye.expand(lj.shape[0], -1, -1).contiguous(), upper=False)
                if safe:
                    lj_inv = torch.where(torch.isfinite(lj_inv), lj_inv, torch.zeros_like(lj_inv))
                L[:, j1:, j:j1] = _gemm(rhs, lj_inv.transpose(1, 2))
            else:
                L[:, j1:, j:j1] = torch.linalg.solve_triangular(lj, rhs.transpose(1, 2), upper=False).transpose(1, 2)
    return (L, info_all) if safe else L


def _default_hinv_threads() -> int:
    """按本进程可用的 CPU 数给出线程数（每 3 核 1 个）。

    每 rank 被 ``bind_npu_cpus`` 绑在一段不重叠的核上，用 affinity 而非 ``nproc``：
    容器里 ``nproc`` 可能报 1（本机就是这样）而 affinity 才是真实可用的核。
    """
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # 非 Linux 平台
        cpus = os.cpu_count() or 1
    return max(1, cpus // 3)


def _should_probe_damping(H: torch.Tensor) -> bool:
    """是否需要走 :func:`_hinv_device_safe`。

    只在 NPU 上需要——CPU/CUDA 的 cholesky 会正常抛 ``_LinAlgError``，原生重试有效。
    """
    return bool(getattr(H, "is_npu", False)) or str(H.device).startswith("npu")


def _hinv_device_safe(
    H: torch.Tensor, d: torch.Tensor, mu: torch.Tensor, damp: float, max_k: int = 8
) -> Tuple[Optional[torch.Tensor], int]:
    """设备侧算完 ``build_hinv`` 的整条链路，非正定**不崩进程**。

    与 ``_HINV_IMPL == 'lapack'`` 分支同算法同顺序，区别只在用
    ``cholesky_ex(check_errors=False)`` 取代 ``cholesky``：NPU 的 cholesky 遇到
    非正定直接设备断言（aivec trap 507035 当场杀进程），阻尼重试是死代码；
    ``cholesky_ex`` 则正常返回 ``info`` 标记失败矩阵，因此可以逐级加码重试。

    实测 B=32、4096 维约 3.4s/次。

    返回 ``(U 或 None, k)``：``U`` 非 None 表示成功，``k`` 是用到的阻尼级数；
    ``U`` 为 None 且 ``k >= max_k`` 表示 8 级阻尼都不可行，调用方应抛错。
    """
    in_dim = H.shape[-1]
    step = mu * damp
    for k in range(max_k):
        Hk = H.clone()
        Hk.diagonal(dim1=1, dim2=2).copy_(d + step * (10.0**k))
        try:
            L, info1 = blocked_cholesky(Hk, safe=True)
            if bool((info1 != 0).any()):
                continue  # 首次分解就失败，加码重试
            if _HINV_SOLVE_GEMM:
                M = _tri_inv_lower(L)
            else:
                eye = torch.eye(in_dim, device=L.device, dtype=L.dtype).expand(L.shape[0], in_dim, in_dim)
                M = torch.linalg.solve_triangular(L, eye.contiguous(), upper=False)
            Hinv = _gemm(M.transpose(1, 2), M)
            Hinv = (Hinv + Hinv.transpose(1, 2)) * 0.5
            U, info2 = blocked_cholesky(Hinv, safe=True)
            if bool((info2 != 0).any()):
                continue  # 第二次分解失败（条件数更差）
            U = U.transpose(1, 2).contiguous()
            if not bool(torch.isfinite(U).all()):
                continue
            if k:
                get_logger().warning("build_hinv: 设备侧需加码阻尼 k=%d (mu=%.3e) 才能完成整条链路", k, float(mu))
            return U, k
        except Exception:  # noqa: BLE001  该 k 不可行，继续加码  # nosec B112
            continue
    return None, max_k


def build_hinv(
    H: torch.Tensor, damp: float = 0.01, scale: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """H [B,I,I] fp32 -> (对角 hdiag [B,I], Hinv 的上三角 cholesky U [B,I,I])。GPTQ 约定。

    scale [B,in_dim] 传入时在 clone 上折叠 H_D = diag(s)·H·diag(s)(enable_norm, v2):
    调用方的 H 保持原样(G6 仍按原 Hessian 计误差); k-means 权重请用 s²·diag(H)。
    """
    B, in_dim = H.shape[0], H.shape[-1]
    H = H.clone()
    if scale is not None:
        H = H * scale.view(B, 1, in_dim) * scale.view(B, in_dim, 1)
    dead = H.diagonal(dim1=1, dim2=2) <= 0  # [B,I]
    if bool(dead.any()):  # 死列: 该行/列置零、对角置 1 防奇异(GPTQ 标准做法)
        eye = torch.eye(in_dim, device=H.device, dtype=H.dtype)
        row_or_col = dead.unsqueeze(2) | dead.unsqueeze(1)  # [B,I,I]
        row_and_col = dead.unsqueeze(2) & dead.unsqueeze(1)
        H = torch.where(row_and_col, eye.expand(B, in_dim, in_dim), torch.where(row_or_col, torch.zeros_like(H), H))
    d = H.diagonal(dim1=1, dim2=2).clone()  # [B,I] 注意: 默认 diagonal 是 dim0/dim1!
    # 与 W2A8 ``vptq_fp8_ops.build_hinv`` 严格一致：**整批共用一个标量 mu**。
    # 注：这在 B>1 时会让同批不同矩阵共用同一阻尼量级（量级差异被拉平），物理上不如
    # 逐样本取值严谨；此处刻意保持与 W2A8 一致，以保证两侧产物可比。
    mu = d.mean()
    U = None
    last: Optional[Exception] = None
    # NPU 的 cholesky 遇到非正定**不抛 Python 异常**：设备侧 `arch35/cholesky_arch35.h`
    # 的 `FactorPanelTriu` 直接 [ASSERT]（pivot > 0 失败），aivec trap 507035 当场杀进程。
    # 因此下面 `except` 的阻尼重试在 NPU 上是死代码——第一轮就死了，永远进不了 k=1。
    #
    # 修法：改用 :func:`_hinv_device_safe`，在设备上用 cholesky_ex 跑完整条链路
    # （首次分解 + 求逆 + 第二次分解）。cholesky_ex 遇非正定只返回 info 标记失败矩阵，
    # 因此阻尼可以逐级加码重试，不再需要 CPU 预判来"探路"。
    # 相比 CPU 预判快数倍（B=32/I=4096 实测 3.4s vs 13.8s），数值不逐位一致
    # （U 相对差 ~1e-5~3e-4），但量化误差等价（实测两路径差 0.002%）。
    if _should_probe_damping(H):
        u_dev, k_dev = _hinv_device_safe(H, d, mu, damp)
        if u_dev is not None:
            hdiag = H.diagonal(dim1=1, dim2=2).detach().clone()
            return hdiag, u_dev
        raise RuntimeError(f"cholesky 失败(阻尼加码无效): 8 级阻尼后仍不可分解, in_dim={in_dim}, B={B}")
    k_start = 0
    for k in range(k_start, 8):  # 阻尼逐级加码直到 cholesky 成功
        H.diagonal(dim1=1, dim2=2).copy_(d + (mu * damp * (10.0**k)).expand_as(d))
        try:
            if _HINV_IMPL == "lapack":
                # 与 W2A8 逐位可比：torch.linalg.cholesky + cholesky_inverse。
                # 代价极大——Ascend 上 cholesky 是逐元素实现，4096 维单矩阵约 33s
                # （~2 GFLOPS），全量 33024 个矩阵单卡要数百小时。
                L = torch.linalg.cholesky(H)  # H = L Lᵀ
                # GPTQ 需要 H^-1 的"上三角 cholesky"：U^T U = H^-1
                U = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
            else:
                # 默认：分块 Cholesky + 全 GEMM 求逆，4096 维约 1.5s（快 ~20x）。
                # 数值与 lapack 路径等价，仅浮点累加顺序不同（U 相对差 ~1e-3），
                # 会使约 0.6% 的元素码字翻转，故产物不能与 W2A8 位级比对。
                L = blocked_cholesky(H)  # H = L Lᵀ
                if _HINV_SOLVE_GEMM:
                    M = _tri_inv_lower(L)
                else:
                    eye = torch.eye(in_dim, device=L.device, dtype=L.dtype).expand(L.shape[0], in_dim, in_dim)
                    M = torch.linalg.solve_triangular(L, eye.contiguous(), upper=False)
                Hinv = _gemm(M.transpose(1, 2), M)
                Hinv = (Hinv + Hinv.transpose(1, 2)) * 0.5  # 抵消 GEMM 的轻微不对称
                U = blocked_cholesky(Hinv).transpose(1, 2).contiguous()
            break
        except Exception as exc:  # noqa: BLE001
            last = exc
            continue
    if U is None:
        raise RuntimeError(f"cholesky 失败(阻尼加码无效): {last}")
    hdiag = H.diagonal(dim1=1, dim2=2).detach().clone()
    return hdiag, U


# ------------------------------------------------------------- enable_norm 列尺度
def col_scale(sigma: torch.Tensor, hdiag: torch.Tensor, col_absmax: torch.Tensor, alpha: float) -> torch.Tensor:
    """v2 enable_norm 列尺度(设计稿 3.1, 无 bias, 权重域折叠):

        s_j = sigma_j · (h_j / h̄)^α ,  再全局量程归一

    sigma/hdiag/col_absmax 均 [B,in_dim]: 列 rms、原始 Hessian 对角、逐列绝对峰值
    (w1/w3 共享 Hessian 时传两矩阵的逐列 max, 一套 s 服务两个矩阵)。
    返回 [B,in_dim] 正尺度。约定:
      * h 按 p99 截断防单列独占分辨率; 死列(h<=0)的 α 因子取 1(避免 s→0 除零,
        其 k-means 权重 s²h=0、build_hinv 死列置恒等, 不影响量化目标);
      * 全局量程归一: 末尾统一缩放 s 使 max|W/s| = 448(E4M3 有限值上限), D 域点云
        用满正常区。纯正常数缩放不改变任何指派/损失, 只把 E4M3 网格对到点云尺度。
    """
    s = sigma.clamp_min(1e-12)
    if alpha != 0.0:
        h = hdiag.clamp_min(0)
        hbar = h.mean(dim=1, keepdim=True).clamp_min(1e-12)
        r = (h / hbar).clamp_min(1e-30).pow(alpha)
        r = torch.where(h > 0, r, torch.ones_like(r))  # 死列: α 因子取 1
        s = s * r
    d_max = (col_absmax.clamp_min(1e-30) / s).amax(dim=1, keepdim=True)  # [B,1]
    return s * (d_max / 448.0)


def tile_points(blk: torch.Tensor, config: Optional[VptqEncoderConfig] = None) -> torch.Tensor:
    """[B,O,L] -> tile 化点云 [B, nt*Tb, P, V](量化与离线探针共用, 单一实现)。

    tile 索引 = t_local*Tb + row_tile; 向量 v = (行对 p, 列 q):
    u_v = D[tile_out·row_tile + V·p : +V, tile_in·t_local + q](同列相邻 V 行)。
    """
    sp = current_encoder_config() if config is None else config
    V = sp.vector_len
    B, out_dim, L = blk.shape
    Tb, nt = out_dim // sp.tile_out, L // sp.tile_in
    n_pair, P = sp.tile_out // V, (sp.tile_out // V) * sp.tile_in
    X = blk.view(B, Tb, sp.tile_out, nt, sp.tile_in).permute(0, 3, 1, 2, 4)
    return (
        X.reshape(B, nt * Tb, sp.tile_out, sp.tile_in)
        .view(B, nt * Tb, n_pair, V, sp.tile_in)
        .permute(0, 1, 2, 4, 3)
        .reshape(B, nt * Tb, P, V)
    )


# ------------------------------------------------- VPTQ 量化(批量跨 expert)


def _sresd_setup(
    D_orig: torch.Tensor,
    W_hat: torch.Tensor,
    hd: torch.Tensor,
    col_s: Optional[torch.Tensor],
    sresd: Dict[str, Any],
    lloyd_iters: int,
    config: Optional[VptqEncoderConfig] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """选择性残差(09-07 用户方案): 轮 1 后定选中列 + 拟合逐专家残差码本。

    E_j = hd_j · Σ_r (D−Q1)²_rj(Q1=轮 1 重建的 D 域); sresd["scores"] 传入时改用
    外部分数(k2 准则, 高者先选)。每专家取 top-frac 列; 残差码本逐专家一套
    (K2=grid², 拟合点=选中列全部 out 行对), s_r=残差 absmax/448 后 snap E4M3。
    残差只进重构值(q1+s_r·q2), 不落任何新张量——容器/serving 布局不变。
    """
    sp = current_encoder_config() if config is None else config
    V = sp.vector_len
    B, out_dim, in_dim = D_orig.shape
    dev = D_orig.device
    Q1 = W_hat if col_s is None else W_hat / col_s.view(B, 1, in_dim)
    r_err = D_orig - Q1  # [B,O,I]
    E = hd * r_err.pow(2).sum(dim=1)  # [B,I] 误差能量
    scores = sresd.get("scores")
    key = scores if scores is not None else E
    n_sel = max(1, int(round(in_dim * float(sresd.get("frac", 0.30)))))
    sel = torch.zeros(B, in_dim, dtype=torch.bool, device=dev)
    sel.scatter_(1, key.topk(n_sel, dim=1).indices, True)
    # 残差点云: 选中列 × 全部 out 行对 -> [B, P, V]
    r_pairs = torch.empty(B, out_dim // V, V, n_sel, dtype=r_err.dtype, device=dev)
    w_sel = torch.empty(B, out_dim // V, n_sel, dtype=hd.dtype, device=dev)
    for b in range(B):
        r_pairs[b] = r_err[b][:, sel[b]].view(out_dim // V, V, n_sel)
        w_sel[b] = hd[b, sel[b]].expand(out_dim // V, n_sel)
    r_cloud = r_pairs.permute(0, 3, 1, 2).reshape(B, n_sel * (out_dim // V), V)
    w_vec = w_sel.reshape(B, -1)
    s_r = r_cloud.abs().amax(dim=(1, 2)).clamp_min(1e-30) / 448.0  # [B]
    k2n = int(sresd.get("k", sp.codebook_size))
    assert k2n == sp.grid * sp.grid, f"残差码本规模须等于初始化网格 {sp.grid}x{sp.grid}"  # nosec B101
    cb2 = kmeans_group(
        (r_cloud / s_r.view(B, 1, 1)).unsqueeze(1), w_vec, torch.zeros_like(w_vec), w_vec, iters=lloyd_iters, config=sp
    ).squeeze(1)  # [B,K2,V] 已 snap
    assert torch.isfinite(cb2).all() and torch.equal(snap_fp8(cb2), cb2), "残差码本存在未 snap 到 E4M3 网格的质心"  # nosec B101
    st = sresd.setdefault("stats", {})
    st["n_sel"] = n_sel
    st["err_mass_sel"] = float((E * sel).sum() / E.sum().clamp_min(1e-30))
    st["res_scale_med"] = float(s_r.median())
    sresd["_debug"] = {"sel": sel, "cb2": cb2, "s_r": s_r}  # 诊断钩子(trial 分析用)
    return sel, cb2, s_r


def quantize_matrix_batch(
    W: torch.Tensor,
    hd: torch.Tensor,
    col_s: Optional[torch.Tensor],
    hinv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    rounds: int = 2,
    lloyd_iters: Optional[int] = None,
    fb: Optional[int] = None,
    k: Optional[int] = None,
    sresd: Optional[Dict[str, Any]] = None,
    return_packed: bool = False,
    config: Optional[VptqEncoderConfig] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
    """对一组同形矩阵做 v2 VPTQ 量化(向量沿 out; tile_out×tile_in 共享码本; 列序 GPTQ)。

    W [B,out_dim,in_dim] float32(已行归一化); hd [B,in_dim] 折算 Hessian H_D=diag(s)·H·diag(s) 的对角
    (= s²·h, k-means 指派权重, 同列 tile_out//V 个 out-对同权); col_s [B,in_dim] enable_norm 列尺度
    (None 则 D=W); hinv 传 build_hinv(H, scale=col_s) 的结果(w1/w3 共享同一折算 Hessian)。
    返回重建 W_hat [B,out_dim,in_dim] = D̂·col_s——已折回 W 的行归一域, D̂ 分量均在 FP8 网格上。

    sresd(选择性残差, 仅 w2): {"frac","k","scores"可选}。轮 1 = 单级量化逐位不动;
    轮间选 top-frac 列并拟合残差码本; 轮 2 选中列做联合指派 argmin_{k1,k2}
    ||(w−c1−s_r·c2)/u||²。未选中列仅经误差反馈流间接耦合(非逐位不变)。stats 回填
    进 sresd["stats"](选中列误差质量占比等)。
    """
    sp = current_encoder_config() if config is None else config
    V = sp.vector_len
    lloyd_iters = sp.lloyd_iters if lloyd_iters is None else lloyd_iters
    fb = sp.group if fb is None else fb
    k = sp.codebook_size if k is None else k
    B, out_dim, in_dim = W.shape
    dev = W.device
    # 整行比一个反馈块还窄时退化为单块（等价于不分块）；否则要求严格整除。
    if in_dim % sp.tile_in == 0 and in_dim < fb:
        fb = in_dim
    if not (out_dim % sp.tile_out == 0 and in_dim % fb == 0 and fb % sp.tile_in == 0):
        raise ValueError(
            f"矩阵形状 {tuple(W.shape)} 与规格不匹配: 需 out_dim%tile_out({sp.tile_out})==0, "
            f"I%group({fb})==0, group%tile_in({sp.tile_in})==0"
        )
    assert hinv is not None, "v2 须显式传入 build_hinv(H_D) 的 U(折算域反馈)"  # nosec B101
    if sresd is not None:
        assert rounds >= 2, "选择性残差需要 rounds>=2(轮 1 定选列, 轮 2 上残差)"  # nosec B101
    assert not (return_packed and sresd is not None), (  # nosec B101
        "W2A8 落盘暂不支持选择性残差码本(sresd): 索引会退化为两码本联合指派, 无法用单一码本表达"
    )
    _, U = hinv
    Tb = out_dim // sp.tile_out  # 行 tile 数
    nt = fb // sp.tile_in  # 每反馈块内 in-tile 数
    n_pair = sp.tile_out // V  # 每 tile 行对数
    P = n_pair * sp.tile_in  # 每 tile 向量数
    D_orig = W / col_s.view(B, 1, in_dim) if col_s is not None else W.clone()
    W_hat = torch.empty_like(W)
    prev_cb: Optional[torch.Tensor] = None
    sel: Optional[torch.Tensor] = None  # 选择性残差: 选中列 [B,I] bool(轮 1 后定)
    cb2: Optional[torch.Tensor] = None  # 残差码本(r/s_r 域, 已 snap) [B,K2,2]
    s_r: Optional[torch.Tensor] = None  # 残差量程 [B]
    K2C = int(sresd.get("k", 16)) if sresd is not None else 0
    # W2A8 落盘: 只保留最后一轮的指派索引与码本(前几轮仅作下一轮 warm start)
    pack_idx: List[torch.Tensor] = []
    pack_cb: List[torch.Tensor] = []

    for r in range(rounds):
        F = torch.zeros_like(D_orig)  # 跨块反馈累计(未扫到的列)
        for g in range(in_dim // fb):
            c0, c1 = g * fb, (g + 1) * fb
            Dblk = D_orig[:, :, c0:c1] + F[:, :, c0:c1]  # [B,O,fb]
            pts = tile_points(Dblk, sp)
            # ---- k-means 权重: 同列各行对同权 w_q=H_D[q,q]; 向量分量是相邻行, 行间无 H 耦合
            w_vec = (
                hd[:, c0:c1].view(B, nt, 1, 1, sp.tile_in).expand(B, nt, Tb, n_pair, sp.tile_in).reshape(B, nt * Tb, P)
            )
            zero = torch.zeros_like(w_vec)
            cb = kmeans_group(pts, w_vec, zero, w_vec, iters=lloyd_iters, init=prev_cb if r > 0 else None, config=sp)
            # G5: 码本逐点落在 E4M3 网格(snap 幂等)且有限
            assert torch.isfinite(cb).all(), "码本出现 NaN/Inf"  # nosec B101
            assert torch.equal(snap_fp8(cb), cb), "码本存在未 snap 到 E4M3 网格的质心"  # nosec B101
            prev_cb = cb  # warm start 下一轮
            # ---- GPTQ 列序扫描: 码本是 tile 的(该列用哪个 t_local 的码本), 反馈是列序的
            Qblk = torch.empty_like(Dblk)
            Err = torch.zeros_like(Dblk)  # 除过对角的顺序误差
            Ubb = U[:, c0:c1, c0:c1]
            cbk = cb.view(B, nt, Tb, k, V)
            collect = return_packed and r == rounds - 1
            if collect:
                idx_blk = torch.empty(B, Tb, n_pair, fb, dtype=torch.uint8, device=dev)
                pack_cb.append(cbk.detach().clone())  # [B,nt,Tb,K,V]
            for j in range(fb):  # 块内列序 0..fb-1
                jj = j + c0  # 全局列号
                t_loc = j // sp.tile_in
                cbj = cbk[:, t_loc]  # [B,Tb,K,V]
                u11 = U[:, jj, jj]  # [B]
                w1 = Dblk[:, :, j].view(B, Tb, n_pair, V)  # 同列的全部 out 行对
                eA = (w1.unsqueeze(3) - cbj.unsqueeze(2)) / u11.view(B, 1, 1, 1, 1)
                loss = eA.pow(2).sum(dim=-1)  # [B,Tb,P2,K] GPTQ 顺序损失
                best = loss.argmin(dim=3)  # [B,Tb,P2]
                if collect:
                    idx_blk[:, :, :, j] = best.to(torch.uint8)  # codebook_size<=256 前提
                qhat = (
                    cbj.unsqueeze(2)
                    .expand(B, Tb, n_pair, k, V)
                    .gather(3, best.unsqueeze(3).unsqueeze(4).expand(B, Tb, n_pair, 1, V))
                    .squeeze(3)
                )  # [B,Tb,P2,V]
                qcol = qhat.reshape(B, out_dim)  # 行序还原 row_tile*16+2p+i
                if sel is not None and r > 0:  # 选中列: 联合指派 argmin_{k1,k2}
                    m = sel[:, jj]  # pylint: disable=unsubscriptable-object  # [B] 该列选中的专家
                    if bool(m.any()):
                        w1e = w1.unsqueeze(3).unsqueeze(4)  # [B,Tb,P2,1,1,V]
                        c1e = cbj.unsqueeze(2).unsqueeze(4)  # [B,Tb,1,k,1,V]
                        c2e = s_r.view(B, 1, 1, 1, 1) * cb2.view(B, 1, K2C, V).unsqueeze(2)  # [B,1,1,K2,V]
                        bj = (
                            (w1e - c1e - c2e.unsqueeze(3)).pow(2).sum(dim=-1).view(B, Tb, n_pair, k * K2C).argmin(dim=3)
                        )  # [B,Tb,P2]
                        q1v = (
                            cbj.unsqueeze(2)
                            .expand(B, Tb, n_pair, k, V)
                            .gather(3, (bj // K2C).unsqueeze(3).unsqueeze(4).expand(B, Tb, n_pair, 1, V))
                            .squeeze(3)
                        )
                        q2v = (
                            cb2.view(B, 1, 1, K2C, V)
                            .expand(B, Tb, n_pair, K2C, V)
                            .gather(3, (bj % K2C).unsqueeze(3).unsqueeze(4).expand(B, Tb, n_pair, 1, V))
                            .squeeze(3)
                        )
                        qcol = torch.where(m.view(B, 1), (q1v + s_r.view(B, 1, 1, 1) * q2v).reshape(B, out_dim), qcol)
                Qblk[:, :, j] = qcol
                err = (Dblk[:, :, j] - qcol) / u11.view(B, 1)
                Err[:, :, j] = err
                if j + 1 < fb:  # 块内反馈(每行一条独立误差流)
                    Dblk[:, :, j + 1 :] -= err.unsqueeze(2) * Ubb[:, j, j + 1 :].unsqueeze(1)
            if r == rounds - 1:  # G11: D̂ 每值必属其 tile 码本
                for tl in range(nt):
                    # Qblk 行/列均为主序: view(B, Tb, tile_out, nt, tile_in), 取 t_local=tl 的 tile
                    qv = Qblk.view(B, Tb, sp.tile_out, nt, sp.tile_in)[:, :, :, tl]
                    cj = cbk[:, tl]  # [B,Tb,K,V]
                    hit = (qv.unsqueeze(4).unsqueeze(5) == cj.unsqueeze(2).unsqueeze(2)).any(5).any(4)
                    if cb2 is not None:
                        # 残差列候选集 = tile 码本 ⊕ {c1 + s_r·c2} 和式
                        cand = (cj.unsqueeze(3) + (s_r.view(B, 1, 1, 1) * cb2.view(B, 1, K2C, V)).unsqueeze(2)).reshape(
                            B, Tb, k * K2C, V
                        )
                        hit = hit | (qv.unsqueeze(4).unsqueeze(5) == cand.unsqueeze(2).unsqueeze(2)).any(5).any(4)
                    if not bool(hit.all()):
                        pos = (~hit).nonzero()
                        b_, t_, r_, c_ = pos[0].tolist()
                        jj = c0 + tl * sp.tile_in + c_
                        raise AssertionError(
                            f"G11 块{g} t{tl}: {int((~hit).sum())} 个值不在码本/和式, "
                            f"首例 b{b_} row{r_} 全局列{jj} val={float(Qblk[b_, r_, c_]):.6e} "
                            f"sel={bool(sel[b_, jj]) if sel is not None else None}"
                        )
            W_hat[:, :, c0:c1] = Qblk if col_s is None else Qblk * col_s[:, c0:c1].reshape(B, 1, fb)
            if collect:
                pack_idx.append(idx_blk)
            if c1 < in_dim:  # 跨块一次传播(GPTQ Err@Hinv)
                F[:, :, c1:] -= Err @ U[:, c0:c1, c1:]
        if sresd is not None and r == 0:  # 轮 1 定选列 + 拟合残差码本, 轮 2 才生效
            sel, cb2, s_r = _sresd_setup(D_orig, W_hat, hd, col_s, sresd, lloyd_iters, sp)
    if not return_packed:
        return W_hat
    idx_full = torch.cat(pack_idx, dim=3)  # [B,Tb,n_pair,I]
    cb_full = torch.cat(pack_cb, dim=1)  # [B,I//tile_in,Tb,K,V]
    from .pack import pack_vptq_2bit  # 运行期导入，避免与 pack.py 形成环

    return W_hat, pack_vptq_2bit(idx_full, cb_full, sp)
