# VPTQ 向量后训练量化算法 量化术语百科词条

> **词条类别**：[量化算法](../README.md#2-量化算法)<br>
> **英文名称**：vptq<br>
> **应用领域**：大语言模型极低比特权重量化（W2A8）、码本向量量化

---

## 1. 概述

VPTQ（Vector Post-Training Quantization，向量后训练量化）是一种面向大语言模型的极低比特码本权重量化方法。它把权重按固定形状的 tile 划分成向量点云，用共享的 FP8 E4M3 码本与 4bit 码字索引压缩权重，并借助 Hessian 加权的误差反馈迭代减小重构误差；核心特征是 tile 共享码本、行尺度归一、二阶误差补偿和 W2A8 部署形态（权重 2bit级码本、激活动态 MXFP8）。

---

## 2. 词条介绍

在 W2A8 等极低比特场景下，传统标量量化（如 [MinMax](../minmax/term_minmax.md) 的逐元素舍入）很难在 2bit级位宽下维持精度：每个权重只有很少的离散格点，离群权重会主导量化区间。VPTQ 借鉴向量量化（Vector Quantization）的码本索引思路，把多个权重联合映射到少数质心，同时用二阶信息（Hessian）指导码本拟合与误差反馈，从而在极低位宽下取得比标量量化更低的重构误差。

### 2.1 核心思想

VPTQ 的核心思想是“tile 共享码本 + 行归一 + 二阶误差反馈”：

- 把一个 $[O, I]$ 的线性层权重划分为 $32 \times 32$ 的 tile（`tile_out × tile_in`），每个 tile 内的权重共享一套 $K$ 个 2D 码字（默认 $K=16$、$V=2$），索引只需 4bit；
- 沿输出行做归一尺度 $s_v = \mathrm{absmax}/448$，把归一后的权重压进 FP8 E4M3 可表示的数值区间；
- 用校准激活构造的 Hessian 做加权 k-means 与 GPTQ 式列反馈，多轮迭代降低重构误差。

### 2.2 工作机制

VPTQ 的量化流程可分为五步，与仓库 `VptqEncoder.encode` 的实现逐段对应：

1. **行归一**：按行求最大绝对值，$s_v = \max_j |W_{o,j}| / 448$，得到归一化权重 $W' = W / s_v$，使码本质心落在 E4M3 的有限值范围内；
2. **Hessian 统计**：由校准激活计算每个 Linear 的 $H = X^\top X$（输入二阶矩），用于 k-means 指派权重和 GPTQ 列反馈；
3. **tile k-means**：在每个 tile 内对 2D 向量点云做加权 k-means，质心更新后 snap 到 FP8 E4M3 网格，得到 tile 共享码本；
4. **列反馈**：按 GPTQ 方式用阻尼 Cholesky 求 $H^{-1}$，沿输入列逐列量化并把误差反馈到未量化列，默认迭代 2轮；
5. **装配与落盘**：乘回行尺度 $s_v$，拆成索引 / 码本 / 尺度三件套（`packed_indices` / `codebooks` / `out_dim_scale`），在 W2A8 中交给 AscendV1 保存器落盘。

### 2.3 数学描述

设权重矩阵 $W \in \mathbb{R}^{O \times I}$，按 $32 \times 32$ 划分为 tile。对权重做行归一：

$$
s_v(o) = \frac{\max_j |W_{o,j}|}{448}, \qquad W'_{o,j} = \frac{W_{o,j}}{s_v(o)}
$$

对每个 tile 的 2D 向量点云 $P$，加权 k-means 目标为：

$$
\min_{\{c_k\}} \sum_{p \in P} d(p, c_{k(p)})^2, \qquad c_k \in \mathcal{G}_{\mathrm{E4M3}}
$$

其中：

- $P$：tile 内所有 2D 向量点（沿输出行成对，$V=2$）；
- $c_k$：第 $k$ 个码字（2D 质心，分量落在 E4M3 网格 $\mathcal{G}_{\mathrm{E4M3}}$ 上）；
- $d(\cdot,\cdot)$：加权欧氏距离，权重来自 Hessian 对角；
- $\mathcal{G}_{\mathrm{E4M3}}$：FP8 E4M3 的 253个有限代表值集合。

GPTQ 列反馈沿输入列逐列处理，当前列量化误差按 $H^{-1}$ 传播到尚未量化的列：

$$
\Delta W_{:, j} = -\frac{W'_{:, j} - Q(W'_{:, j})}{(H^{-1})_{jj}} \, H^{-1}_{j, j:}
$$

其中：

- $Q(\cdot)$：码本量化算子；
- $H$：校准激活的二阶矩 $X^\top X$；
- $W'$：行归一后的权重矩阵。

### 2.4 关键性质

- **tile 共享码本**：同一 tile 内多个权重共享一套 $K$ 个码字，索引位宽随 $K$ 变化；默认配置 32×32 tile、$K=16$、$V=2$ 时等效约 2.25bpw；
- **FP8 码本**：码本质心全部落在 E4M3 网格上，落盘直接使用 `float8_e4m3fn`，与推理侧 FP8 加载兼容；
- **二阶误差补偿**：k-means 指派与列反馈都使用校准 Hessian，能降低重构误差；
- **多 shape 自适应**：形状无法整除默认 tile 时，按 `tile_out` 候选（32/16/8/4）与 `group` 自动降级，输入维必须满足 `tile_in`（默认 32）与索引分块宽 16 的对齐；
- **多卡支持**：EP 切分后的专家等 `local_only` 单元本 rank 直接编码，attention / shared_experts 等 `shared` 单元经分布式调度分派到单个 rank 编码后广播。

### 2.5 适用场景

- 大语言模型 MoE 路由专家的极低比特压缩（如 DeepSeek-V4 系列专家权重 W2A8）；
- 需要把权重压到 2bit级、同时保持激活 8bit动态精度的场景；
- 有校准数据、允许一定量化耗时，但希望显著降低权重量化误差的场景。

### 2.6 使用限制

- **激活口径固定**：W2A8 的激活语义固定为 MXFP8 per-block 动态量化（块宽 32、MX 共享指数），不提供配置入口；
- **权重布局硬约束**：落盘索引按 4bit 码字打包、每字节 2个码字，要求 `codebook_size <= 16`；加载侧从索引/码本形状推断 tile（`tile_out = n_b×2V`、`tile_in = 输入维 // nt`），`tile_out` 自适应到 16/8/4 时同样可正确反解；
- **输入维对齐**：`in_features` 必须能被 `tile_in`（默认 32）整除且能被索引分块宽 16 整除（例如 `tile_in=8` 时输入宽 8 仍被判非法、16 合法），输出维必须能被 32/16/8/4 中至少一个整除，不满足则在编码前抛 `ValueError` 明确报错（不再静默跳过）；
- **不落置换与分组字段**：AscendV1 描述里没有 `perm` 字段，也刻意不写 `group_size`；码本的 tile 口径由落盘形状推断；
- **依赖校准数据**：VPTQ 不是免校准算法，需要用校准激活构造 Hessian；未被路由命中的专家按零 Hessian 处理（GPTQ 无补偿）。

---

## 3. 关联流程

- 《[VPTQ 参数配置流程指南](./usage_vptq.md)》：VPTQ 的 YAML 配置、校准数据、导出格式与推理端要求。
- 《[一键量化使用指南](../../../user_guide/usage_one_click_quantization.md)》：一键量化命令与配置协议总览。

---

## 4. 关联词条

- [QuaRot](../quarot/term_quarot.md)：前置术语，VPTQ 实际配方中的前置旋转步骤复用 QuaRot 处理器。
- [GPTQ](../gptq/term_gptq.md)：配套术语，VPTQ 的列反馈扫描借鉴 GPTQ 的二阶误差补偿思路。
- [MinMax](../minmax/term_minmax.md)：对比算法，VPTQ 使用码本向量量化替代标量 MinMax 量化。
- [线性量化](../linear_quant/term_linear_quant.md)：上位概念，VPTQ 是线性层权重量化的一种方法。
- [W4A8 MX 动态量化](../../quantization_schema/linear_layer_quantization/term_w4a8_mx_dynamic.md)：对比模式，VPTQ 在混合精度中常与 MXFP4 回退专家配合使用。
- [W2A8 量化](../../quantization_schema/linear_layer_quantization/term_w2a8.md)：部署形态，VPTQ 对应的线性层量化模式与 AscendV1 落盘格式。
- [AscendV1 量化格式](../../quantization_format/ascendv1/term_ascendv1.md)：配套术语，W2A8 三件套通过 AscendV1 落盘。

---

## 5. 参考文档

1. Liu Y, Wen J, Wang Y, et al. VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language Models. EMNLP 2024. <https://arxiv.org/abs/2409.17066>
2. 《[VPTQ 参数配置流程指南](./usage_vptq.md)》
3. 《[W2A8 量化](../../quantization_schema/linear_layer_quantization/term_w2a8.md)》
