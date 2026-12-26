# W2A8 量化

> **词条类别**：量化数据格式（[线性层量化](README.md)）<br>
> **英文名称**：W2A8<br>
> **应用领域**：大语言模型极低比特权重量化压缩、推理加速<br>
> **承载 IR 类**：`W2A8VptqFakeQuantLinear`（[`msmodelslim/core/quantization_schema/w2a8_vptq.py`](../../../../../msmodelslim/core/quantization_schema/w2a8_vptq.py)）<br>
> **导出类型**：`W2A8`（AscendV1 描述文件标签）

## 1. 概述

W2A8 量化是权重采用 **VPTQ 2bit级码本向量量化**、激活保持 **[MXFP8](../../dtype_ops/term_mxfp8.md) per-block 动态量化**的极低比特线性层方案，落盘为 AscendV1 的 `W2A8` 格式。每个被量化的线性层权重由 3 个张量完整描述：4bit 码字索引（每字节2个码字）、tile 共享 [FP8（E4M3）](../../dtype_ops/term_fp8.md) 码本和行尺度；激活侧不落盘，部署时按块在线计算共享指数。它解决 2bit级权重位宽下标量量化误差过大的问题：相比 [W4A8 MX 动态量化](term_w4a8_mx_dynamic.md) 的权重 MXFP4，权重访存进一步降至约 2.25bpw，同时借助码本与 Hessian 加权误差反馈控制重构误差。

---

## 2. 词条介绍

### 2.1 模式规格

| 维度 | 取值 | 说明 |
|------|------|------|
| 量化对象 | 权重 W、激活 A | 线性层矩阵乘两侧的张量 |
| 位宽 | W 2bit级（等效约2.25bpw），A 8bit | 权重以 4bit 码字索引（2个/字节）+ tile 共享码本 + 行尺度表达；默认 32×32 tile、K=16、V=2 时约 2.25bpw |
| 数据类型 | 权重 VPTQ 码本；激活 MXFP8 | 权重码本为 E4M3 位码；激活为 MXFP8（每32元素共享一个 E8M0 指数） |
| 参数获取方式 | 激活动态 / 权重静态 | 激活块级共享指数前向在线统计；权重码本与行尺度在量化阶段由校准激活构造 Hessian 后固化 |
| 量化粒度 | 权重 tile 共享码本 + per-row 尺度；激活 per-block（32元素） | 权重按 `tile_out × tile_in` 共享一套码本（默认 32×32，形状自适应时 `tile_out` 可降级为 16/8/4），向量沿输出行长度 `V=2`，行尺度每输出行一个；激活最后一维按32元素分块 |
| 对称性 | 对称 | 仅码本与尺度，无 offset |

### 2.2 量化与重建公式

权重先按输出行做归一，再在 tile 内做码本量化：

$$s_v(o) = \frac{\max_j |W_{o,j}|}{448}, \qquad W'_{o,j} = \frac{W_{o,j}}{s_v(o)}$$

$$W_{o,j} \approx s_v(o) \cdot C\left[\left\lfloor \frac{o}{\mathrm{tile\_out}} \right\rfloor,\ \left\lfloor \frac{j}{\mathrm{tile\_in}} \right\rfloor,\ k(o,j),\ o \bmod V\right]$$

其中：

- $W$：待量化的线性层权重矩阵，形状 $[O, I]$；
- $s_v(o)$：第 $o$ 个输出行的行尺度，$448$ 为 E4M3 有限最大值；
- $W'$：行归一后的权重，码本质心落在 E4M3 网格上；
- $C$：tile 共享码本，默认每 tile 16个码字、码字为长度 $V=2$ 的向量（沿输出行方向）；
- $k(o,j)$：权重 $(o,j)$ 的 4bit 码字编号，由 Hessian 加权 k-means 与 GPTQ 列反馈求得；
- $V$：向量长度，固定为 2（相邻输出行成对）。

激活采用 [MXFP8](../../dtype_ops/term_mxfp8.md) 动态量化：块内元素格式为 E4M3，沿最后一维按 32 元素分块，每块共享一个 E8M0 指数，共享指数在前向在线计算、无需校准；量化公式（含减去元素格式 $e_{\max}$、指数范围与全零块处理）见《[MXFP8](../../dtype_ops/term_mxfp8.md#22-量化公式)》第 2.2 节。

码本求解（tile 内加权 k-means、E4M3 网格质心、GPTQ 列反馈）详见 [VPTQ 向量后训练量化算法](../../quantization_algorithm/vptq/term_vptq.md)。

### 2.3 与其他模式的关系

- **与 [W4A8 MX 动态量化](term_w4a8_mx_dynamic.md)（激活同为 MXFP8 per-block 动态，权重压缩方式不同）**
  - 本模式（VPTQ 2bit级码本）：优势是权重访存降至约 2.25bpw，码本向量量化与 Hessian 加权误差反馈能降低极低比特下的重构误差；劣势是权重依赖校准数据求解码本、解码链路更复杂，推理侧需支持 `W2A8` 加载路径。
  - W4A8 MX：优势是权重 MXFP4 无需校准、硬件算子生态更直接；劣势是权重访存约为本模式的 2倍。

- **与 [W4A4 MX 动态量化](term_w4a4_mx_dynamic.md)（权重同为极低比特，激活位宽不同）**
  - 本模式：优势是激活保持 8bit 动态 MXFP8，远离最敏感的激活量化误差；劣势是权重需要码本解码，计算路径依赖推理框架适配。
  - W4A4 MX：优势是权重与激活均为 4bit、压缩更彻底；劣势是激活 4bit 精度风险高。

- **与 [W8A8 MX 动态量化](term_w8a8_mx_dynamic.md)（同为 MX 动态激活，权重位宽不同）**
  - 本模式：优势是权重访存约为 W8A8 的 1/4；劣势是权重精度风险高、需要校准与码本解码。
  - W8A8 MX：优势是权重 8bit 精度更稳、无需校准；劣势是权重访存仅减半。

- **与 [W8A8 静态量化](term_w8a8_static.md)（传统 8bit 静态方案）**
  - 本模式：优势是权重极致压缩；劣势是依赖校准与专用解码，算子生态弱于 INT8。

### 2.4 交付件格式（AscendV1）

W2A8 通过 AscendV1 格式落盘，每个被量化的 `nn.Linear`（`prefix` 为模块全名，如 `layers.0.ffn.experts.0.w1`）写出 3个权重相关张量与可选的偏置。格式整体约定见《[AscendV1 量化格式](../../quantization_format/ascendv1/term_ascendv1.md)》。

#### 2.4.1 描述文件

`quant_model_description.json` 是「张量名 → 量化类型」的扁平映射，W2A8 条目如下：

```json
{
  "version": "1.0.0",
  "model_quant_type": "W2A8",
  "group_size": 32,
  "metadata": {},
  "optional": {},
  "layers.0.ffn.experts.0.w1.packed_indices": "W2A8",
  "layers.0.ffn.experts.0.w1.codebooks": "W2A8",
  "layers.0.ffn.experts.0.w1.out_dim_scale": "W2A8",
  "layers.0.ffn.experts.0.w2.packed_indices": "W2A8",
  "layers.0.ffn.experts.0.w2.codebooks": "W2A8",
  "layers.0.ffn.experts.0.w2.out_dim_scale": "W2A8"
}
```

说明：

| 字段 | 说明 |
| --- | --- |
| `version` | AscendV1 版本，固定 `"1.0.0"` |
| `model_quant_type` | 全模型优先级最高的量化类型；`W2A8` 在 `QUANT_TYPE_PRIORITY` 中优先级最高，混合精度模型里只要存在 W2A8 即记为 `W2A8` |
| `group_size` | 文件级字段，来自其它 MXFP 量化器；**VPTQ 自身不写 `group_size`，也不写 `weight_group_sizes`** |
| `{prefix}.packed_indices` | 4bit 码字索引（2个/字节），标签 `W2A8` |
| `{prefix}.codebooks` | E4M3 位码的 tile 共享码本，标签 `W2A8` |
| `{prefix}.out_dim_scale` | 行尺度 `s_v`，标签 `W2A8` |
| `{prefix}.bias`（可选） | 偏置，标签 `FLOAT`，原精度 `float32`；DeepSeek 专家无 bias，实际不出现 |

#### 2.4.2 张量定义

设被量化 Linear 的权重形状为 `[O, I]`（`O` 输出维、`I` 输入维），码本码字数 `K`、向量长度 `V`（固定为 2）、tile 口径 `tile_out × tile_in`（默认 `32 × 32`，形状自适应时 `tile_out` 可降级为 16/8/4）：

| 键 | dtype | 形状 | 含义 |
| --- | --- | --- | --- |
| `{prefix}.packed_indices` | `uint8` | `[O//tile_out, I//16, 16, n_b]`（默认 `[O//32, I//16, 16, 8]`） | 4bit 码字索引，2个/字节；`n_b = tile_out // (2V)` |
| `{prefix}.codebooks` | `float8_e4m3fn` | `[O//tile_out, I//tile_in, K, V]`（默认 `[O//32, I//32, K, V]`） | E4M3 位码的 tile 共享码本 |
| `{prefix}.out_dim_scale` | `uint64` | `[O]` | 行尺度 `s_v`（FP32 位模式存低 32 位） |
| `{prefix}.bias`（可选） | `float32` | `[O]` | 标 `FLOAT`，原精度保留；DeepSeek 专家无 bias，实际不出现 |

> 注：IR 内存里 `weight_index` 已按打包布局保存，落盘直接写该张量，形状即上表的 `[O//tile_out, I//16, 16, n_b]`（默认 `[O//32, I//16, 16, 8]`）。

#### 2.4.3 位布局

**packed_indices** 四轴依次为 `[Tb, k16, ki, b]`（下以默认 32×32 tile、`V=2` 为例）：

- `Tb = O // tile_out`：输出行 tile 数（默认 `tile_out=32` 时 `Tb = O // 32`）；
- `k16 = I // 16`：输入列 16块数；
- `ki ∈ [0, 16)`：块内输入列下标，输入列号 `j = 16 * k16 + ki`；
- `b ∈ [0, n_b)`：字节下标，`n_b = tile_out // (2 * V)`（默认 `tile_out=32, V=2` 时 `n_b=8`），第 `b` 个字节覆盖该输出 tile 内的 `2V` 行 `[2V*b, 2V*b + 2V)`。

半字节约定（**低半字节在前**）：

- 低 4 位（`byte & 0x0F`）= 行 `2V*b`、`2V*b+V-1` 这一组（`n_pair = 2b`）的码字编号；默认 `V=2` 时即行 `4b`、`4b+1`；
- 高 4 位（`byte >> 4`）= 行 `2V*b+V`、`2V*b+2V-1` 这一组（`n_pair = 2b+1`）的码字编号；默认 `V=2` 时即行 `4b+2`、`4b+3`。

一个 4bit 码字覆盖 `V` 个相邻输出行（行对），即 4bit 索引 / 2权重 → 索引侧 2bpw；码字编号范围 `0 .. K-1`（要求 `K <= 16`）。

**codebooks** 四轴依次为 `[Tb, nt, K, V]`：

- `Tb = O // tile_out`：输出行 tile 数（N tile 在前；默认 `tile_out=32`）；
- `nt = I // tile_in`：输入列 tile 数（K tile 在后；默认 `tile_in=32`）；
- `K`：码字数（默认 16）；
- `V`：向量长度，固定为 2（行对方向）。

每个 `[o//tile_out, j//tile_in]` 的 tile 共享一套码本；码本内容为 E4M3 位码，落盘前按字节视图转成 `float8_e4m3fn`（不做数值 `.to()` 转换）。

**out_dim_scale** 为 `[O]` 的 `uint64`，每行一个：

- 低 32 位 = `float32` 位模式（`view(uint32)`）；
- **低 13 位被显式清零**（`bits & 0xFFFFE000`，等效 10 位尾数），推理侧会校验并拒绝不符合的权重；
- 高 32 位为 0。

数值含义为行归一尺度 `s_v = absmax(row) / 448`（`448` 为 E4M3 有限最大值），用于把归一化后的码本值还原到权重域。加载侧按重建公式还原权重：

```text
W[o, j] = out_dim_scale_fp32[o] * codebook[o // tile_out, j // tile_in, k(o, j), o % V]
```

- `out_dim_scale_fp32[o]`：取 `out_dim_scale[o]` 低 32 位解释为 `float32`；
- `k(o, j)`：由 `packed_indices` 中对应 `(o, j)` 的半字节取值；
- 行 `o` 所在的 `n_pair` 决定使用该字节的低/高半字节，`v = o % V` 决定码本最后一维的分量（默认 `V=2` 时 `o % 2`）。

等价地，加载侧可直接用 `unpack_vptq_2bit(index, codebook, vector_len=2)` 得到 D 域权重，再乘 `weight_scale.view(-1, 1)`。

#### 2.4.4 口径约束

| 约束 | 说明 |
| --- | --- |
| tile 口径由形状推断 | 加载侧 `resolve_vptq_spec` / `infer_vptq_tile` 从索引末四维 `[Tb, k16, 16, n_b]` 与码本 `[Tb, nt, K, V]` 推断：`tile_out = n_b * 2 * V`、`tile_in = (k16 * 16) // nt`、`K = codebook.shape[-2]`；默认 32×32 tile 时 `n_b=8`，`tile_out` 自适应降级到 16/8/4 时 `n_b` 相应为 4/2/1，同样可正确反解。也可显式传入 `tile_out` / `tile_in` / `codebook_size` 做一致性校验 |
| 码本 dtype | 规范交付为 `float8_e4m3fn` 视图或 `uint8` 位码；解码按字节位模式 `view(uint8)` 查 LUT，不做数值转换。其他 dtype 在解码入口报 `TypeError` |
| 兼容码本视图 | 码本也接受 `[Tb, nt, K*V]` 兼容视图（需显式 `vector_len`），但交付与落盘以 4D `[Tb, nt, K, V]` 为准 |
| `K <= 16` | 4bit 索引打包的硬约束；`VptqPackSpec` 在构造阶段即校验 `K <= 16`（非法值抛 `SchemaValidateError`），`pack_vptq_2bit` 也对超出 16 的 K 报错 |
| 形状不支持时编码前报错 | `in_features` 不能被 `tile_in` 或索引分块宽 16 整除、`out_features` 不能被 `tile_out` 候选整除、或降级后形状无法被协议表达时，`VptqQuantizer.quantize` 在编码前抛 `ValueError`（含模块名与实际 `[out, in]`），不再静默跳过 |
| 不落 `perm` | AscendV1 描述里没有 perm 字段，索引/码本按当前列序直接落盘，加载侧按恒等置换还原（量化侧默认 identity） |
| 不落激活 scheme | `W2A8` 标签对应的 A8 语义只有一种：MXFP8 per-block 动态量化（块宽 32、MX 共享指数），部署时现算，不需要校准、不进产物 |
| 不写 `group_size` | `on_w2a8_vptq` 不调用 `write_quantized_weight`，也不写 `weight_group_sizes` |

#### 2.4.5 示例

DeepSeek-V4-Flash-0731 专家 w1（`layers.0.ffn.experts.0.w1`）：`O=2048, I=4096, K=16, V=2`

| 键 | 形状 | dtype |
| --- | --- | --- |
| `layers.0.ffn.experts.0.w1.packed_indices` | `(64, 256, 16, 8)` | `uint8` |
| `layers.0.ffn.experts.0.w1.codebooks` | `(64, 128, 16, 2)` | `float8_e4m3fn` |
| `layers.0.ffn.experts.0.w1.out_dim_scale` | `(2048,)` | `uint64` |

对应：`64 = 2048/32`、`256 = 4096/16`、`128 = 4096/32`。

### 2.5 适用场景与限制

#### 2.5.1 适用场景

- **MoE 路由专家等权重访存主导的场景**：如 DeepSeek-V4 系列专家权重 W2A8，在 2bit级位宽下同时保持 8bit动态激活精度。
- **需要极低比特且可接受校准耗时**：已准备代表性校准数据、允许一定量化耗时，希望显著降低权重量化误差的场景。
- **支持 W2A8 加载路径的昇腾推理栈**：推理框架能按 AscendV1 的 `W2A8` 标签读取三件套并还原权重。

#### 2.5.2 使用限制

- **依赖校准数据**：VPTQ 不是免校准算法，需要用校准激活构造 Hessian；未被路由命中的专家按零 Hessian 处理（GPTQ 无补偿）。
- **激活口径固定**：W2A8 的激活语义固定为 MXFP8 per-block 动态量化（块宽 32、MX 共享指数），不提供配置入口。
- **权重布局硬约束**：落盘索引按 4bit 码字打包、每字节2个码字，要求 `codebook_size <= 16`；加载侧从索引/码本形状推断 tile（`tile_out = n_b×2V`、`tile_in = 输入维 // nt`），`tile_out` 自适应到 16/8/4 时同样可正确反解。
- **输入维对齐**：`in_features` 必须能被 `tile_in`（默认 32）整除且能被索引分块宽 16 整除，输出维必须能被 32/16/8/4 中至少一个整除，不满足则在编码前抛 `ValueError` 明确报错。
- **推理端适配**：推理框架需支持 `W2A8` 标签、三件套加载与码本重建，并校验 `out_dim_scale` 低 13 位清零。

---

## 3. 关联流程

- 《[VPTQ 参数配置流程指南](../../quantization_algorithm/vptq/usage_vptq.md)》：VPTQ 处理器的 YAML 配置、校准数据准备、W2A8 产物检查与推理端加载验证。
- 《[一键量化使用指南](../../../user_guide/usage_one_click_quantization.md)》：通过 YAML 配置选择 `vptq` 处理器并执行量化。
- 《[量化精度调优指南](../../../user_guide/process_quantization_precision_tuning.md)》：本模式导致的精度劣化可通过该流程逐层回退与调优。

---

## 4. 关联词条

- [量化模式](../README.md)：上位概念，本词条属于[线性层量化](README.md)类别，是该类别下的一种具体模式。
- [VPTQ 向量后训练量化算法](../../quantization_algorithm/vptq/term_vptq.md)：配套算法，本模式权重的码本求解与误差反馈实现。
- [W4A8 MX 动态量化](term_w4a8_mx_dynamic.md)：对比模式，权重 MXFP4、激活同为 MXFP8 per-block 动态。
- [W4A4 MX 动态量化](term_w4a4_mx_dynamic.md)：对比模式，激活亦降为 MXFP4。
- [W8A8 MX 动态量化](term_w8a8_mx_dynamic.md)：对比模式，权重保持 MXFP8。
- [W8A8 静态量化](term_w8a8_static.md)：对比模式，传统 INT8 静态方案。
- [FP8](../../dtype_ops/term_fp8.md)：配套术语，权重码本所用的 E4M3 数据格式。
- [MXFP8](../../dtype_ops/term_mxfp8.md)：配套术语，激活所用的块级共享指数格式。
- [AscendV1 量化格式](../../quantization_format/ascendv1/term_ascendv1.md)：配套格式，W2A8 三件套通过 AscendV1 落盘。

---

## 5. 参考文档

1. Liu Y, Wen J, Wang Y, et al. VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language Models. EMNLP 2024. <https://arxiv.org/abs/2409.17066>
2. 《[VPTQ 参数配置流程指南](../../quantization_algorithm/vptq/usage_vptq.md)》
3. 《[AscendV1 使用指南](../../quantization_format/ascendv1/ascendv1_usage.md)》
4. 《[量化模式](../README.md)》
