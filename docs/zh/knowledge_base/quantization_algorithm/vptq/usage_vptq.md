# VPTQ 参数配置流程指南

## 1. 适用范围

本指南面向需要使用 [VPTQ 向量后训练量化算法](./term_vptq.md) 的用户。VPTQ 作为 `vptq` 处理器，对线性层权重做 tile 共享码本的 2bit级向量量化，落盘为 AscendV1 的 `W2A8` 格式；激活侧固定为 MXFP8 per-block 动态量化，不需要校准激活尺度。

适用场景：

- 大语言模型单个或多个 Linear 层的极低比特权重压缩（如 MoE 路由专家的 `w1/w2/w3`）；
- 需要把权重压到 2bit级、同时保留 8bit动态激活精度的场景；
- 已准备校准数据、允许一定量化耗时，希望显著降低权重量化误差的场景。

VPTQ 可独立作为 `spec.process` 中的唯一处理器使用；多数生产配方会在它之前串联 [QuaRot](../quarot/term_quarot.md) 做正交旋转（可选，见步骤 3），也会在之后用 `linear_quant` 做敏感层回退（可选）。如果目标模型尚未完成适配，或权重矩阵形状不满足 tile 整除约束，请不要直接套用本流程；先参考《[大模型支持矩阵](../../model/README.md)》确认模型支持情况，快速了解 CLI 基础用法可参阅《[一键量化使用指南](../../../user_guide/usage_one_click_quantization.md)》。

## 2. 输入和交付件

| 类型 | 名称 | 来源或保存位置 | 格式或约束 | 验收方式 |
| --- | --- | --- | --- | --- |
| 输入 | 浮点模型权重目录 | 模型下载或本地路径 | HuggingFace 格式，含 `config.json` 及 `*.safetensors` 分片 | 可被目标 Transformers 版本正常加载 |
| 输入 | 模型适配器 | 仓库内置适配器或用户适配代码，通过 `--model_type` 调用 | 实现 `PipelineInterface`；仅在串联 `quarot` 时额外实现 `QuaRotInterface` | 能被调度器（Runner）与处理器（Processor）正常驱动 |
| 输入 | 校准数据集 | 工具内置 `lab_calib/` 或用户自定义路径 | JSONL 格式，每行含 `inputs_pretokenized` 或 `text` 字段的文本样本 | 可被适配器 `handle_dataset` 成功编码为前向张量 |
| 输入 | 量化配置文件 | 本地 YAML 文件 | 符合 `modelslim_v1` 协议规范，`spec.process` 含 `type: vptq` | 通过模式校验（Schema Validation） |
| 交付件 | 量化权重目录 | `--save_path` 指定路径 | 含 `quant_model_description.json` 及 `*.safetensors` 分片，W2A8 模块含 `packed_indices`、`codebooks`、`out_dim_scale` 三件套 | 导出完整且推理冒烟测试通过 |

## 3. 流程关系与前置条件

**上级流程**：模型量化交付流程。

**前置条件**：

- 已完成模型适配器开发，且适配器实现 `PipelineInterface`；若串联 QuaRot 还需实现 `QuaRotInterface`；
- 已准备代表性校准数据（推荐 50条以上、长度能覆盖真实输入形态）；
- 已确认目标部署链支持 `W2A8` 量化权重的加载。

**后续操作**：量化产物交由推理框架加载，按《[AscendV1 使用指南](../../quantization_format/ascendv1/ascendv1_usage.md)》确认部署路径。

## 4. 流程总览

VPTQ 的整体使用流程如下：

```mermaid
flowchart LR
    A[确认模型支持<br/>与适配接口] --> B[准备校准数据]
    B --> C[编写 vptq 量化配置]
    C --> D[执行量化]
    D --> E[检查导出产物]
    E --> F[推理端加载验证]
```

各阶段的关键细节如下：

- **确认模型支持与适配接口**：VPTQ 只依赖 `PipelineInterface` 的逐层驱动；是否串联 `quarot` 由配置决定，不串联时无需 `QuaRotInterface`。
- **准备校准数据**：VPTQ 需要校准激活构造 Hessian，不是免校准算法；校准数据应覆盖主要输入形态，MoE 模型尽量覆盖被路由的专家。
- **编写 vptq 量化配置**：`vptq` 只开放 `include` / `exclude` 选层；码本结构与求解超参固化在实现内部，YAML 中写其他字段会直接报错。按需可在 `vptq` 前后追加其他处理器（如 `quarot`、`linear_quant`）。
- **执行量化**：单卡与多卡共用同一份 YAML，多卡通过 `--device_id 0 1 2 3` 触发分布式逐层流水线。
- **检查导出产物**：`quant_model_description.json` 中目标模块应出现 `W2A8` 标签及三件套键；全局 `model_quant_type` 为 `W2A8`（混合精度下 W2A8 优先级最高）。
- **推理端加载验证**：推理框架需按 `W2A8` 语义加载码本三件套，激活侧按 MXFP8 per-block 动态量化计算。

## 5. 操作步骤

### 步骤 1：确认模型与接口适配

**目标**：确认目标模型的适配器满足 VPTQ 及可选前置旋转的接口要求。

**操作**：

1. 确认适配器实现 `PipelineInterface`（位于 `msmodelslim.core.runner.pipeline_interface`），能完成模型加载、逐层遍历与逐层前向。标准 HuggingFace Transformers 模型可组合继承 `TransformersModel`、`ModelInfoInterface` 与 `PipelineInterface`。
2. 仅当配置中在 `vptq` 前串联 `quarot` 时，适配器需实现 `QuaRotInterface`，提供 `get_ln_fuse_map`、`get_bake_names`、`get_rotate_map` 等旋转映射。仓库内置的 DeepSeek-V4 系列适配器已实现该接口。
3. 确认目标线性层的形状满足整除约束：`in_features` 能被 `tile_in=32` 整除且能被索引分块宽 16 整除，`out_features` 能被 32、16、8、4 中至少一个整除。不满足的 Linear 会在编码前抛 `ValueError` 明确报错（含模块名与实际 `[out, in]`），需从 `include` 中排除或加入 `exclude`。

**输出**：确认可用的模型适配器（通过 `--model_type` 调用）。

### 步骤 2：准备校准数据

**目标**：准备能代表真实输入分布的校准集，供 VPTQ 采集激活与构造 Hessian。

**操作**：

1. 校准集为 JSONL 文件，每行一条样本；文本字段使用 `inputs_pretokenized` 或 `text`（不同模型适配器支持的字段略有差异，可参考目标模型适配器的 `handle_dataset` 实现）。示例：

   ```json
   {"inputs_pretokenized": "Solve the following math problem..."}
   {"inputs_pretokenized": "Write a function that..."}
   ```

2. 可在 YAML 的 `spec.dataset` 中指定该 JSONL 的路径；若使用工具内置校准集，可直接填 `mix_calib.jsonl` 等内置名称。
3. 推荐样本量不少于 50条；MoE 模型的路由专家依赖校准语料命中，命中不到的专家会按零 Hessian 处理（GPTQ 无补偿，码本仍成立但精度口径弱于同层其他专家）。

**输出**：可被当前量化流程正常读取并编码为前向张量的校准集。

### 步骤 3：编写 VPTQ 量化 YAML 配置

**目标**：生成以 `vptq` 为核心的 `modelslim_v1` 配置；按需追加其他处理器。

**操作**：

#### 3.1 最小可用配置（只使用 vptq）

`vptq` 作为 `spec.process` 中唯一的处理器即可完成权重量化与 AscendV1 落盘：

```yaml
apiversion: modelslim_v1
spec:
  runner: auto                     # 单卡自动 layer_wise，多卡自动 dp_layer_wise
  process:
    - type: vptq                   # VPTQ 2bit 码本权重量化
      include:
        - "model.layers.*.mlp.experts.*"   # 只量化目标 Linear；不写默认 ["*"]
      exclude:
        - "*mtp*"                  # 默认排除 MTP draft 层，可按需追加回退名单
  dataset: mix_calib.jsonl         # 校准集路径或内置校准集名称
  save:
    - type: ascendv1_saver         # 昇腾推理标准落盘格式
      part_file_size: 4
```

只写 `- type: vptq` 也可运行（默认 `include: ["*"]`、`exclude: ["*mtp*"]`，即量化除 MTP 外的全部 Linear）；实际使用时建议用 `include` 明确圈定目标模块，避免把 shape 不匹配或精度敏感的层纳入。

**参数说明**：

| 配置项 | 含义 | 推荐配置 | 选择与调整建议 |
| --- | --- | --- | --- |
| `type` | 处理器标识，固定 `vptq`。 | 固定。 | 不建议调整。 |
| `include` | 要参与 VPTQ 的模块名模式列表（glob），默认 `["*"]`。支持 `{a,b,c}` brace 展开；也可只写层名前缀（如 `layers.0`），会自动匹配该层下所有 Linear。 | 明确写出目标模块（如 `model.layers.*.mlp.experts.*`）。 | 不要直接写 `*` 把 attention / shared_experts 也纳入，除非已确认它们的形状与精度目标都适合 2bit 码本。 |
| `exclude` | 要排除的模块名模式列表（glob），默认 `["*mtp*"]`。优先级高于 `include`。 | 保留 `*mtp*`，再按需要逐层写出敏感专家。 | 若后续用 `linear_quant` 承接排除的层，回退名单应与 `linear_quant` 的 `include` 保持一致，避免"既不 VPTQ 也不量化"或"二次量化"。 |

**固定不暴露的参数**（YAML 中填写会直接报 Schema 校验错误）：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `tile_out × tile_in` | `32 × 32` | 码本共享范围；形状不整除时自动降级 `tile_out` 到 16/8/4，`tile_in` 不降级 |
| `vector_len` ($V$) | `2` | 沿输出行的向量长度（行对），加载侧固定校验为 2 |
| `codebook_size` ($K$) | `16` | 每 tile 码字数，4bit 索引硬约束 `K <= 16` |
| `group` | `512` | 误差反馈块宽，须被 `tile_in` 整除，形状不整除时自动降级 |
| 求解轮数 / Lloyd 迭代 | `rounds=2` / `lloyd_iters=12` | 固化在实现内部默认参数 |

**输入与校验要点**：

- `include` / `exclude` 的每个 pattern 都是整串匹配（`fnmatch` 语义加 `{a,b,c}` 展开）；写 `layers.0.ffn.experts.0.w1` 只命中该 Linear，写 `layers.0.ffn.experts.*` 命中该层所有专家。
- 回退名单条目很多时（如数百个专家），按层拆成多条含 `{a,b,c}` 的模式，便于维护与排查。

#### 3.2 可选：在 vptq 前串联 QuaRot 旋转

多数生产配方会在 `vptq` 前加一个 `quarot` 做前置正交旋转（不改变流程主体，只影响 VPTQ 的输入分布）。如需启用，在 `process` 中把 `quarot` 放在 `vptq` 前面即可：

```yaml
spec:
  process:
    - type: quarot                 # 可选：前置正交旋转
      block_size: 32               # 旋转块大小，-1 表示整 hidden_dim 旋转
      export_extra_info: false     # 离线旋转矩阵已融合进权重，无需额外导出；部署链依赖旋转元信息时保持默认 true
    - type: vptq                   # 主体：VPTQ 2bit 码本权重量化
      include:
        - "model.layers.*.mlp.experts.*"
      exclude:
        - "*mtp*"
```

`quarot` 的参数与接口要求见《[QuaRot 旋转量化算法使用指南](../quarot/usage_quarot.md)》；启用后适配器需实现 `QuaRotInterface`。

#### 3.3 可选：敏感层回退与混合精度

精度不达标时，可把敏感模块从 `vptq` 的 `exclude` 中排除，再用 `linear_quant` 对这些层做回退（如 MXFP4 权重 + MXFP8 激活）；其余模块按需用 `linear_quant` 保持 MXFP8。示例：

```yaml
spec:
  process:
    - type: vptq
      include:
        - "model.layers.*.mlp.experts.*"
      exclude:
        - "*mtp*"
        - "model.layers.0.mlp.experts.{4,15,22}.w2"     # 回退的敏感专家
    - type: linear_quant           # 承接 vptq 排除的回退层
      qconfig:
        act:
          dtype: mxfp8
          scope: per_block
          symmetric: true
          method: minmax
          ext:
            axes: -1
        weight:
          dtype: mxfp4             # 回退层使用 MXFP4 权重
          scope: per_block
          symmetric: true
          method: minmax
      include:
        - "model.layers.0.mlp.experts.{4,15,22}.w2"
```

`linear_quant` 的字段说明见《[modelslim_v1 配置说明](../../../api_reference/config/quant/modelslim_v1.md)》。

**输出**：一份字段合法、以 `vptq` 为主体（可选 `quarot` 前置与 `linear_quant` 回退）的 YAML 文件。

### 步骤 4：执行量化

**目标**：运行量化命令并确认目标线性层被 VPTQ 正确处理。

**操作**：

单卡量化：

```bash
msmodelslim quant \
  --model_path <浮点模型目录> \
  --save_path <量化权重输出目录> \
  --model_type <模型适配器名称> \
  --config ./vptq_w2a8.yaml \
  --device npu \
  --device_id 0
```

多卡（EP）量化：

```bash
msmodelslim quant \
  --model_path <浮点模型目录> \
  --save_path <量化权重输出目录> \
  --model_type <模型适配器名称> \
  --config ./vptq_w2a8.yaml \
  --device npu \
  --device_id 0 1 2 3 \
  --trust_remote_code True
```

**执行前检查**：

- 多卡模式下各卡空闲且可用显存充足；模型加载阶段需要足够宿主内存；
- 若某 Linear 的输入维不能被 32 整除或输出维不能被 32/16/8/4 整除，该 Linear 会在编码前抛 `ValueError` 报错（含模块名与 `[out, in]`），请把它从 `include` 排除或加入 `exclude`；
- 单卡下同一份 YAML 与多卡产物应保持数值口径一致（shared 单元经全局 Hessian 汇总后编码）。

**输出**：`--save_path` 目录下的量化权重与描述文件。

**通过条件**：

- 日志无 `ERROR` / `Traceback`，量化流程输出 `SUCCESS`；
- 每层日志出现 `量化后本地 IR 覆盖 x/y`，覆盖数与 `include` 命中的 Linear 数一致；
- 多卡时各 rank 均正常结束，合并阶段输出 `Merge ranks completed successfully`。

**审计记录**：

- 实际使用的 YAML 路径与内容哈希、校准集路径、模型 revision；
- 量化日志（含 `采集到 N 个 Linear 单元`、`自适应配置` 提示与 `量化后本地 IR 覆盖` 统计）；
- 产物目录的 `quant_model_description.json` 与 `quant_model_weights*.safetensors` 校验和。

### 步骤 5：检查导出产物

**目标**：确认 W2A8 三件套完整落盘且与量化口径一致。

**操作**：检查 `quant_model_description.json` 中目标模块的条目，每个被 VPTQ 量化的 Linear 应出现 3个键，标签均为 `W2A8`：

| 键 | dtype | 形状 | 含义 |
| --- | --- | --- | --- |
| `{prefix}.packed_indices` | `uint8` | `[O//32, I//16, 16, 8]` | 4bit 码字索引，每字节 2个码字 |
| `{prefix}.codebooks` | `float8_e4m3fn` | `[O//32, I//32, K, V]` | tile 共享码本（E4M3 位码） |
| `{prefix}.out_dim_scale` | `uint64` | `[O]` | 行尺度（低 32 位存 FP32 位模式，低 13 位清零） |

可选偏置 `{prefix}.bias` 标为 `FLOAT`，保持原精度；无偏置的 Linear 不出现该键。全局 `model_quant_type` 为 `W2A8`（优先级最高）。完整落盘协议见《[W2A8 量化](../../quantization_schema/linear_layer_quantization/term_w2a8.md)》。

**输出**：确认完整的量化权重目录。

**通过条件**：

- 目标模块条目同时含 `packed_indices`、`codebooks`、`out_dim_scale` 三个 `W2A8` 键；
- 若配置了回退层，回退层条目应为 `linear_quant` 配置的对应标签（如 MXFP4 对应 `W4A8_MXFP`），未被 `vptq` 或 `linear_quant` 处理的层保持 `FLOAT`；
- `quant_model_weights.safetensors.index.json` 可索引到全部 safetensors 文件。

### 步骤 6：推理端加载验证

**目标**：确认推理框架能按 W2A8 语义加载并正确计算。

**操作**：

- 推理端需支持 AscendV1 的 `W2A8` 标签读取，并按《[W2A8 量化](../../quantization_schema/linear_layer_quantization/term_w2a8.md)》中的重建公式还原权重：
  `W[o, j] = out_dim_scale_fp32[o] * codebook[o//32, j//32, k(o,j), o % 2]`；
- 激活侧按 MXFP8 per-block 动态量化（块宽 32、MX 共享指数）计算，无需加载额外激活 scale；
- 推理服务启动后做冒烟请求，确认输出正常且精度符合预期。

**输出**：可正常加载并推理的 W2A8 量化权重。

**通过条件**：推理服务 `/health` 正常、冒烟请求返回有效生成结果；精度评测结果与基线在同一档位内。

## 6. 调参建议

- **先用 `include` / `exclude` 圈定范围**：VPTQ 的码本超参已固化，可调空间只有 `include` / `exclude`；精度不达标时优先把敏感层从 `include` 移出或加入 `exclude`，再用 `linear_quant` 等处理器回退，而不是试图改码本结构。
- **按需串联 QuaRot**：`quarot` 是可选的前置旋转；启用后保持 `vptq` 参数不变，只调旋转参数以定位收益。没有验证配方时可先不加 `quarot` 建立 VPTQ 基线。
- **保持单变量调整**：每轮只改回退名单或旋转参数中的一项，固定校准集与评测集。
- **多卡与单卡口径一致**：同一份 YAML 在单卡与多卡（`--device_id 0 1 2 3`）下使用相同口径，可先用单卡冒烟验证小规模层，再用多卡跑全量。

## 7. 常见问题

| 问题 | 检查方向 |
| --- | --- |
| YAML 配置校验失败 | 检查 `vptq` 下是否只保留了 `type` / `include` / `exclude`，多写字段会触发 `extra inputs are not permitted` |
| 目标层没有被 VPTQ 量化 | 核对实际模块名称是否被 `include` 命中、是否被 `exclude` 排除；pattern 是整串匹配，写层名会自动匹配其下 Linear |
| 日志提示 `自适应配置` | 该 Linear 的 `tile_out` 或 `group` 发生了自动降级，确认矩阵形状是否合法 |
| 某专家精度异常 | 检查该专家是否出现在 `exclude` 回退名单中；校准集中是否覆盖到该专家的路由输入 |
| 串联 `quarot` 报适配错误 | 适配器未实现 `QuaRotInterface`；去掉 `quarot` 或补齐适配接口后重试 |
| 多卡耗时或卡死 | 检查各 rank 日志与 HCCL 环境变量；`shared` 单元编码涉及集合通信与分布式任务调度 |
| 导出后不能加载 | 核对推理端是否支持 `W2A8` 标签及三件套形状，确认 `out_dim_scale` 低 13 位校验通过 |

## 8. 术语

| 术语 | 简述 | 链接 |
| --- | --- | --- |
| VPTQ 向量后训练量化算法 | 说明 VPTQ 的定义、码本原理、适用场景与限制。 | 《[VPTQ 向量后训练量化算法 量化术语百科词条](./term_vptq.md)》 |
| W2A8 落盘格式 | VPTQ 对应的 AscendV1 落盘协议。 | 《[W2A8 量化](../../quantization_schema/linear_layer_quantization/term_w2a8.md)》 |

## 9. 相关文档

| 接口或文档 | 简述 | 链接 |
| --- | --- | --- |
| vptq 配置说明 | 字段类型、默认值、合法取值与完整配置约束。 | 《[vptq 配置说明](../../../api_reference/config/processor/vptq.md)》 |
| modelslim_v1 配置说明 | 需要继续探索 runner、prior、save、dataset 等任务级高级配置时查阅。 | 《[modelslim_v1 配置说明](../../../api_reference/config/quant/modelslim_v1.md)》 |
| QuaRot 使用指南 | 可选的前置正交旋转步骤，常与 VPTQ 串联。 | 《[QuaRot 旋转量化算法使用指南](../quarot/usage_quarot.md)》 |
| AscendV1 使用指南 | 确认 AscendV1 量化格式的配置与执行。 | 《[AscendV1 使用指南](../../quantization_format/ascendv1/ascendv1_usage.md)》 |
| 一键量化使用指南 | 量化命令参数与完整使用说明。 | 《[一键量化使用指南](../../../user_guide/usage_one_click_quantization.md)》 |
