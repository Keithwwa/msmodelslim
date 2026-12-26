<!-- generated-by: tools.config_docgen ; class: msmodelslim.core.quantization_algorithm.vptq.processor.VptqProcessorConfig -->
> **自动生成文档，请勿手工修改。**
>
> 本页由 `tools.config_docgen` 根据源码注解生成。
> 修改字段描述、类概述或校验逻辑后，请重新生成并提交生成稿。

# vptq 配置说明

## 1. 配置概述

VPTQ 处理器配置：只暴露模块选择（include / exclude）。

| 项目 | 内容 |
|------|------|
| 配置类 | `VptqProcessorConfig` |
| 源码 | [processor.py](../../../../../msmodelslim/core/quantization_algorithm/vptq/processor.py) |

## 2. 参数列表

<h3 id="2-1-vptq">2.1 VptqProcessorConfig</h3>

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `type` | `string` | 可选 | `vptq` | `vptq` | 处理器类型，固定为 `vptq`。 | 无 |
| `include` | `list[string]` | 可选 | `['*']` | — | 处理的层名模式（glob）。 | 无 |
| `exclude` | `list[string]` | 可选 | `['*mtp*']` | — | 排除的层名模式（glob）。默认排除 MTP draft 层。 | 无 |

**配置约束**

- 无。

## 3. 完整配置参考

```yaml
apiversion: modelslim_v1
spec:
  process:
  - type: vptq
    include:
    - '*'
    exclude:
    - '*mtp*'
```
