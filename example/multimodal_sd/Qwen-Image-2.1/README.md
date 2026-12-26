# Qwen-Image-2.1量化使用说明

[Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1)支持文生图和图生图。使用`--model_type Qwen-Image-2.1`时，工具依次量化DiT和文本编码器（Text Encoder），将两个组件的量化权重导出到同一个Hugging Face模型目录。VAE等其他组件保留原始权重。

## 使用前准备

1. 按照《[msModelSlim工具安装指南](../../../docs/zh/install_guide/install_guide.md)》安装工具。Qwen-Image-2.1使用[config.ini](../../../config/config.ini)中`qwen_image_2_1`的推荐版本，确保能从`diffusers`导入DiT模型类。

   ```bash
   python -m pip install "transformers==5.19.0" "diffusers==0.42.0"
   python -c "from diffusers import QwenImage21Transformer2DModel"
   ```

2. 参考[MindIE-SD推理说明](https://gitcode.com/Ascend/MindIE-SD/blob/dev/examples/qwen-image-2.1/infer.md)验证浮点模型。联合动态量化时请保留完整的原模型目录，包括推理所需的配置文件和未量化组件。
3. 在模型目录之外准备独立的空输出目录。联合动态量化会在输出目录中暂存权重、复制原模型并重建组件目录，请为中间文件和模型副本预留磁盘空间。**不要将输入和输出指向同一目录，也不要让它们相互包含。**

## 一键联合动态量化

`--model_path`必须指向同时包含`transformer/`和`text_encoder/`的模型根目录。请指定`--quant_type w8a8f8`匹配联合动态量化方案。省略该参数时，框架按`w8a8`查找，无法直接匹配此方案。

```bash
msmodelslim quant \
    --model_type Qwen-Image-2.1 \
    --model_path /path/to/Qwen-Image-2.1 \
    --save_path /path/to/quantized/Qwen-Image-2.1 \
    --quant_type w8a8f8 \
    --device npu --device_id 0
```

- 两个组件在同一张NPU上逐层量化。省略`--device_id`时使用0号卡，指定多张卡时使用第一张。
- SD公共流程可能提示`Device indices will be ignored`。Qwen-Image-2.1适配器会在加载权重前单独读取卡号。例如，指定`--device_id 4`时，可通过日志`Qwen-Image-2.1 bundle using npu:4 for both components.`确认选卡结果。
- 如需显式指定[联合动态量化配置](../../../lab_practice/qwen_image_2_1/qwen_image_2_1_bundle_w8a8_mxfp8.yaml)，请在仓库根目录执行上述命令，将`--quant_type w8a8f8`替换为`--config lab_practice/qwen_image_2_1/qwen_image_2_1_bundle_w8a8_mxfp8.yaml`。该参数与`--quant_type`互斥，详见[msmodelslim quant参数列表](../../../docs/zh/api_reference/cli/msmodelslim_quant.md#3-参数列表)。
- 旧配置中的`spec.model_adapter.bundle`开关已移除。迁移时请改用联合动态量化配置并传入完整模型根目录。

## 联合动态量化配置

[多模态生成量化协议](../../../docs/zh/api_reference/config/quant/multimodal_sd_modelslim_v1.md)通过`spec.per_expert`分别设置两个组件的处理器。两者均采用[linear_quant](../../../docs/zh/api_reference/config/processor/linear_quant.md)对权重和激活做分块对称MXFP8量化。

| 组件 | 权重目录 | 量化范围 |
| --- | --- | --- |
| `dit` | `transformer/` | Transformer块中注意力的Q、K、V和输出投影，以及图像MLP的投影层、门控层和输出层 |
| `text_encoder` | `text_encoder/` | 线性层，排除`model.visual.*`和`lm_head` |

- `spec.multimodal_sd_config.dump_config.enable_dump`设为`false`。两个组件均无需校准前向，SD流程仍会读取`spec.dataset`指向的[qwen_image_2_1数据集](../../../lab_calib/qwen_image_2_1/index.jsonl)。
- `spec.save`使用[ascendv1_saver](../../../docs/zh/api_reference/config/format/ascendv1_saver.md)保存两个组件的中间权重。

## 检查联合动态量化结果

文本编码器完成AscendV1保存后，工具将两个组件的量化权重映射回输出目录下的`transformer/`和`text_encoder/`。下面以DiT权重分为2个文件、文本编码器权重分为4个文件的模型为例，列出推理所需的主要目录和文件。

```text
Qwen-Image-2.1/
├── model_index.json
├── processor/
│   ├── added_tokens.json
│   ├── chat_template.jinja
│   ├── merges.txt
│   ├── preprocessor_config.json
│   ├── special_tokens_map.json
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   ├── video_preprocessor_config.json
│   └── vocab.json
├── scheduler/
│   └── scheduler_config.json
├── text_encoder/
│   ├── config.json
│   ├── generation_config.json
│   ├── model-00001-of-00004.safetensors
│   ├── model-00002-of-00004.safetensors
│   ├── model-00003-of-00004.safetensors
│   ├── model-00004-of-00004.safetensors
│   ├── model.safetensors.index.json
│   └── quant_model_description.json
├── transformer/
│   ├── config.json
│   ├── diffusion_pytorch_model-00001-of-00002.safetensors
│   ├── diffusion_pytorch_model-00002-of-00002.safetensors
│   ├── diffusion_pytorch_model.safetensors.index.json
│   └── quant_model_description.json
└── vae/
    ├── config.json
    └── diffusion_pytorch_model.safetensors
```

- 工具保留原模型的分片文件名，更新索引中的权重映射和总大小。如果原模型使用单文件权重，输出文件分别为`transformer/diffusion_pytorch_model.safetensors`和`text_encoder/model.safetensors`，无需分片索引。
- 工具按原模型的张量名称对齐量化权重及其缩放参数，用原始权重补齐未量化的张量。两个组件各有一份`quant_model_description.json`。
- `model_index.json`、`processor/`、`scheduler/`和`vae/`从原模型直接复制。其中`processor/`包含分词器和预处理配置，`scheduler/`包含调度器配置，VAE保留原始权重。
- 导出成功后会清理临时目录`dit/`和`.hf_mapped_staging/`。如果只看到中间产物，请检查两个组件是否都通过`ascendv1_saver`保存成功，并查看文本编码器保存阶段的日志。
