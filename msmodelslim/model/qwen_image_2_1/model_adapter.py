#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
Copyright (c) 2026 Huawei Technologies Co., Ltd.
msmodelslim is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:
         http://license.coscl.org.cn/MulanPSL2
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

# pylint: disable=too-many-ancestors,attribute-defined-outside-init

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Generator, List, Tuple

import torch
from diffusers import QwenImage21Transformer2DModel
from pydantic import BaseModel, ConfigDict
from torch import nn, distributed as dist

try:  # pydantic v2 运行期 Literal 使用 typing_extensions
    from typing_extensions import Literal
except ImportError:  # pragma: no cover
    from typing import Literal  # type: ignore

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.model.base import BaseModelAdapter
from msmodelslim.model.common.layer_wise_forward import (
    TransformersForwardBreak,
    generated_decoder_layer_visit_func_with_keyword,
)
from msmodelslim.utils.cache import to_device
from msmodelslim.utils.exception import InvalidModelError, SchemaValidateError
from msmodelslim.utils.logging import get_logger, logger_setter

from .constants import (
    DEFAULT_HEIGHT,
    DEFAULT_NUM_IMAGES_PER_PROMPT,
    DEFAULT_NUM_INFERENCE_STEPS,
    DEFAULT_OUTPUT_RESOLUTION,
    DEFAULT_SEED,
    DEFAULT_TORCH_DTYPE,
    DEFAULT_TRUE_CFG_SCALE,
    DEFAULT_USE_KV_CACHE,
    DEFAULT_WIDTH,
    TASK_TYPE,
    TRANSFORMER_BLOCK_KEYWORD,
    TRANSFORMER_BLOCKS_ATTR,
    TRANSFORMER_CLASS_NAME,
    TRANSFORMER_CONFIG_FILE,
    TRANSFORMER_DIR,
)

_DTYPE_MAP = {"bfloat16": torch.bfloat16, "float32": torch.float32}


class QwenImage21InferenceConfig(BaseModel):
    """inference_config 白名单（extra=forbid，避免 YAML 拼写错误被静默忽略）。"""

    model_config = ConfigDict(extra="forbid")

    height: int | None = DEFAULT_HEIGHT
    width: int | None = DEFAULT_WIDTH
    num_inference_steps: int | None = DEFAULT_NUM_INFERENCE_STEPS
    true_cfg_scale: float | None = DEFAULT_TRUE_CFG_SCALE
    neg_prompt: str | None = None
    seed: int | None = DEFAULT_SEED
    num_images_per_prompt: int | None = DEFAULT_NUM_IMAGES_PER_PROMPT
    output_resolution: int | None = DEFAULT_OUTPUT_RESOLUTION
    use_kv_cache: bool | None = DEFAULT_USE_KV_CACHE
    torch_dtype: Literal["bfloat16", "float32"] | None = DEFAULT_TORCH_DTYPE


# Qwen-Image-2.1 DiT 适配器。
# 主干为 diffusers 的 QwenImage21Transformer2DModel。block 以关键字调用，
# 返回单个 hidden_states，逐层前向时只改写 kwargs["hidden_states"]。
@logger_setter()
class QwenImage21DiTAdapter(BaseModelAdapter):
    """DiT component of the Qwen-Image-2.1 bundle."""

    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        super().__init__(model_type, model_path, trust_remote_code)
        self.transformer = None
        self.model_args = SimpleNamespace(**QwenImage21InferenceConfig().model_dump())

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        return self._load_transformer()

    def generate_model_forward(
        self,
        model: torch.nn.Module,
        inputs: Any,
    ) -> Generator[ProcessRequest, Any, None]:
        """逐 block 前向。hidden_states 只放在 kwargs 里传递。"""
        transformer_blocks = self._get_transformer_blocks(model)
        first_block_input = None

        def break_hook(module: nn.Module, hook_args: Tuple[Any, ...], hook_kwargs: Dict[str, Any]):
            nonlocal first_block_input
            first_block_input = (hook_args, dict(hook_kwargs))
            raise TransformersForwardBreak()

        hooks = [transformer_blocks[0][1].register_forward_pre_hook(break_hook, with_kwargs=True)]

        try:
            if isinstance(inputs, (list, tuple)):
                model(*inputs)
            elif isinstance(inputs, dict):
                model(**inputs)
            else:
                model(inputs)
        except TransformersForwardBreak:
            pass
        finally:
            for hook in hooks:
                hook.remove()

        if first_block_input is None:
            raise InvalidModelError(
                "Can't get first block input.",
                action="Please check that the model is QwenImage21Transformer2DModel and the input is valid.",
            )

        args, kwargs = to_device(first_block_input, "cpu")
        kwargs = self._normalize_block_kwargs(tuple(args), kwargs)

        if dist.is_initialized():
            dist.barrier()

        for name, block in transformer_blocks:
            outputs = yield ProcessRequest(name, block, (), dict(kwargs))
            kwargs["hidden_states"] = self._extract_hidden_states(outputs)

    def generate_model_visit(self, model: torch.nn.Module) -> Generator[ProcessRequest, Any, None]:
        return generated_decoder_layer_visit_func_with_keyword(model, keyword=TRANSFORMER_BLOCK_KEYWORD)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        _ = (model, need_kv_cache)

    def configure_runtime(self, inference_config: QwenImage21InferenceConfig) -> None:
        values = inference_config.model_dump(exclude_none=True)
        merged = QwenImage21InferenceConfig().model_dump()
        merged.update(values)

        if merged["num_inference_steps"] is not None and merged["num_inference_steps"] <= 0:
            raise SchemaValidateError("num_inference_steps must be > 0")
        if merged["height"] is not None and merged["height"] <= 0:
            raise SchemaValidateError("height must be > 0")
        if merged["width"] is not None and merged["width"] <= 0:
            raise SchemaValidateError("width must be > 0")

        self.model_args = SimpleNamespace(**merged)
        self.model_args.task_config = TASK_TYPE

    def quantization_context(self):
        @contextmanager
        def _ctx():
            device = self._compute_device()
            self._place_modules_for_layer_wise(device)
            from torch.cuda.amp import autocast

            @contextmanager
            def noop_no_sync():
                yield

            no_sync = (
                getattr(self.transformer, "no_sync", noop_no_sync) if self.transformer is not None else (noop_no_sync)
            )
            with autocast(dtype=self._torch_dtype()), torch.no_grad(), no_sync():
                yield

        return _ctx()

    def _torch_dtype(self) -> torch.dtype:
        dtype_name = getattr(self.model_args, "torch_dtype", DEFAULT_TORCH_DTYPE) or DEFAULT_TORCH_DTYPE
        if dtype_name not in _DTYPE_MAP:
            raise SchemaValidateError(f"unsupported torch_dtype: {dtype_name!r}, expected 'bfloat16' or 'float32'")
        return _DTYPE_MAP[dtype_name]

    @staticmethod
    def _compute_device() -> str:
        return "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cpu"

    def _place_modules_for_layer_wise(self, device: str) -> None:
        """非 block 子模块放到推理设备，transformer_blocks 留在 CPU。只搬一层，避免父子模块来回搬。"""
        model = self.transformer
        if model is None:
            return
        for name, module in model.named_children():
            is_block_container = (
                name == TRANSFORMER_BLOCKS_ATTR or TRANSFORMER_BLOCK_KEYWORD in module.__class__.__name__.lower()
            )
            target = "cpu" if is_block_container else device
            try:
                if self._is_meta_module(module):
                    continue
                module.to(target)
            except (RuntimeError, NotImplementedError) as exc:  # pragma: no cover - 设备不可用时的兜底
                get_logger().debug("skip moving module %s to %s: %s", name, target, exc)

    @staticmethod
    def _is_meta_module(module: nn.Module) -> bool:
        for param in module.parameters(recurse=False):
            if param.is_meta:
                return True
        for buffer in module.buffers(recurse=False):
            if buffer.is_meta:
                return True
        return False

    @staticmethod
    def _normalize_block_kwargs(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """hidden_states 统一放进 kwargs。"""
        normalized = dict(kwargs)
        if "hidden_states" not in normalized:
            if not args:
                raise InvalidModelError(
                    "First QwenImage21TransformerBlock received neither kwargs['hidden_states'] nor positional args.",
                    action="Check transformer_qwenimage21.py block invocation convention.",
                )
            normalized["hidden_states"] = args[0]
        return normalized

    @staticmethod
    def _extract_hidden_states(outputs: Any) -> torch.Tensor:
        """取出 block 输出里的 hidden_states。"""
        if isinstance(outputs, torch.Tensor):
            return outputs
        if isinstance(outputs, (list, tuple)):
            for item in outputs:
                if isinstance(item, torch.Tensor):
                    return item
        raise InvalidModelError(
            f"Unexpected block output type: {type(outputs).__name__}",
            action="QwenImage21TransformerBlock must return a single hidden_states tensor.",
        )

    def _get_transformer_blocks(self, model: nn.Module) -> List[Tuple[str, nn.Module]]:
        transformer_blocks = [
            (name, module)
            for name, module in model.named_modules()
            if TRANSFORMER_BLOCK_KEYWORD in module.__class__.__name__.lower()
        ]
        if not transformer_blocks:
            raise InvalidModelError(
                f"No module with '{TRANSFORMER_BLOCK_KEYWORD}' in class name found in transformer.",
                action="Check that the model is QwenImage21Transformer2DModel.",
            )
        return transformer_blocks

    def _load_transformer(self) -> nn.Module:
        if self.transformer is not None:
            return self.transformer

        transformer_dir = Path(self.model_path) / TRANSFORMER_DIR
        if not (transformer_dir / TRANSFORMER_CONFIG_FILE).is_file():
            raise InvalidModelError(
                f"{transformer_dir} does not contain {TRANSFORMER_CONFIG_FILE}",
                action="Pass the original Qwen-Image-2.1 model root.",
            )

        get_logger().info("Loading %s from %s", TRANSFORMER_CLASS_NAME, transformer_dir)
        transformer = QwenImage21Transformer2DModel.from_pretrained(
            str(transformer_dir),
            torch_dtype=self._torch_dtype(),
            device_map=None,
            low_cpu_mem_usage=True,
        )
        transformer.eval()
        transformer.requires_grad_(False)
        self.transformer = transformer
        return transformer
