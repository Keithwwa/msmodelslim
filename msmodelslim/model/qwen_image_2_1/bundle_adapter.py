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

# Qwen-Image-2.1 bundle：一次命令分别量化 DiT 与 Text Encoder，并回写 HuggingFace 目录。

from __future__ import annotations

import sys
from collections.abc import Callable, Generator
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch import nn

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.quantization_format.ascendV1_format.save.interface import (
    AscendV1GlobalModelDtypeInterface,
)
from msmodelslim.model.base import BaseModelAdapter
from msmodelslim.model.interface_hub import (
    AscendV1SaveInterface,
    ModelInfoInterface,
    MultimodalPipelineInterface,
)
from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.logging import get_logger

from .constants import (
    EXPERT_DIT,
    EXPERT_TEXT_ENCODER,
    MODEL_PEDIGREE,
    TEXT_ENCODER_DIR,
    TRANSFORMER_DIR,
)
from .hf_mapper import build_hf_replacement_tree, validate_output_path
from .model_adapter import QwenImage21DiTAdapter, QwenImage21InferenceConfig


def _device_id_from_cli() -> int:
    """The SD application passes only the device type. Use the first requested NPU."""
    device_id = 0
    for index, arg in enumerate(sys.argv):
        option, sep, value = arg.partition("=")
        if option not in ("--device_id", "--device"):
            continue
        if not sep:
            if index + 1 >= len(sys.argv):
                continue
            value = sys.argv[index + 1]
        if option == "--device_id":
            return int(value.split(",", 1)[0])
        # Legacy --device npu:4,5 is normalized by the CLI without changing sys.argv.
        if value.startswith("npu:"):
            device_id = int(value[4:].split(",", 1)[0])
    return device_id


def _text_encoder_adapter_class():
    from msmodelslim.model.qwen3_vl.model_adapter import Qwen3VLModelAdapter

    class QwenImage21TextEncoderAdapter(Qwen3VLModelAdapter):  # pylint: disable=too-many-ancestors
        """Qwen3-VL text encoder adapter used by the Qwen-Image-2.1 bundle."""

        def get_model_pedigree(self) -> str:
            return MODEL_PEDIGREE

        def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> list[Any]:
            if dataset is None:
                return []
            return super().handle_dataset(dataset, device)

    return QwenImage21TextEncoderAdapter


class QwenImage21ExpertAdapter(
    BaseModelAdapter,
    AscendV1SaveInterface,
    AscendV1GlobalModelDtypeInterface,
):
    """Delegate one Qwen-Image-2.1 expert to its component adapter."""

    def __init__(self, component_adapter: Any, finalizer: Callable[[], None] | None = None):
        super().__init__(
            component_adapter.model_type,
            component_adapter.model_path,
            getattr(component_adapter, "trust_remote_code", False),
        )
        self.component_adapter = component_adapter
        self.finalizer = finalizer
        self.finalizer_called = False

    def __getattr__(self, name: str) -> Any:
        component = self.__dict__.get("component_adapter")
        if component is None:
            raise AttributeError(name)
        return getattr(component, name)

    def quantization_context(self):
        from msmodelslim.utils.cache.memory import clear_cache

        clear_cache("data_loader")
        component_context = getattr(self.component_adapter, "quantization_context", None)
        if callable(component_context):
            return component_context()
        return nullcontext()

    def ascendv1_save_postprocess(self, model: nn.Module, save_directory: str) -> None:
        component_postprocess = getattr(self.component_adapter, "ascendv1_save_postprocess", None)
        if callable(component_postprocess):
            component_postprocess(model, save_directory)
        if self.finalizer is not None and not self.finalizer_called:
            self.finalizer_called = True
            self.finalizer()

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> Any:
        if dataset is None:
            return []
        return self.component_adapter.handle_dataset(dataset, device)

    def get_global_model_torch_dtype(self):
        getter = getattr(self.component_adapter, "get_global_model_torch_dtype", None)
        if callable(getter):
            return getter()
        torch_dtype = getattr(self.component_adapter, "_torch_dtype", None)
        if callable(torch_dtype):
            return torch_dtype()
        return torch.bfloat16

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        return self.component_adapter.generate_model_visit(model)

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        return self.component_adapter.generate_model_forward(model, inputs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        self.component_adapter.enable_kv_cache(model, need_kv_cache)


class QwenImage21BundleModelAdapter(  # pylint: disable=too-many-ancestors
    BaseModelAdapter,
    ModelInfoInterface,
    MultimodalPipelineInterface,
):
    """Quantize DiT and Text Encoder through the SD multi-expert pipeline."""

    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        super().__init__(model_type, model_path, trust_remote_code)
        self._expert_adapters: dict[str, QwenImage21ExpertAdapter] = {}
        self._save_path: Path | None = None
        self._dit_adapter = QwenImage21DiTAdapter(model_type, Path(model_path), trust_remote_code)

    def get_model_pedigree(self) -> str:
        return MODEL_PEDIGREE

    def get_model_type(self) -> str:
        return self.model_type

    def get_inference_config_class(self) -> type:
        return QwenImage21InferenceConfig

    def configure_runtime(self, inference_config: Any) -> None:
        self._dit_adapter.configure_runtime(inference_config)

    def init_model(self, device: DeviceType = DeviceType.NPU) -> dict[str, nn.Module]:
        self._validate_bundle_layout()
        if device == DeviceType.NPU and hasattr(torch, "npu") and torch.npu.is_available():
            device_id = _device_id_from_cli()
            torch.npu.set_device(device_id)
            get_logger().info("Qwen-Image-2.1 bundle using npu:%d for both components.", device_id)
        text_encoder_adapter = self._create_text_encoder_adapter()
        dit_model = self._dit_adapter.init_model(device)
        text_encoder_model = text_encoder_adapter.init_model(device)
        self._expert_adapters = {
            EXPERT_DIT: QwenImage21ExpertAdapter(self._dit_adapter),
            EXPERT_TEXT_ENCODER: QwenImage21ExpertAdapter(
                text_encoder_adapter,
                finalizer=self._finalize_hf_replacement,
            ),
        }
        get_logger().info("Loaded Qwen-Image-2.1 bundle experts: %s", sorted(self._expert_adapters))
        return {
            EXPERT_DIT: dit_model,
            EXPERT_TEXT_ENCODER: text_encoder_model,
        }

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> list[Any]:
        _ = device
        if dataset is None:
            return []
        return dataset if isinstance(dataset, list) else [dataset]

    def inference_dump_calib_data(self, dataset: Any = None, inference_config: Any = None) -> None:
        _ = (dataset, inference_config)
        raise InvalidModelError(
            "Qwen-Image-2.1 bundle quantization is data-free.",
            action="Set multimodal_sd_config.dump_config.enable_dump=False.",
        )

    def prepare_calib_data(
        self,
        models: dict[str, Any],
        dump_config: Any,
        save_path: Path,
        dataset: Any,
        inference_config: Any,
    ) -> dict[str, Any]:
        validate_output_path(Path(self.model_path), Path(save_path))
        self._save_path = Path(save_path)
        return {expert_name: None for expert_name in models}

    def quantization_context(self):
        return nullcontext()

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        return self.get_expert_adapter(EXPERT_DIT).generate_model_visit(model)

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        return self.get_expert_adapter(EXPERT_DIT).generate_model_forward(model, inputs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        self.get_expert_adapter(EXPERT_DIT).enable_kv_cache(model, need_kv_cache)

    def get_expert_adapter(self, expert_name: str):
        adapter = self._expert_adapters.get(expert_name)
        if adapter is not None:
            return adapter
        raise InvalidModelError(
            f"Qwen-Image-2.1 expert {expert_name!r} is not bound.",
            action=f"Use one of {sorted(self._expert_adapters)}.",
        )

    def _validate_bundle_layout(self) -> None:
        root = Path(self.model_path)
        missing = [name for name in (TRANSFORMER_DIR, TEXT_ENCODER_DIR) if not (root / name).is_dir()]
        if missing:
            raise InvalidModelError(
                f"Qwen-Image-2.1 bundle model_path {root} is missing {missing}.",
                action="Pass the weight root that contains transformer/ and text_encoder/.",
            )

    def _create_text_encoder_adapter(self):
        adapter_cls = _text_encoder_adapter_class()
        return adapter_cls(
            model_type="Qwen3-VL-8B-Instruct",
            model_path=Path(self.model_path) / TEXT_ENCODER_DIR,
            trust_remote_code=self.trust_remote_code,
        )

    def _finalize_hf_replacement(self) -> None:
        if self._save_path is None:
            raise InvalidModelError(
                "Qwen-Image-2.1 bundle save path was not initialized.",
                action="Run quantization through the multi-expert quant service.",
            )
        build_hf_replacement_tree(Path(self.model_path), self._save_path)
