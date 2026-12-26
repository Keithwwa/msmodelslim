#!/usr/bin/env python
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
"""

from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from msmodelslim.app.quant.common import apply_model_adapter_spec
from msmodelslim.core.const import DeviceType
from msmodelslim.model.qwen_image_2_1.constants import EXPERT_DIT, EXPERT_TEXT_ENCODER
from msmodelslim.model.qwen_image_2_1.loader import QwenImage21AdapterLoader
from msmodelslim.utils.exception import InvalidModelError, SchemaValidateError


@pytest.fixture(name="loaded_bundle")
def fixture_loaded_bundle(bundle_adapter, monkeypatch):
    from msmodelslim.model.qwen_image_2_1 import bundle_adapter as bundle

    root = bundle_adapter.model_path
    (root / "transformer").mkdir()
    (root / "text_encoder").mkdir()
    dit = nn.Linear(2, 2)
    encoder = nn.Linear(2, 2)
    encoder_cls = Mock()
    encoder_cls.return_value.init_model.return_value = encoder
    monkeypatch.setattr(bundle, "_text_encoder_adapter_class", lambda: encoder_cls)
    monkeypatch.setattr(bundle_adapter._dit_adapter, "init_model", Mock(return_value=dit))
    models = bundle_adapter.init_model(DeviceType.CPU)
    encoder_cls.assert_called_once_with(
        model_type="Qwen3-VL-8B-Instruct",
        model_path=root / "text_encoder",
        trust_remote_code=False,
    )
    assert list(models) == [EXPERT_DIT, EXPERT_TEXT_ENCODER]
    assert models[EXPERT_DIT] is dit
    assert models[EXPERT_TEXT_ENCODER] is encoder
    return bundle_adapter, models


def test_loader_uses_bundle_without_mode_switch(bundle_adapter):
    from msmodelslim.model.qwen_image_2_1.bundle_adapter import (
        QwenImage21BundleModelAdapter,
    )

    assert isinstance(bundle_adapter, QwenImage21BundleModelAdapter)
    assert QwenImage21AdapterLoader().get_adapter_config_class() is None
    with pytest.raises(SchemaValidateError, match="model_adapter"):
        spec = Mock(model_adapter={"bundle": False})
        apply_model_adapter_spec(Mock(), bundle_adapter, bundle_adapter.model_type, spec)


@pytest.mark.parametrize(
    "present,missing",
    [("transformer", "text_encoder"), ("text_encoder", "transformer")],
)
def test_missing_component_rejected_before_loading(bundle_adapter, present, missing):
    (bundle_adapter.model_path / present).mkdir()
    with pytest.raises(InvalidModelError, match=missing):
        bundle_adapter.init_model(DeviceType.CPU)


def test_data_free_experts_and_dit_dtype(loaded_bundle, tmp_path):
    adapter, models = loaded_bundle
    data = adapter.prepare_calib_data(models, None, tmp_path / "save", [], None)
    assert data == {EXPERT_DIT: None, EXPERT_TEXT_ENCODER: None}
    for name in models:
        assert adapter.get_expert_adapter(name).handle_dataset(data[name]) == []
    dit = adapter.get_expert_adapter(EXPERT_DIT)
    assert dit.get_global_model_torch_dtype() is torch.bfloat16
    adapter.configure_runtime(adapter.get_inference_config_class()(torch_dtype="float32"))
    assert dit.get_global_model_torch_dtype() is torch.float32
    with pytest.raises(InvalidModelError, match="data-free"):
        adapter.inference_dump_calib_data()
    with pytest.raises(InvalidModelError, match="not bound"):
        adapter.get_expert_adapter("vae")


def test_only_last_expert_finalizes_export_once(loaded_bundle, tmp_path):
    adapter, models = loaded_bundle
    output = tmp_path / "save"
    adapter.prepare_calib_data(models, None, output, [], None)
    with patch("msmodelslim.model.qwen_image_2_1.bundle_adapter.build_hf_replacement_tree") as finalize:
        dit = adapter.get_expert_adapter(EXPERT_DIT)
        dit.ascendv1_save_postprocess(models[EXPERT_DIT], str(output / EXPERT_DIT))
        finalize.assert_not_called()
        encoder = adapter.get_expert_adapter(EXPERT_TEXT_ENCODER)
        for _ in range(2):
            encoder.ascendv1_save_postprocess(models[EXPERT_TEXT_ENCODER], str(output / EXPERT_TEXT_ENCODER))
        finalize.assert_called_once_with(adapter.model_path, output)
