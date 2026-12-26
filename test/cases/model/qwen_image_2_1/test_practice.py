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

from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from msmodelslim.app.quant.llm_quant.dataset_loader_infra import (
    DatasetLoaderInfra as LLMDatasetLoaderInfra,
)
from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication
from msmodelslim.app.quant.vlm_quant.dataset_loader_infra import (
    DatasetLoaderInfra as VLMDatasetLoaderInfra,
)
from msmodelslim.core.const import QuantType
from msmodelslim.core.context.interface import IContextFactory
from msmodelslim.core.task.practice.factory import PracticeFactory
from msmodelslim.core.task.quant.interface import IQuantTaskFactory
from msmodelslim.infra.yaml_practice_manager import YamlPracticeManager
from msmodelslim.model import IModelFactory
from msmodelslim.utils.exception import UnsupportedError


@pytest.fixture(name="one_click_app")
def fixture_one_click_app():
    return OneClickQuantApplication(
        practice_manager=YamlPracticeManager(Path(__file__).resolve().parents[4] / "lab_practice"),
        model_factory=Mock(spec=IModelFactory),
        practice_factory=Mock(spec=PracticeFactory),
        quant_task_factory=Mock(spec=IQuantTaskFactory),
        dataset_loader=Mock(spec=LLMDatasetLoaderInfra),
        vlm_dataset_loader=Mock(spec=VLMDatasetLoaderInfra),
        context_factory=Mock(spec=IContextFactory),
    )


def test_w8a8f8_matches_both_experts_without_prompt(one_click_app, bundle_adapter):
    with patch("builtins.input", side_effect=AssertionError("Unexpected fallback")):
        practice = one_click_app.get_best_practice(bundle_adapter, quant_type=QuantType.W8A8F8)
    assert practice.metadata.config_id == "qwen_image_2_1_bundle_w8a8_mxfp8"
    assert practice.apiversion == "multimodal_sd_modelslim_v1"
    spec = practice.spec
    assert not spec.model_adapter
    assert not spec.multimodal_sd_config.dump_config.enable_dump
    assert spec.save[0].type == "ascendv1_saver"
    assert set(spec.per_expert) == {"dit", "text_encoder"}
    for name in spec.per_expert:
        assert spec.resolve_process_for_expert(name)[0].type == "linear_quant"


def test_omitting_quant_type_requires_confirmation(one_click_app, bundle_adapter):
    with (
        patch("builtins.input", return_value="n") as prompt,
        pytest.raises(UnsupportedError),
    ):
        one_click_app.get_best_practice(bundle_adapter)
    prompt.assert_called_once()
