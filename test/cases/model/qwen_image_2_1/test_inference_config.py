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

from unittest.mock import patch

import pytest

from msmodelslim.core.task.quant.sd.config import (
    DumpConfig,
    MultimodalSDConfig,
    validate_inference_config,
)
from msmodelslim.model.qwen_image_2_1.loader import QwenImage21AdapterLoader
from msmodelslim.utils.exception import SchemaValidateError, UnexpectedError


def test_inference_config_survives_loader_dependency_wrapping(bundle_adapter):
    from msmodelslim.model.qwen_image_2_1.model_adapter import (
        QwenImage21InferenceConfig,
    )

    # Exercise the actual loader's mismatch wrapper, without modifying the installed packages.
    loader = QwenImage21AdapterLoader()
    loader._is_match = False
    loader._failed_requirements = {"transformers": "==5.19.0"}
    with patch.object(UnexpectedError, "tips", []):
        adapter = loader.load(bundle_adapter.model_type, bundle_adapter.model_path)
    assert adapter.get_inference_config_class() is QwenImage21InferenceConfig
    config = MultimodalSDConfig(
        dump_config=DumpConfig(enable_dump=False),
        inference_config={"height": 512, "width": 768},
    )
    adapter.configure_runtime(validate_inference_config(adapter, config))
    assert adapter._dit_adapter.model_args.height == 512
    assert adapter._dit_adapter.model_args.width == 768


@pytest.mark.parametrize("field", ["height", "width", "num_inference_steps"])
def test_non_positive_inference_values_rejected(bundle_adapter, field):
    config = bundle_adapter.get_inference_config_class()(**{field: 0})
    with pytest.raises(SchemaValidateError, match=field):
        bundle_adapter.configure_runtime(config)


@pytest.mark.parametrize("field, value", [("heigth", 512), ("torch_dtype", "float16")])
def test_invalid_inference_config_rejected(bundle_adapter, field, value):
    config = MultimodalSDConfig(dump_config=DumpConfig(enable_dump=False), inference_config={field: value})
    with pytest.raises(SchemaValidateError, match=field):
        validate_inference_config(bundle_adapter, config)
