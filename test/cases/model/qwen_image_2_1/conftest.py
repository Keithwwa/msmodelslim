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

import sys
from importlib.machinery import ModuleSpec
from types import ModuleType

import pytest

from msmodelslim.model import qwen_image_2_1
from msmodelslim.model.qwen_image_2_1.loader import QwenImage21AdapterLoader


@pytest.fixture(name="adapter_dependencies")
def fixture_adapter_dependencies(monkeypatch):
    """Isolate the optional training and diffusion dependencies used during import."""
    for package, names in (
        ("transformers", ("PreTrainedTokenizerBase", "Trainer", "TrainingArguments", "TrainerCallback")),
        ("diffusers", ("QwenImage21Transformer2DModel",)),
    ):
        module = ModuleType(package)
        module.__spec__ = ModuleSpec(package, loader=None)
        for name in names:
            setattr(module, name, type(name, (), {}))
        monkeypatch.setitem(sys.modules, package, module)

    # Force fresh imports and avoid caching adapters bound to test doubles.
    modules = ("bundle_adapter", "model_adapter")
    for name in modules:
        monkeypatch.delitem(sys.modules, f"{qwen_image_2_1.__name__}.{name}", raising=False)
        monkeypatch.delattr(qwen_image_2_1, name, raising=False)
    yield
    for name in modules:
        sys.modules.pop(f"{qwen_image_2_1.__name__}.{name}", None)
        vars(qwen_image_2_1).pop(name, None)


@pytest.fixture
def bundle_adapter(tmp_path, adapter_dependencies):
    """Load the real adapter without model weights."""
    root = tmp_path / "model"
    root.mkdir()
    return QwenImage21AdapterLoader().load("Qwen-Image-2.1", root)
