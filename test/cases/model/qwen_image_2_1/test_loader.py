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

import importlib
import sys
from importlib.metadata import PackageNotFoundError
from unittest.mock import Mock

import pytest

from msmodelslim.model import qwen_image_2_1
from msmodelslim.model.plugin_factory import base_loader
from msmodelslim.model.qwen_image_2_1.loader import QwenImage21AdapterLoader
from msmodelslim.utils import dependency_check
from msmodelslim.utils.exception import VersionError


def test_plugin_discovery_does_not_import_bundle(monkeypatch):
    # Block the heavy imports even if another test has already cached the adapter.
    for module in ("bundle_adapter", "model_adapter"):
        monkeypatch.setitem(sys.modules, f"{qwen_image_2_1.__name__}.{module}", None)
    importlib.reload(qwen_image_2_1)
    assert QwenImage21AdapterLoader.ADAPTER_CLASS_PATH.endswith("bundle_adapter:QwenImage21BundleModelAdapter")


def test_missing_transformers_reports_version_error(tmp_path, monkeypatch):
    loader = QwenImage21AdapterLoader()
    monkeypatch.setattr(loader, "get_loader_requirements", lambda: {"transformers": "==5.19.0"})
    monkeypatch.setattr(loader, "_logged_plugins", set())
    checker = Mock()
    checker._check_single.side_effect = VersionError("Missing transformers")
    monkeypatch.setattr(base_loader, "DependencyChecker", checker)
    loader.precheck("Qwen-Image-2.1", tmp_path)
    missing = ModuleNotFoundError("No module named 'transformers'")
    monkeypatch.setattr(base_loader, "import_module", Mock(side_effect=missing))
    with pytest.raises(VersionError, match="transformers==5.19.0") as error:
        loader.load("Qwen-Image-2.1", tmp_path)
    assert error.value.code == 101
    assert error.value.__cause__ is missing


def test_missing_diffusers_fails_when_loading_bundle(tmp_path, monkeypatch, adapter_dependencies):
    loader = QwenImage21AdapterLoader()
    monkeypatch.setattr(loader, "get_loader_requirements", lambda: {"diffusers": "==0.42.0"})
    monkeypatch.setattr(base_loader.BaseModelAdapterLoader, "_logged_plugins", set())
    monkeypatch.setattr(dependency_check.DependencyChecker, "_requirements", {})
    monkeypatch.setattr(dependency_check, "metadata_version", Mock(side_effect=PackageNotFoundError("diffusers")))
    monkeypatch.setitem(sys.modules, "diffusers", None)

    loader.precheck("Qwen-Image-2.1", tmp_path)
    with pytest.raises(VersionError, match="diffusers==0.42.0") as error:
        loader.load("Qwen-Image-2.1", tmp_path)
    assert error.value.code == 101
    assert isinstance(error.value.__cause__, ModuleNotFoundError)
    assert error.value.__cause__.name == "diffusers"
