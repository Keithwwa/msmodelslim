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
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from msmodelslim.core.const import DeviceType


@pytest.mark.parametrize(
    "args, device, available, expected",
    [
        ([], DeviceType.NPU, True, 0),
        (["--device_id", "4"], DeviceType.NPU, True, 4),
        (["--device_id=3"], DeviceType.NPU, True, 3),
        (["--device_id", "4", "5"], DeviceType.NPU, True, 4),
        (["--device", "npu:2,3"], DeviceType.NPU, True, 2),
        (["--device=npu:6"], DeviceType.NPU, True, 6),
        (["--device_id", "4"], DeviceType.CPU, True, None),
        (["--device_id", "4"], DeviceType.NPU, False, None),
    ],
)
def test_select_device_before_loading_either_component(bundle_adapter, monkeypatch, args, device, available, expected):
    for name in ("transformer", "text_encoder"):
        (bundle_adapter.model_path / name).mkdir()
    monkeypatch.setattr(sys, "argv", ["msmodelslim", "quant", *args])
    npu = SimpleNamespace(is_available=Mock(return_value=available), set_device=Mock())
    monkeypatch.setattr(torch, "npu", npu, raising=False)

    order = Mock()
    order.attach_mock(npu.set_device, "set_device")
    monkeypatch.setattr(bundle_adapter._dit_adapter, "init_model", order.load_dit)
    monkeypatch.setattr(bundle_adapter, "_create_text_encoder_adapter", order.create_encoder)
    bundle_adapter.init_model(device)

    calls = [] if expected is None else [call.set_device(expected)]
    assert order.mock_calls == calls + [
        call.create_encoder(),
        call.load_dit(device),
        call.create_encoder().init_model(device),
    ]
    if device == DeviceType.CPU:
        npu.is_available.assert_not_called()
