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

import numpy as np
import pytest
import torch
import safetensors.torch as stt
from safetensors.torch import load_file, save_file

from msmodelslim.utils.patch.safetensors import patch_safetensors


@pytest.fixture
def _restore_safetensors_maps():
    saved_size = dict(stt._SIZE)
    saved_types = dict(stt._TYPES)
    try:
        yield
    finally:
        stt._SIZE.clear()
        stt._SIZE.update(saved_size)
        stt._TYPES.clear()
        stt._TYPES.update(saved_types)


def _uint64_tensor():
    return torch.from_numpy(np.array([1, 2**40 + 7, 0xFFFFE000], dtype=np.uint64))


def test_patch_safetensors_fills_missing_unsigned_mappings(_restore_safetensors_maps):
    """模拟 safetensors 0.4.5/0.5.x：删掉无符号整型映射后补丁应补齐 uint64 等。"""
    for name in ("uint16", "uint32", "uint64"):
        dtype = getattr(torch, name)
        stt._SIZE.pop(dtype, None)
        stt._TYPES.pop("U" + name[-2:], None)

    patch_safetensors()

    assert stt._SIZE[torch.uint64] == 8
    assert stt._TYPES["U64"] is torch.uint64


def test_patch_safetensors_roundtrips_uint64_safetensors(_restore_safetensors_maps, tmp_path):
    """补丁后 save_file/load_file 能真实写出并读回 uint64 张量，与高版本行为一致。"""
    stt._SIZE.pop(torch.uint64, None)
    stt._TYPES.pop("U64", None)
    patch_safetensors()

    tensor = _uint64_tensor()
    path = tmp_path / "w2a8.safetensors"
    save_file({"scale": tensor}, str(path))

    loaded = load_file(str(path))
    assert loaded["scale"].dtype == torch.uint64
    assert torch.equal(loaded["scale"], tensor)


def test_patch_safetensors_keeps_existing_mappings(_restore_safetensors_maps):
    """已有映射不应被覆盖。"""
    stt._SIZE[torch.uint64] = 8
    stt._TYPES["U64"] = torch.uint64

    patch_safetensors()

    assert stt._SIZE[torch.uint64] == 8
    assert stt._TYPES["U64"] is torch.uint64


def test_patch_safetensors_accepts_mixed_dtypes(_restore_safetensors_maps, tmp_path):
    """W2A8 三件套混合 dtype 一起落盘：uint8 / float8_e4m3fn / uint64。"""
    stt._SIZE.pop(torch.uint64, None)
    stt._TYPES.pop("U64", None)
    patch_safetensors()

    tensors = {
        "w.packed_indices": torch.zeros(2, 3, dtype=torch.uint8),
        "w.codebooks": torch.tensor([0x38, 0x40], dtype=torch.uint8).view(torch.float8_e4m3fn),
        "w.out_dim_scale": _uint64_tensor(),
    }
    path = tmp_path / "mixed.safetensors"
    save_file(tensors, str(path))

    loaded = load_file(str(path))
    assert loaded["w.packed_indices"].dtype == torch.uint8
    assert loaded["w.codebooks"].dtype == torch.float8_e4m3fn
    assert loaded["w.out_dim_scale"].dtype == torch.uint64
    assert torch.equal(loaded["w.out_dim_scale"], tensors["w.out_dim_scale"])
