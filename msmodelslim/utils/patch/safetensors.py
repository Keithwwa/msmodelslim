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

import torch


#: (torch dtype 名, safetensors dtype 名, 字节宽度)
_UNSIGNED_INT_DTYPES = (
    ("uint16", "U16", 2),
    ("uint32", "U32", 4),
    ("uint64", "U64", 8),
)


def _patch_safetensors_torch():
    """补齐 safetensors.torch 缺失的无符号整型映射（不覆盖已有项）。"""
    try:
        import safetensors.torch as stt
    except ImportError:
        return

    size_map = getattr(stt, "_SIZE", None)
    type_map = getattr(stt, "_TYPES", None)
    if not isinstance(size_map, dict) or not isinstance(type_map, dict):
        return

    for torch_name, safe_name, size in _UNSIGNED_INT_DTYPES:
        dtype = getattr(torch, torch_name, None)
        if dtype is None:
            continue
        # safetensors <= 0.5.x 的 torch 适配层没有登记 torch 2.3+ 新增的无符号整型；
        # 底层 Rust 序列化本身支持 U16/U32/U64，补上映射即可正常 save/load。
        size_map.setdefault(dtype, size)
        type_map.setdefault(safe_name, dtype)


def patch_safetensors():
    """兼容低版本 safetensors 无法读写 uint16/uint32/uint64 张量的问题。

    safe_file 会在 _tobytes 里查 _SIZE[tensor.dtype]；W2A8 的 out_dim_scale 以
    uint64 落盘，在 safetensors 0.4.5/0.5.x 上会直接抛 KeyError: torch.uint64。
    """
    _patch_safetensors_torch()
