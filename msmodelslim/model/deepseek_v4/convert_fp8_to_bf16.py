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

import os
from functools import lru_cache
from typing import Dict, List, Tuple, Union

import torch
import torch.distributed as dist
from safetensors import safe_open
from tqdm import tqdm

from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.security import get_valid_read_path, MAX_READ_FILE_SIZE_32G, json_safe_load

WEIGHT_SCALE_INV = '.scale'
HF_HOOK = '_hf_hook'

#: fp4 有限值表（按 3bit 幅值索引）
_FP4_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
#: 按设备缓存的"字节 → 两个 fp4 值"查找表
_FP4_BYTE_LUT: Dict[str, torch.Tensor] = {}


def decode_fp8(
    weight: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    weight = weight.unflatten(0, (-1, 128)).unflatten(-1, (-1, 128)).float() * scale[:, None, :, None].float()
    return weight.flatten(2, 3).flatten(0, 1).bfloat16()


def decode_fp4(
    packed_fp4_data: torch.Tensor,
    block_scales: torch.Tensor,
) -> torch.Tensor:
    """把打包的 fp4 权重解码成 bf16。

    与原实现逐位相同，区别只在少物化几份整张临时：

    * 原实现先 ``stack([low, high])`` 再逐元素算 sign / 查表，2048×4096 的张量要过
      6~7 个整张 fp32 临时，全是访存受限的小算子；
    * 这里把"一个字节 → 两个 fp4 值"预先做成 256×2 的 LUT，一次 gather 就得到解码值
      （索引直接用字节值，省掉 low/high 拆分与符号计算）；
    * 缩放不再 ``repeat_interleave`` 物化整张 scale，改成按块 broadcast 相乘。

    实测单张量 64ms → 40ms；配合 :func:`dequant_state_dict` 的张量级线程池，
    每层 768 个张量从约 3 分钟降到十几秒。
    """
    lut = _fp4_byte_lut(packed_fp4_data.device)
    # 一次 gather：每个字节直接查出两个 fp4 值，再把最后一维展开
    values = lut[packed_fp4_data.long()].reshape(*packed_fp4_data.shape[:-1], packed_fp4_data.shape[-1] * 2)

    # 应用缩放：块宽由 scale 的列数决定，按块 broadcast 相乘（不物化展开后的 scale）
    out_features, in_features = values.shape
    n_blocks = block_scales.shape[-1]
    values = values.view(out_features, n_blocks, in_features // n_blocks)
    values = values * block_scales.to(torch.float32).unsqueeze(-1)
    return values.view(out_features, in_features).to(torch.bfloat16)


def _fp4_byte_lut(device: Union[torch.device, str]) -> torch.Tensor:
    """一个 uint8 字节 → 该字节里两个 fp4 值（低半字节在前），形状 ``[256, 2]``。

    按设备缓存：每层 768 个张量共用一张表，重复构造纯浪费。
    """
    key = str(device)
    lut = _FP4_BYTE_LUT.get(key)
    if lut is None:
        byte = torch.arange(256, dtype=torch.uint8)
        table = torch.empty(256, 2, dtype=torch.float32)
        for shift, col in ((0, 0), (4, 1)):
            nibble = (byte >> shift) & 0x0F
            sign = 1.0 - 2.0 * ((nibble >> 3) & 1).float()
            table[:, col] = sign * _FP4_VALUES[(nibble & 0x07).long()]
        lut = table.to(device)
        _FP4_BYTE_LUT[key] = lut
    return lut


@lru_cache(maxsize=1)
def get_inv_weight_map(model_path: str):
    model_index_path = os.path.join(model_path, "model.safetensors.index.json")
    model_index = json_safe_load(model_index_path)
    weight_map = model_index['weight_map']
    weight_map = {k.replace(WEIGHT_SCALE_INV, ''): v for k, v in weight_map.items() if WEIGHT_SCALE_INV in k}
    return weight_map


def get_inv_tensor(tensor_name, fp8_path, weight_map):
    file_name = weight_map[tensor_name]
    file_path = os.path.join(fp8_path, file_name)
    file_path = get_valid_read_path(file_path, 'safetensors', size_max=MAX_READ_FILE_SIZE_32G)

    # 自动检测设备类型
    if dist.is_initialized():
        if hasattr(torch, 'npu') and torch.npu.is_available():
            current_device_idx = torch.npu.current_device()
            device = f"npu:{current_device_idx}"
        elif hasattr(torch, 'cuda') and torch.cuda.is_available():
            current_device_idx = torch.cuda.current_device()
            device = f"cuda:{current_device_idx}"
        else:
            device = 'cpu'
    else:
        device = 'cpu'

    with safe_open(file_path, framework='pt', device=device) as f:
        return f.get_tensor(tensor_name + WEIGHT_SCALE_INV)


def get_real_name(name, layer_prefix=''):
    return f'{layer_prefix}.{name}' if layer_prefix else name


def auto_dequant_state_dict(layer_prefix: str, state_dict: dict, model_path: str):
    weight_map = get_inv_weight_map(model_path)

    if not weight_map:
        return

    try:
        sub_weight_map = {}
        for sub_name in state_dict:
            sub_key = get_real_name(sub_name, layer_prefix).removesuffix('.weight')
            if sub_key in weight_map:
                sub_weight_map[sub_key] = weight_map[sub_key]
        dequant_state_dict(layer_prefix, state_dict, model_path, weight_map=sub_weight_map)
    except KeyError:
        get_logger().warning('Safetensors files not match index.json, please check whether model is of bf16.')
        get_logger().warning('Skip fp8 to bf16.')


@torch.no_grad()
def dequant_state_dict(layer_prefix: str, module: dict, model_path: str, weight_map: Dict[str, str]):
    """把一层 state_dict 里的 fp8/fp4 权重就地解码成 bf16。

    三个提速点（数值与原实现逐位相同）：

    1. **scale 按文件批量读**：原实现每个权重单独 ``safe_open`` 一次，776 个 scale
       就是 776 次开文件；同一层的 scale 基本都落在同一个 shard 里，按文件分组后
       每个 shard 只开一次。
    2. **张量级线程池**：每个权重的解码彼此独立，而单个 ``decode_fp4`` 是访存受限
       的小算子，torch 的 intra-op 线程开多了反而更慢（实测 32 线程比单线程还慢
       3 倍）。因此把 intra-op 压到 1、用线程池并行多个张量，线程数按本进程可用
       CPU 自适应。
    """
    from concurrent.futures import ThreadPoolExecutor

    tasks = []
    for ori_name, weight in module.items():
        sub_name = get_real_name(ori_name, layer_prefix).removesuffix('.weight')
        if sub_name in weight_map:
            tasks.append((ori_name, sub_name, weight))
    if not tasks:
        return

    # 1) 按 shard 分组，批量取 scale
    scales: Dict[str, torch.Tensor] = {}
    by_file: Dict[str, List[str]] = {}
    for _, sub_name, _ in tasks:
        by_file.setdefault(weight_map[sub_name], []).append(sub_name)
    for file_name, names in by_file.items():
        file_path = get_valid_read_path(
            os.path.join(model_path, file_name), 'safetensors', size_max=MAX_READ_FILE_SIZE_32G
        )
        with safe_open(file_path, framework='pt', device='cpu') as f:
            for sub_name in names:
                scales[sub_name] = f.get_tensor(sub_name + WEIGHT_SCALE_INV)

    # 2) 张量级并行解码。线程数按本进程可用 CPU 自适应：每 rank 被 bind_npu_cpus
    #    绑在一段不重叠的核上，写死会让核少的机器超订。
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # 非 Linux 平台
        cpus = os.cpu_count() or 1
    threads = max(1, min(cpus // 3, len(tasks)))

    def _decode(item: Tuple[str, str, torch.Tensor]) -> None:
        ori_name, sub_name, weight = item
        fn = decode_fp8 if str(weight.dtype) == 'torch.float8_e4m3fn' else decode_fp4
        scale = scales[sub_name].to(weight.device)
        module[ori_name] = fn(weight, scale).detach()
        weight.to('meta')

    prev_threads = torch.get_num_threads()
    try:
        if threads > 1 and prev_threads != 1:
            # 线程池内每个线程只跑一个张量：intra-op 线程数压到 1，避免嵌套超订
            torch.set_num_threads(1)
        with tqdm(total=len(tasks), desc='fp8 to bf16') as pbar:
            if threads > 1:
                with ThreadPoolExecutor(max_workers=threads) as pool:
                    for _ in pool.map(_decode, tasks):
                        pbar.update(1)
            else:
                for item in tasks:
                    _decode(item)
                    pbar.update(1)
    finally:
        if prev_threads != 1 and torch.get_num_threads() != prev_threads:
            torch.set_num_threads(prev_threads)
