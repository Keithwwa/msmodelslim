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
MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

VPTQ 多卡（EP）路径单测：

  * shared 单元：各 rank 本地激活算出局部 Hessian，all_reduce 汇总全局 Hessian 后
    由 DTS 分派给单个 owner 编码，再广播回其余 rank；
  * local_only 单元：各 rank 直接用自己的激活编码，互不干扰；
  * 全流程无死锁：shared 结果与"局部 Hessian 求和后单卡编码"逐位一致
    （与把各 rank 激活拼接再算 H 只差浮点舍入）。
"""

import os

# spawn 子进程重新 import 本模块；必须先于 torch 导入设置，避免无运行库环境加载失败。
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core import quantization_schema as qir
from msmodelslim.core.quantization_algorithm.vptq import (
    VptqEncoder,
    VptqProcessor,
    VptqProcessorConfig,
)
from msmodelslim.core.quantization_algorithm.vptq.encoder_config import VptqEncoderConfig
from test.cases.utils.distributed.dts_distributed_spawn import (
    run_distributed_spawn,
    spawn_queue,
)

IN, OUT = 32, 32
TOKENS = 8
CFG = VptqEncoderConfig(
    tile_out=32,
    tile_in=32,
    vector_len=2,
    codebook_size=16,
    grid=4,
    lloyd_iters=4,
    group=32,
)


def _shard_input(rank: int) -> torch.Tensor:
    return torch.randn(TOKENS, IN, generator=torch.Generator().manual_seed(100 + rank))


def _shared_weight(seed: int) -> torch.Tensor:
    return torch.randn(OUT, IN, generator=torch.Generator().manual_seed(seed))


class _DistLayer(nn.Module):
    """模拟 EP 层：shared 线性各 rank 同名持有，local 线性仅本 rank 持有（同名不同序号）。"""

    def __init__(self, rank: int):
        super().__init__()
        self.shared_a = nn.Linear(IN, OUT, bias=False)
        self.shared_b = nn.Linear(IN, OUT, bias=False)
        # 前向未命中的 shared 单元：两端都拿不到激活，按零 Hessian 处理。
        self.shared_unused = nn.Linear(IN, OUT, bias=False)
        self.shared_a.weight.data = _shared_weight(11)
        self.shared_b.weight.data = _shared_weight(12)
        self.shared_unused.weight.data = _shared_weight(13)
        local = nn.Linear(IN, OUT, bias=False)
        local.weight.data = _shared_weight(20 + rank)
        setattr(self, f"local{rank}", local)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.shared_a(x) + self.shared_b(x)
        for name in ("local0", "local1"):
            if hasattr(self, name):
                out = out + getattr(self, name)(x)
        return out


def _worker(rank: int, world_size: int, work_queue) -> None:
    _ = world_size
    from msmodelslim.utils.distributed import clear_distributed_task_work_queue, set_distributed_task_work_queue

    if work_queue is not None:
        set_distributed_task_work_queue(work_queue)
    try:
        torch.set_num_threads(1)
        model = _DistLayer(rank)
        x = _shard_input(rank)
        request = BatchProcessRequest(name="layer0", module=model, datas=[((x,), {})])
        encoder = VptqEncoder(CFG, rounds=1)
        processor = VptqProcessor(model, VptqProcessorConfig(), encoder=encoder)
        processor.preprocess(request)
        processor.process(request)

        # 所有本 rank 命中的单元都应替换成 VPTQ IR
        assert isinstance(model.shared_a, qir.W2A8VptqFakeQuantLinear)
        assert isinstance(model.shared_b, qir.W2A8VptqFakeQuantLinear)
        assert isinstance(model.shared_unused, qir.W2A8VptqFakeQuantLinear)
        local_name = f"local{rank}"
        local_module = getattr(model, local_name)
        assert isinstance(local_module, qir.W2A8VptqFakeQuantLinear)
        assert model(x).shape == (TOKENS, OUT)

        # shared 单元参考：H = H0 + H1，用全局 Hessian 按单矩阵（B=1）口径编码
        h0 = _shard_input(0).t() @ _shard_input(0)
        h1 = _shard_input(1).t() @ _shard_input(1)
        h_global = h0 + h1
        zero_h = torch.zeros_like(h_global)
        for tag, module, seed, hess in (
            ("shared_a", model.shared_a, 11, h_global),
            ("shared_b", model.shared_b, 12, h_global),
            ("shared_unused", model.shared_unused, 13, zero_h),
        ):
            weight = _shared_weight(seed)
            ref = encoder.encode([weight], [None], CFG, hessians=[hess])[0]
            _assert_tensors_match(tag, module, ref.tensors)

        # local_only 单元参考：只用本 rank 的激活，不做跨 rank 汇总
        local_ref = encoder.encode([_shared_weight(20 + rank)], [x], CFG)[0]
        _assert_tensors_match(local_name, local_module, local_ref.tensors)
    finally:
        if work_queue is not None:
            clear_distributed_task_work_queue()


def _assert_tensors_match(tag: str, module, tensors) -> None:
    for name, expected in tensors.items():
        actual = getattr(module, f"weight_{name.split('_', 1)[1]}")
        assert torch.equal(actual.data, expected), f"{tag}.{name} 与单卡参考不一致"


def test_vptq_processor_distributed_shared_and_local_only():
    """走共享任务队列（DP runner 的真实路径）：各 rank 抢任务动态分配 owner。"""
    world_size = 2
    work_queue = spawn_queue()
    run_distributed_spawn(
        world_size,
        _worker,
        (work_queue,),
        init_dir_prefix="vptq_dist_gloo_queue_",
    )


def test_vptq_processor_distributed_static_owner():
    """不注入共享队列（静态按 idx % world_size 指派 owner）：覆盖确定性 owner/非 owner 两侧。"""
    world_size = 2
    run_distributed_spawn(
        world_size,
        _worker,
        (None,),
        init_dir_prefix="vptq_dist_gloo_static_",
    )
