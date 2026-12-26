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

VPTQ 处理器：一层内的每个 ``nn.Linear`` 都是一个量化单元。

流程：

  1. 遍历本层所有 ``nn.Linear``，按 include/exclude 过滤；
  2. 给这些 Linear 挂 ``forward_pre_hook`` 并跑一次校准前向，各自收起输入激活；
  3. 逐个 Linear 取自己的激活 → 交给 :class:`VptqQuantizer` 编码并写回模型。

「一个 Linear 就是一个量化单元」意味着不需要模型结构接口：专家 ``w1/w2/w3``
与 dense 的 ``gate_proj/up_proj/down_proj`` 在算法侧没有区别，也不需要路由掩码。

yaml 只开放两样：``include`` / ``exclude``（选层）。码本结构、求解超参与激活口径
都固定在实现内部（:mod:`encoder_config` / :mod:`quantizer`），不存在"配得动但没测过"的
参数组合。接入新算法只需继承 :class:`~.encoder_base.Encoder` 并登记一个名字，
本文件不用改。
"""

import re
from functools import partial
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F
from pydantic import ConfigDict, Field

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantization_schema.qal.qregistry import QABCRegistry
from msmodelslim.core.quantization_algorithm.base import AutoSessionProcessor, AutoProcessorConfig
from msmodelslim.utils.config_map import _brace_fnmatch
from msmodelslim.utils.distributed import DistHelper, DistributedTaskScheduler, TaskExecutionRecord, TaskSyncContext
from msmodelslim.utils.distributed.task_scheduler.sync import broadcast_tensor_process_group_safe
from msmodelslim.utils.logging import get_logger, logger_setter

from .encoder_base import Encoder, create_encoder
from .quantizer import VptqQuantizer


# 只命中路由专家的 w2（``...ffn.experts.<id>.w2`` / ``experts.<id>.w2``）；
# ``ffn.shared_experts.w2`` 不匹配（它不是路由专家，W2A8 也不按 silu⊙up 口径处理）。
_EXPERT_W2_RE = re.compile(r"^((?:.*\.)?experts\.\d+\.)w2$")


def _dist_ready() -> bool:
    """是否处于可用的多 rank 进程组中。"""
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _comm_device() -> torch.device:
    """集合通信用设备：跟随进程组后端（gloo 只能 CPU，hccl/nccl 用加速器）。"""
    backend = str(dist.get_backend()).lower() if dist.is_initialized() else ""
    try:
        if backend == "hccl" and hasattr(torch, "npu") and torch.npu.is_available():
            return torch.device(f"npu:{torch.npu.current_device()}")
        if backend == "nccl" and torch.cuda.is_available():
            return torch.device(f"cuda:{torch.cuda.current_device()}")
    except Exception:  # nosec B110
        pass
    return torch.device("cpu")


def _is_vptq_ir(module: nn.Module) -> bool:
    import msmodelslim.core.quantization_schema as qir  # 运行期导入，避免与 IR 形成环

    return isinstance(module, qir.W2A8VptqFakeQuantLinear)


class VptqProcessorConfig(AutoProcessorConfig):
    """VPTQ 处理器配置：只暴露模块选择（include / exclude）。

    码本结构、求解超参与激活口径都固定在实现内部，yaml 不开放。
    """

    type: Literal["vptq"] = Field(default="vptq", description="处理器类型，固定为 `vptq`。")

    include: List[str] = Field(default_factory=lambda: ["*"], description="处理的层名模式（glob）。")
    exclude: List[str] = Field(
        default_factory=lambda: ["*mtp*"], description="排除的层名模式（glob）。默认排除 MTP draft 层。"
    )

    # forbid 是刻意的：rounds / tile_out 这类超参必须报错而不是被静默忽略，
    # 否则用户会以为参数生效了、实际跑的是默认值。
    model_config = ConfigDict(extra="forbid")


@QABCRegistry.register(dispatch_key=VptqProcessorConfig, abc_class=AutoSessionProcessor)
@logger_setter(prefix="msmodelslim.core.quantization_algorithm.vptq")
class VptqProcessor(AutoSessionProcessor):
    """对一层内的每个 Linear 独立执行 VPTQ 量化。"""

    def __init__(
        self,
        model: nn.Module,
        config: VptqProcessorConfig,
        adapter: Optional[object] = None,
        encoder: Optional[Encoder] = None,
    ) -> None:
        super().__init__(model)
        # adapter 不提供结构信息：量化粒度就是 Linear，遍历模型即可。
        _ = adapter
        self.config = config
        # 编码器实现固定为内置的 VPTQ；构造参数仅用于测试注入（如 rounds=1 加速）。
        self.encoder: Encoder = create_encoder() if encoder is None else encoder
        self.quantizer = VptqQuantizer(self.encoder)
        # (完整名, 相对本层的名字, 模块)；process 阶段按它逐个写回
        self._units: List[Tuple[str, str, nn.Linear]] = []
        self._activations: Dict[str, List[torch.Tensor]] = {}
        #: 本层内按"输入 chunk 序列的身份"复用激活，供编码阶段识别共享 Hessian。
        #: 键为 ``tuple(id(chunk), ...)``，值为展平后的 CPU fp32 张量。用整条序列而不是
        #: 首元素，是因为多样本校准时每个 Linear 都会收到多个 chunk。
        self._shared_inputs: Dict[Tuple[int, ...], torch.Tensor] = {}
        #: 当前层的根模块；解析 w2 时需要按相对名回取同专家的 w1/w3 原始 Linear。
        self._root: Optional[nn.Module] = None
        #: 分布式场景下区分 shared（各 rank 同名持有）与 local_only（如 EP 专家）。
        self._dist_helper: Optional[DistHelper] = None
        #: DTS 调度 shared 单元时，各 rank 持有全局 Hessian（owner 动态分配，人人可取用）。
        self._pending_hessians: Dict[str, torch.Tensor] = {}

    def is_data_free(self) -> bool:
        # VPTQ 必须用校准激活构造 Hessian。
        return False

    def support_distributed(self) -> bool:
        """支持多卡：按 ``DistHelper`` 区分 shared 与 local_only 两类单元。

        * local_only（如 EP 切分后本 rank 独占的路由专家）：本 rank 直接编码本 rank
          持有的单元，天然并行、不参与跨 rank 同步；
        * shared（各 rank 同名持有的 attention / shared_experts 等）：经
          ``DistributedTaskScheduler`` 按单元分派给单个 owner 编码，再在同步阶段把
          码本三件套广播回其余 rank，保证各 rank 结果一致。

        k-means 初始化是确定性网格（不消耗全局 RNG），误差统计只写 rank 本地日志，
        不影响落盘与各 rank 一致性。
        """
        return True

    # ------------------------------------------------------------ 定位
    @staticmethod
    def _hit(name: str, pattern: str) -> bool:
        """模式既可以直接匹配模块全名，也可以只写层名（自动含其下所有 Linear）。

        两点语义与 ``linear_quant`` 保持一致：

        1. 支持 ``{a,b,c}`` brace 展开。``vptq`` 的 exclude 名单按层压缩后会写成
           ``layers.0.ffn.experts.{50,106,221,252}.w1``；裸 ``fnmatch`` 不认花括号，
           会让整份 exclude 静默失配、把所有本该回退到 MXFP4 的专家也量化掉。
        2. 补 ``pattern.*`` 前缀语义：``include: ["layers.0"]`` 要能选中
           ``layers.0.ffn.experts.0.w1``——``fnmatch`` 是整串匹配，写层名只能命中
           层本身、命不中其子模块，于是"看起来配了、其实一个 Linear 都没量化"。
        """
        return _brace_fnmatch(name, pattern) or _brace_fnmatch(name, pattern + ".*")

    def _match(self, name: str) -> bool:
        if not any(self._hit(name, p) for p in self.config.include):
            return False
        return not any(self._hit(name, p) for p in self.config.exclude)

    @staticmethod
    def _iter_linears(root: nn.Module, prefix: str) -> List[Tuple[str, str, nn.Linear]]:
        """列出 ``root`` 下所有 ``nn.Linear``；共享权重（同一对象多处挂载）只取第一处。"""
        units: List[Tuple[str, str, nn.Linear]] = []
        seen = set()
        for rel_name, sub in root.named_modules():
            if not isinstance(sub, nn.Linear) or id(sub) in seen:
                continue
            seen.add(id(sub))
            full_name = f"{prefix}.{rel_name}" if prefix and rel_name else (prefix or rel_name)
            units.append((full_name, rel_name, sub))
        return units

    def _collect(self, request: BatchProcessRequest) -> List[Tuple[str, str, nn.Linear]]:
        # 只按 Linear 全名判定：模式可能写层名（"layers.0"），也可能只指向层内某个
        # 子模块（"*experts.0.*"），前者命中层名、后者命中子模块，用层名做前置过滤会
        # 把后一种情况整层跳过。
        return [unit for unit in self._iter_linears(request.module, request.name) if self._match(unit[0])]

    # ------------------------------------------------------------ 采集
    def preprocess(self, request: BatchProcessRequest) -> None:
        self._root = request.module
        # 多 rank 时先做一次模块集合交集（shared vs local_only），所有 rank 都要进入。
        self._dist_helper = DistHelper(request.module, prefix=request.name) if _dist_ready() else None
        self._units = self._collect(request)
        # 未命中的层也要透传一次前向，否则后续层拿不到输入。
        if not self._units:
            self._run_forward_if_need(request)
            return

        self._activations = {}
        self._shared_inputs = {}
        handles = [linear.register_forward_pre_hook(self._capture(name)) for name, _, linear in self._units]
        try:
            self._run_forward_if_need(request)
        finally:
            for handle in handles:
                handle.remove()
        get_logger().info("%s: 采集到 %d 个 Linear 单元（%s）", request.name, len(self._units), self.encoder.describe())

    def _capture(self, name: str) -> Callable[[nn.Module, Tuple[Any, ...]], None]:
        """记录该 Linear 真实吃到的输入（MoE 专家 w2 的输入不是层输入）。

        这里**只记录原设备上的张量本身**，不在 hook 里做 dtype/设备搬运：``.detach()``
        与跨设备 ``.to()`` 都会返回新对象，一旦在 hook 里拷贝，下游按 ``id()`` 认
        "共享输入"就永远不成立，Hessian 去重会静默失效。转换统一推迟到 :meth:`_take`。
        """

        def hook(module: nn.Module, args: Tuple[Any, ...]) -> None:
            _ = module
            if args and torch.is_tensor(args[0]) and args[0].numel():
                self._activations.setdefault(name, []).append(args[0])

        return hook

    def _take(self, name: str) -> Optional[torch.Tensor]:
        """取出并释放该 Linear 的激活；同一 Linear 被多次调用时按 token 维拼接。

        去重按**整条 chunk 序列**的身份判定：校准集有多个样本时每个 Linear 都会收到
        多个 chunk，拼接后必然是全新对象；只比对首元素的话，多样本下 w1/w3 就认不出
        "共享同一份输入"，Hessian 去重会退化成逐个分解。
        """
        chunks = self._activations.pop(name, None)
        if not chunks:
            return None
        key = tuple(id(chunk) for chunk in chunks)
        cached = self._shared_inputs.get(key)
        if cached is not None:
            return cached
        # 注: 整层数百个单元的激活同时驻留显存会挤爆 32GB 卡(实测 >10GB),
        # 统一退回 CPU 暂存, 编码时按批搬回卡上。
        if len(chunks) == 1:
            act = chunks[0].detach().reshape(-1, chunks[0].shape[-1])
        else:
            act = torch.cat([c.reshape(-1, c.shape[-1]) for c in chunks], dim=0).detach()
        act = act.to("cpu", torch.float32)
        act = self._drop_val_tail(act)
        self._shared_inputs[key] = act
        return act

    #: W2A8 ``--val-tokens`` 口径：尾部这些 token 不进入 Hessian，专供 verify 使用。
    VAL_TOKENS = 16384

    @staticmethod
    def _drop_val_tail(act: torch.Tensor) -> torch.Tensor:
        """按 W2A8 ``--val-tokens`` 口径丢弃尾部留出 token（仅用于 verify，不参与量化）。

        W2A8 在 ``quantize_layer`` 里做 ``X_cpu[:-val_tokens]``：尾部 16384 个 token
        不进入 Hessian，专供 verify 使用。仓库若全量参与，Hessian 的样本集会更大，
        与 W2A8 不同源。这里逐 Linear 丢弃自己的尾部——各 Linear 的 T 相同时，
        与"整层丢弃尾部"等价。
        """
        val = VptqProcessor.VAL_TOKENS
        if act.shape[0] <= val:
            return act
        return act[:-val]

    # ------------------------------------------------------------ 执行
    @torch.no_grad()
    def process(self, request: BatchProcessRequest) -> None:
        """本层 Linear 量化：同形状合批编码后写回模型。

        单卡（或 ``world_size == 1``）走原路径。多 rank 时按 ``DistHelper`` 分类：

        * ``local_only``（本 rank 独占，如 EP 切分后的路由专家）：本地直接编码，
          天然并行；
        * ``shared``（各 rank 同名持有）：把每个单元的全局 Hessian 先 ``all_reduce``
          汇总（通过 ``VptqQuantizer.quantize(..., hessians=...)`` 输入），再由
          ``DistributedTaskScheduler`` 把单元分派给单个 owner 编码，同步阶段把
          码本三件套广播回其余 rank。
        """
        units = self._units
        try:
            if not units:
                return
            inputs = self._collect_inputs(units, request.name)
            if not _dist_ready() or self._dist_helper is None:
                # 同形状的 Linear 会被合并成 batch 编码，避免逐个矩阵调算子
                # （专家层一层就有 384 个专家 Linear）。
                self.quantizer.quantize(request.module, inputs)
                self._report_coverage(request, units)
                return

            dist_helper = self._dist_helper
            shared_units: List[Tuple[str, str, nn.Linear, Optional[torch.Tensor]]] = []
            local_units: List[Tuple[str, str, nn.Linear, Optional[torch.Tensor]]] = []
            for (full_name, rel_name, linear), (_, act) in zip(units, inputs):
                if dist_helper.is_shared(full_name):
                    shared_units.append((full_name, rel_name, linear, act))
                else:
                    local_units.append((full_name, rel_name, linear, act))

            # 1) local_only：本 rank 直接编码。
            if local_units:
                self.quantizer.quantize(request.module, [(rel_name, act) for _, rel_name, _, act in local_units])

            # 2) shared：各 rank 汇总全局 Hessian，再由 DTS owner 编码并广播。
            if shared_units:
                self._quantize_shared(shared_units)

            self._report_coverage(request, units)
        finally:
            self._activations.clear()
            self._shared_inputs.clear()
            self._pending_hessians.clear()
            self._units = []
            self._dist_helper = None
            # 层间强同步 + 归还显存：避免 AICPU 位算子队列跨层积压，
            # 也避免碎片随层数累积（第 35 层曾在 32GB 卡上触发 OOM 超时）。
            try:
                if torch.npu.is_available():
                    torch.npu.synchronize()
                    torch.npu.empty_cache()
            except Exception:  # nosec B110
                pass

    def _quantize_shared(
        self,
        shared_units: List[Tuple[str, str, nn.Linear, Optional[torch.Tensor]]],
    ) -> None:
        """shared 单元：各 rank 本地激活生成 Hessian 并 all_reduce 汇总为全局 Hessian，
        然后经 DTS 分派给单个 owner 编码，同步阶段把码本三件套广播回其余 rank。

        关键约束：``all_reduce`` 是集合通信，所有 rank 调用的次数与顺序必须完全一致。
        因此这里按 ``rel_name`` 排序后逐单元归约，输入激活为 ``None`` 的单元用零矩阵
        占位参与归约（保证各 rank 调用序列对齐），不做依赖 ``id()`` 的本地去重。
        """
        comm_dev = _comm_device()
        ordered = sorted(shared_units, key=lambda u: u[1])
        self._pending_hessians = {}
        # 各 rank 先完成本地 local_only 编码再进入集合通信；用 barrier 对齐到达时间，
        # 避免 HCCL 上先到 rank 等待过久触发建链超时。
        dist.barrier()
        for _, rel_name, linear, act in ordered:
            in_dim = int(linear.weight.shape[1])
            if act is None or act.numel() == 0:
                h = torch.zeros(in_dim, in_dim, dtype=torch.float32, device=comm_dev)
            else:
                x = act.to(device=comm_dev, dtype=torch.float32)
                h = x.t() @ x
            dist.all_reduce(h, op=dist.ReduceOp.SUM)
            self._pending_hessians[rel_name] = h.cpu()

        # DTS 分派：排序保证各 rank 提交顺序一致（语义哈希必须一致）。
        with DistributedTaskScheduler(self.model) as dts:
            for _, rel_name, _, _ in ordered:
                dts.submit(
                    fn=partial(self._encode_shared_unit, rel_name),
                    args=(),
                    dependencies=[],
                    sync_fn=partial(self._sync_shared_unit, rel_name),
                    parallel=True,
                )
            dts.run()

    def _encode_shared_unit(self, rel_name: str) -> None:
        """DTS owner 任务：用本 rank 合并后的全局 Hessian 编码单个 shared 单元。"""
        hess = self._pending_hessians[rel_name]
        self.quantizer.quantize(self._root, [(rel_name, None)], hessians={rel_name: hess})

    def _sync_shared_unit(self, rel_name: str, record: TaskExecutionRecord, sync_ctx: TaskSyncContext) -> None:
        """DTS 同步阶段：把 owner 的编码结果广播给其余 rank（IR 三件套或回退权重）。"""
        owner = record.executor_rank
        root = self._root
        module = root.get_submodule(rel_name) if rel_name else root
        meta_list: List[Dict[str, Any]] = [{}]
        if sync_ctx.rank == owner:
            if _is_vptq_ir(module):
                meta_list[0] = {
                    "ir": True,
                    "vector_len": module.vector_len,
                    "codebook_size": module.codebook_size,
                    "shapes": {
                        "weight_index": tuple(module.weight_index.shape),
                        "weight_codebook": tuple(module.weight_codebook.shape),
                        "weight_scale": tuple(module.weight_scale.shape),
                    },
                }
            elif isinstance(module, nn.Linear):
                meta_list[0] = {"ir": False, "linear": True}
            else:
                meta_list[0] = {"ir": False, "linear": False}
        dist.broadcast_object_list(meta_list, src=owner)
        meta: Dict[str, Any] = meta_list[0]
        if not meta.get("ir"):
            # bf16 回退（或未替换为 IR 但仍改了权重）时同步重建后的 Linear 权重。
            if meta.get("linear") and isinstance(module, nn.Linear):
                broadcast_tensor_process_group_safe(module.weight.data, owner)
            return
        if sync_ctx.rank != owner and not _is_vptq_ir(module):
            import msmodelslim.core.quantization_schema as qir

            sh = meta["shapes"]
            dev = module.weight.device if hasattr(module, "weight") else torch.device("cpu")
            bias = module.bias.data if isinstance(module, nn.Linear) and module.bias is not None else None
            module = qir.W2A8VptqFakeQuantLinear(
                torch.empty(sh["weight_index"], dtype=torch.uint8, device=dev),
                torch.empty(sh["weight_codebook"], dtype=torch.uint8, device=dev),
                torch.empty(sh["weight_scale"], dtype=torch.float32, device=dev),
                bias=bias,
                vector_len=meta["vector_len"],
                codebook_size=meta["codebook_size"],
            )
            self.quantizer._replace(root, rel_name, module)
        for p in (module.weight_index, module.weight_codebook, module.weight_scale):
            broadcast_tensor_process_group_safe(p.data, owner)

    def _collect_inputs(
        self, units: List[Tuple[str, str, nn.Linear]], layer_name: str
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """取出各 Linear 的输入激活，返回 ``[(rel_name, activation 或 None)]``。

        两处与 W2A8 Stage C 对齐的口径：

        1. **w2 的 Hessian 输入由 w1/w3 复算**。W2A8 用
           ``U = silu(X_e·W1ᵀ) ⊙ (X_e·W3ᵀ)`` 构造 ``H2 = UᵀU``，其中不含
           ``swiglu_limit`` 截断、也不含路由权重；而模型前向里 w2 实际吃的是
           ``weights ⊙ silu(clamp(gate)) ⊙ clamp(up)``。直接用 hook 抓到的输入会让
           Hessian 与 W2A8 不同源。这里按同专家的 w1/w3 权重重新算一遍，与 Stage C 同式。
        2. **未命中路由的专家给零 Hessian**。W2A8 用 ``mask[:, e]`` 取 token 子集，
           该专家没被路由时 ``X_e`` 为空、``H`` 为零矩阵；此处同样返回 ``None``，
           由编码器按零 Hessian 处理（GPTQ 侧退化为无补偿，码本仍成立）。不借用其他
           专家的激活兜底——那会让 Hessian 指向错误的方向，且与 W2A8 不可比。
        """
        taken = {rel_name: self._take(name) for name, rel_name, _ in units}
        resolved: List[Tuple[str, Optional[torch.Tensor]]] = []
        unrouted = 0
        recomputed = 0
        for _, rel_name, linear in units:
            act = taken.get(rel_name)
            if act is None:
                unrouted += 1
                resolved.append((rel_name, None))
                continue
            expert_input = self._expert_w2_input(rel_name, taken)
            if expert_input is not None:
                act = expert_input
                recomputed += 1
            resolved.append((rel_name, act))
        if recomputed:
            get_logger().info("%s: %d 个 w2 的 Hessian 输入按 silu(x·w1ᵀ)⊙(x·w3ᵀ) 复算", layer_name, recomputed)
        if unrouted:
            get_logger().warning(
                "%s: %d/%d 个 Linear 未被路由命中，按零 Hessian 处理（GPTQ 无补偿）", layer_name, unrouted, len(units)
            )
        return resolved

    def _expert_w2_input(self, rel_name: str, taken: Dict[str, Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
        """若 ``rel_name`` 是路由专家的 w2，用同专家 w1/w3 复算其 Hessian 输入。

        ``shared_experts.w2`` 不匹配（它不是路由专家，W2A8 也不按此口径处理），
        保持"一个 Linear 就是一个量化单元"的通用语义。
        """
        match = _EXPERT_W2_RE.match(rel_name or "")
        if match is None:
            return None
        prefix = match.group(1)
        try:
            w1 = self._model_unit(f"{prefix}w1")
            w3 = self._model_unit(f"{prefix}w3")
        except AttributeError:
            return None
        if not isinstance(w1, nn.Linear) or not isinstance(w3, nn.Linear):
            return None
        # w1/w3 与 w2 吃同一份专家输入 X_e；取不到就说明该专家未被路由
        x = taken.get(f"{prefix}w1")
        if x is None:
            return None
        # ``_take`` 交回的是 CPU fp32 暂存，权重在加速器上，须显式搬回去再算，
        # 否则跨设备 matmul 直接报错。
        weight = w1.weight.detach()
        xd = x.to(device=weight.device, dtype=weight.dtype)
        gate = F.silu(xd @ weight.T)
        up = xd @ w3.weight.detach().T
        return (gate * up).to("cpu", torch.float32)

    def _model_unit(self, rel_name: str) -> nn.Module:
        """按相对名取本层子模块；层根本身用空串表示。"""
        return self._root.get_submodule(rel_name) if rel_name else self._root

    def _report_coverage(self, request: BatchProcessRequest, units: List[Tuple[str, str, nn.Linear]]) -> None:
        """统计本 rank 上已替换成量化 IR 的单元数，用于确认没有模块被静默漏掉。"""
        root = request.module
        done = 0
        for _, rel_name, _ in units:
            module = root.get_submodule(rel_name) if rel_name else root
            done += 1 if _is_vptq_ir(module) else 0
        get_logger().info("%s: 量化后本地 IR 覆盖 %d/%d", request.name, done, len(units))
