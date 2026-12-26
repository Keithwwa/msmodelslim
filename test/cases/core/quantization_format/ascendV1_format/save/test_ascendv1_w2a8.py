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

W2A8 复用 AscendV1 落盘：专家权重必须写出 packed_indices / codebooks /
out_dim_scale 三键并标记 W2A8，且只接受恒等置换；并补真实保存 -> 重新加载 ->
直接解码的闭环 UT（码本以 Saver 交付的 float8_e4m3fn 视图解码，行尺度按
uint64 协议还原为 FP32 并独立计算低 13 位清零后的预期值）。
"""
# pylint: disable=redefined-outer-name

import json
import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantization_algorithm.vptq.pack import unpack_vptq_2bit
from msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1 import (
    ASCENDV1_DESC_JSON_NAME,
    ASCENDV1_SAFETENSORS_NAME,
    AscendV1Config,
    AscendV1Saver,
)
from msmodelslim.core.quantization_format.ascendV1_format.save.interface import (
    AscendV1GlobalModelDtypeInterface,
)
from msmodelslim.core.quantization_schema.w2a8_vptq import W2A8VptqFakeQuantLinear
from msmodelslim.model import IModel

OUT_FEATURES, IN_FEATURES = 128, 256
TILE_OUT, TILE_IN, V_VEC, K_CLUST = 32, 32, 2, 16


def _expected_out_dim_scale(scale: torch.Tensor) -> torch.Tensor:
    """按协议独立计算预期 FP32 行尺度：FP32 位模式清低 13 位。"""
    bits = scale.detach().cpu().to(torch.float32).numpy().view(np.uint32)
    return torch.from_numpy((bits & np.uint32(0xFFFFE000)).view(np.float32).copy())


def _decode_out_dim_scale(raw: torch.Tensor) -> torch.Tensor:
    """按协议从落盘 uint64 还原 FP32 行尺度：低 32 位是 FP32 位模式，高 32 位为 0。"""
    arr = raw.detach().cpu().numpy().astype(np.uint64)
    assert arr.dtype == np.uint64
    assert int((arr >> np.uint64(32)).max(initial=0)) == 0, "out_dim_scale 高 32 位必须为 0"
    assert int((arr & np.uint64(0x1FFF)).max(initial=0)) == 0, "out_dim_scale 低 13 位必须清零"
    return torch.from_numpy((arr & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32).copy())


class _Adapter(AscendV1GlobalModelDtypeInterface):
    def __init__(self, model_path):
        self._model_path = Path(model_path)

    @property
    def model_path(self):
        return self._model_path

    def get_global_model_torch_dtype(self):
        return torch.bfloat16


def _make_module(perm=None) -> W2A8VptqFakeQuantLinear:
    # 落盘协议布局：索引 [Tb, I//16, 16, n_b]，码本 [Tb, nt, K, V]
    index = torch.randint(0, K_CLUST, (OUT_FEATURES // TILE_OUT, IN_FEATURES // 16, 16, 8), dtype=torch.uint8)
    codebook = torch.randint(
        0, 128, (OUT_FEATURES // TILE_OUT, IN_FEATURES // TILE_IN, K_CLUST, V_VEC), dtype=torch.uint8
    )
    scale = torch.rand(OUT_FEATURES, dtype=torch.float32)
    return W2A8VptqFakeQuantLinear(index, codebook, scale, perm=perm, vector_len=V_VEC)


class _MinimalIModel(IModel):
    def __init__(self, model_path):
        self._path = Path(model_path)

    @property
    def model_type(self):
        return "test"

    @property
    def model_path(self):
        return self._path

    @property
    def trust_remote_code(self):
        return False


class TestOnW2A8Vptq:
    @pytest.fixture
    def temp_dir(self):
        d = tempfile.mkdtemp()
        yield d
        if os.path.exists(d):
            shutil.rmtree(d)

    @patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.dist.is_initialized")
    def test_writes_three_keys_and_marks_w2a8(self, mock_dist_init, temp_dir):
        mock_dist_init.return_value = False
        saver = AscendV1Saver(nn.Linear(2, 2), AscendV1Config(save_directory=temp_dir), _Adapter(temp_dir))

        with patch.object(saver, "write_tensor") as mock_write, patch.object(saver, "update_quant_type") as mock_type:
            saver.on_w2a8_vptq("model.layers.0.ffn.experts.0.w1", _make_module())

        suffixes = [call[0][0].rsplit(".", 1)[-1] for call in mock_write.call_args_list]
        assert suffixes == ["packed_indices", "codebooks", "out_dim_scale"]
        assert all(call[0][1] == "W2A8" for call in mock_write.call_args_list)
        mock_type.assert_called_once_with("W2A8")

    @patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.dist.is_initialized")
    def test_perm_is_not_written(self, mock_dist_init, temp_dir):
        mock_dist_init.return_value = False
        saver = AscendV1Saver(nn.Linear(2, 2), AscendV1Config(save_directory=temp_dir), _Adapter(temp_dir))

        with patch.object(saver, "write_tensor") as mock_write:
            saver.on_w2a8_vptq("layer.w1", _make_module(perm=torch.arange(IN_FEATURES)))

        prefixes = [call[0][0] for call in mock_write.call_args_list]
        assert not any(p.endswith(".perm") for p in prefixes)


class TestW2A8SaveReloadDecodeClosedLoop:
    """真实保存 -> 重新加载 -> 直接解码：码本按 Saver 交付的 float8_e4m3fn 视图解码。

    行尺度非均匀（每行不同），并从落盘文件读回 out_dim_scale，按协议恢复 FP32、
    独立计算低 13 位清零后的预期值，断言乘回尺度后的最终权重。
    """

    def test_float8_codebook_decodes_to_expected_weight(self, tmp_path):
        """非均匀行尺度 + 非零码本：解码权重 = 行尺度 × 码本值，行尺度须逐行对应。"""
        source = tmp_path / "source"
        output = tmp_path / "export"
        source.mkdir()
        output.mkdir()
        (source / "config.json").write_text(json.dumps({}), encoding="utf-8")

        gen = torch.Generator().manual_seed(11)
        tb = OUT_FEATURES // TILE_OUT
        nt = IN_FEATURES // TILE_IN
        index = torch.randint(0, K_CLUST, (tb, IN_FEATURES // 16, 16, 8), dtype=torch.uint8, generator=gen)
        # 非均匀码本位码（E4M3 1.0/1.5 交替，0x38/0x3C），且掩掉 NaN 位型
        codebook = torch.randint(0, 128, (tb, nt, K_CLUST, V_VEC), dtype=torch.uint8, generator=gen)
        codebook = codebook % 2 * 0x04 + 0x38
        # 非均匀行尺度：逐行递增，相邻行互不相同，倒序或全 1 都能被捕获
        scale = torch.linspace(0.25, 2.0, OUT_FEATURES, dtype=torch.float32)
        module = W2A8VptqFakeQuantLinear(index, codebook, scale, vector_len=V_VEC)

        model = nn.Module()
        model.w1 = module
        saver = AscendV1Saver(
            model, AscendV1Config(save_directory=str(output), part_file_size=0), _MinimalIModel(source)
        )
        saver.postprocess(BatchProcessRequest(name="", module=model))
        saver.post_run()

        desc = json.loads((output / ASCENDV1_DESC_JSON_NAME).read_text(encoding="utf-8"))
        tensors = load_file(str(output / ASCENDV1_SAFETENSORS_NAME))
        assert desc["model_quant_type"] == "W2A8"
        for suffix in ("packed_indices", "codebooks", "out_dim_scale"):
            assert desc[f"w1.{suffix}"] == "W2A8"
            assert f"w1.{suffix}" in tensors

        saved_index = tensors["w1.packed_indices"]
        saved_codebook = tensors["w1.codebooks"]
        saved_scale = tensors["w1.out_dim_scale"]
        assert saved_codebook.dtype == torch.float8_e4m3fn
        assert saved_index.shape == (tb, IN_FEATURES // 16, 16, 8)
        assert saved_codebook.shape == (tb, nt, K_CLUST, V_VEC)
        assert saved_scale.dtype == torch.uint64 and saved_scale.shape == (OUT_FEATURES,)

        # 行尺度按协议从真实文件恢复，并独立计算低 13 位清零后的预期值
        restored_scale = _decode_out_dim_scale(saved_scale)
        expected_scale = _expected_out_dim_scale(scale)
        assert torch.equal(restored_scale, expected_scale)
        # 非均匀尺度必须逐行保持（全 1 或倒序写入都无法通过）
        assert restored_scale.unique().numel() > OUT_FEATURES // 2
        assert not torch.equal(restored_scale, torch.ones_like(restored_scale))
        assert not torch.equal(restored_scale, torch.flip(expected_scale, dims=[0]))

        # 直接解码得到 D 域权重，再乘回按协议恢复的行尺度
        dense = unpack_vptq_2bit(saved_index, saved_codebook, vector_len=V_VEC)
        rebuilt = dense * restored_scale.view(-1, 1)
        expected = dense * expected_scale.view(-1, 1)
        assert rebuilt.shape == (OUT_FEATURES, IN_FEATURES)
        assert torch.equal(rebuilt, expected)

    def test_reloaded_module_dequantizes_same_as_direct_decode(self, tmp_path):
        """重新用 float8 码本与落盘行尺度构造 IR，dequantize_weight 与直接解码逐位一致。"""
        source = tmp_path / "source"
        output = tmp_path / "export"
        source.mkdir()
        output.mkdir()
        (source / "config.json").write_text(json.dumps({}), encoding="utf-8")

        gen = torch.Generator().manual_seed(7)
        tb = OUT_FEATURES // TILE_OUT
        nt = IN_FEATURES // TILE_IN
        index = torch.randint(0, K_CLUST, (tb, IN_FEATURES // 16, 16, 8), dtype=torch.uint8, generator=gen)
        cb_bits = torch.randint(0, 128, (tb, nt, K_CLUST, V_VEC), dtype=torch.uint8, generator=gen)
        # 非均匀行尺度
        scale = torch.linspace(0.5, 1.5, OUT_FEATURES, dtype=torch.float32)
        module = W2A8VptqFakeQuantLinear(index, cb_bits, scale, vector_len=V_VEC)

        model = nn.Module()
        model.w1 = module
        saver = AscendV1Saver(
            model, AscendV1Config(save_directory=str(output), part_file_size=0), _MinimalIModel(source)
        )
        saver.postprocess(BatchProcessRequest(name="", module=model))
        saver.post_run()

        tensors = load_file(str(output / ASCENDV1_SAFETENSORS_NAME))
        saved_codebook = tensors["w1.codebooks"]  # float8_e4m3fn 视图
        restored_scale = _decode_out_dim_scale(tensors["w1.out_dim_scale"])
        expected_scale = _expected_out_dim_scale(scale)
        assert torch.equal(restored_scale, expected_scale)
        reloaded = W2A8VptqFakeQuantLinear(
            tensors["w1.packed_indices"], saved_codebook, restored_scale, vector_len=V_VEC
        )

        direct = unpack_vptq_2bit(tensors["w1.packed_indices"], saved_codebook, vector_len=V_VEC)
        expected = direct * expected_scale.view(-1, 1)
        assert reloaded.in_features == IN_FEATURES
        assert reloaded.out_features == OUT_FEATURES
        assert torch.equal(reloaded.dequantize_weight(), expected)
        assert torch.equal(reloaded.weight_scale, expected_scale)
