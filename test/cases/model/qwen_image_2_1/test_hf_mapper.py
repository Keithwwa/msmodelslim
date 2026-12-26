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

import json
import weakref
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from msmodelslim.model.qwen_image_2_1 import hf_mapper
from msmodelslim.model.qwen_image_2_1.hf_mapper import (
    _clone_tree,
    align_quant_tensors,
    build_hf_replacement_tree,
)
from msmodelslim.utils.exception import InvalidModelError


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_source_tree(root: Path) -> None:
    transformer = root / "transformer"
    text_encoder = root / "text_encoder"
    vae = root / "vae"
    transformer.mkdir(parents=True)
    text_encoder.mkdir(parents=True)
    vae.mkdir(parents=True)

    save_file(
        {"img_in.weight": torch.ones(2, 2)},
        transformer / "diffusion_pytorch_model-00001-of-00002.safetensors",
    )
    save_file(
        {"proj_out.weight": torch.ones(2, 2) * 2, "proj_out.bias": torch.tensor([1.0, 2.0])},
        transformer / "diffusion_pytorch_model-00002-of-00002.safetensors",
    )
    _write_json(
        transformer / "diffusion_pytorch_model.safetensors.index.json",
        {
            "metadata": {"total_size": 40},
            "weight_map": {
                "img_in.weight": "diffusion_pytorch_model-00001-of-00002.safetensors",
                "proj_out.weight": "diffusion_pytorch_model-00002-of-00002.safetensors",
                "proj_out.bias": "diffusion_pytorch_model-00002-of-00002.safetensors",
            },
        },
    )
    _write_json(transformer / "config.json", {"_class_name": "QwenImage21Transformer2DModel"})

    save_file(
        {
            "model.language_model.layers.0.weight": torch.ones(2, 2) * 3,
            "model.language_model.norm.weight": torch.tensor([4.0, 5.0]),
        },
        text_encoder / "model.safetensors",
    )
    _write_json(text_encoder / "config.json", {"model_type": "qwen3_vl"})
    _write_json(vae / "config.json", {"_class_name": "AutoencoderKL"})
    _write_json(root / "model_index.json", {"_class_name": "QwenImage21Pipeline"})


def _write_quant_expert(save_root: Path, expert: str, tensors: dict, description: dict) -> None:
    expert_dir = save_root / expert
    expert_dir.mkdir(parents=True)
    save_file(tensors, expert_dir / "quant_model_weights.safetensors")
    _write_json(expert_dir / "quant_model_description.json", description)


def test_align_quant_tensors_strips_model_prefix_when_source_is_unprefixed():
    aligned = align_quant_tensors(
        {
            "model.img_in.weight": torch.ones(1),
            "model.img_in.weight_scale": torch.ones(1),
        },
        {"img_in.weight"},
    )
    assert set(aligned) == {"img_in.weight", "img_in.weight_scale"}


@pytest.mark.parametrize(
    "keys",
    [
        pytest.param(("foo.weight", "model.foo.weight"), id="mapped-first"),
        pytest.param(("model.foo.weight", "foo.weight"), id="original-first"),
    ],
)
def test_align_quant_tensors_rejects_collisions_in_either_order(keys):
    tensors = {keys[0]: torch.zeros(1), keys[1]: torch.ones(1)}
    with pytest.raises(InvalidModelError, match="Quantized key collision"):
        align_quant_tensors(tensors, {"model.foo.weight"})


def test_clone_tree_skips_only_staged_top_level_components(tmp_path):
    source = tmp_path / "source"
    target = tmp_path / "target"
    _write_source_tree(source)
    _write_json(source / "processor" / "preprocessor_config.json", {"size": 512})
    _write_json(source / "scheduler" / "scheduler_config.json", {"shift": 1})
    _write_json(source / "extra" / "transformer" / "config.json", {"nested": True})
    _write_json(source / "extra" / "text_encoder" / "config.json", {"nested": True})

    _clone_tree(source, target)

    assert not (target / "transformer").exists()
    assert not (target / "text_encoder").exists()
    for relative_path in (
        "model_index.json",
        "vae/config.json",
        "processor/preprocessor_config.json",
        "scheduler/scheduler_config.json",
        "extra/transformer/config.json",
        "extra/text_encoder/config.json",
    ):
        assert (target / relative_path).read_bytes() == (source / relative_path).read_bytes()


def test_build_hf_replacement_tree_preserves_layout_and_backfills_unquantized_keys(
    tmp_path,
):
    source_root = tmp_path / "source"
    save_root = tmp_path / "save"
    source_root.mkdir()
    save_root.mkdir()
    _write_source_tree(source_root)

    _write_quant_expert(
        save_root,
        "dit",
        {
            "img_in.weight": torch.zeros(2, 2),
            "img_in.weight_scale": torch.ones(2),
        },
        {
            "model_quant_type": "W8A8",
            "img_in.weight": "W8A8",
        },
    )
    _write_quant_expert(
        save_root,
        "text_encoder",
        {
            "model.language_model.layers.0.weight": torch.zeros(2, 2),
            "model.language_model.layers.0.weight_scale": torch.ones(2),
        },
        {
            "model_quant_type": "W8A8",
            "model.language_model.layers.0.weight": "W8A8",
        },
    )

    with patch.object(hf_mapper, "safe_open", wraps=safe_open) as open_spy:
        build_hf_replacement_tree(source_root, save_root)

    # The first DiT shard is fully quantized. Only the second needs backfilling.
    opened = Counter(call.args[0] for call in open_spy.call_args_list if call.args[0].is_relative_to(source_root))
    assert opened == {
        source_root / "transformer" / "diffusion_pytorch_model-00002-of-00002.safetensors": 1,
        source_root / "text_encoder" / "model.safetensors": 1,
    }

    transformer_index = json.loads(
        (save_root / "transformer" / "diffusion_pytorch_model.safetensors.index.json").read_text(encoding="utf-8")
    )
    assert transformer_index["weight_map"]["img_in.weight"] == "diffusion_pytorch_model-00001-of-00002.safetensors"
    assert transformer_index["weight_map"]["proj_out.weight"] == "diffusion_pytorch_model-00002-of-00002.safetensors"
    assert transformer_index["weight_map"]["img_in.weight_scale"] == transformer_index["weight_map"]["img_in.weight"]

    with safe_open(
        save_root / "transformer" / "diffusion_pytorch_model-00001-of-00002.safetensors",
        framework="pt",
    ) as handle:
        assert torch.equal(handle.get_tensor("img_in.weight"), torch.zeros(2, 2))
        assert "img_in.weight_scale" in handle.keys()
    with safe_open(
        save_root / "transformer" / "diffusion_pytorch_model-00002-of-00002.safetensors",
        framework="pt",
    ) as handle:
        assert torch.equal(handle.get_tensor("proj_out.weight"), torch.ones(2, 2) * 2)
        assert torch.equal(handle.get_tensor("proj_out.bias"), torch.tensor([1.0, 2.0]))

    with safe_open(save_root / "text_encoder" / "model.safetensors", framework="pt") as handle:
        assert torch.equal(handle.get_tensor("model.language_model.layers.0.weight"), torch.zeros(2, 2))
        assert "model.language_model.layers.0.weight_scale" in handle.keys()
        assert torch.equal(handle.get_tensor("model.language_model.norm.weight"), torch.tensor([4.0, 5.0]))

    dit_desc = json.loads((save_root / "transformer" / "quant_model_description.json").read_text(encoding="utf-8"))
    assert dit_desc["img_in.weight"] == "W8A8"
    assert dit_desc["proj_out.weight"] == "FLOAT"
    assert (save_root / "vae" / "config.json").is_file()
    assert (save_root / "model_index.json").is_file()
    assert not (save_root / "dit").exists()
    assert not (save_root / ".hf_mapped_staging").exists()
    for component in ("transformer", "text_encoder"):
        config = Path(component) / "config.json"
        assert (save_root / config).read_bytes() == (source_root / config).read_bytes()


@pytest.mark.parametrize("sharded_input", [False, True])
def test_streams_quantized_tensors_one_output_shard_at_a_time(tmp_path, monkeypatch, sharded_input):
    source = tmp_path / "source"
    quant = tmp_path / "quant"
    output = tmp_path / "output"
    _write_source_tree(source)
    quant.mkdir()
    # Split both weights from their scales so each output must read across input shards.
    weights = {
        "model.img_in.weight": torch.full((2, 2), 7.0),
        "model.proj_out.weight": torch.full((2, 2), 8.0),
        "unused.weight": torch.ones(1),
    }
    scales = {
        "model.img_in.weight_scale": torch.tensor([0.5]),
        "model.proj_out.weight_scale": torch.tensor([0.25]),
        "orphan.input_scale": torch.tensor([0.125]),
    }
    if sharded_input:
        weight_map = {}
        for filename, tensors in (("weights.safetensors", weights), ("scales.safetensors", scales)):
            save_file(tensors, quant / filename)
            weight_map.update(dict.fromkeys(tensors, filename))
        _write_json(quant / hf_mapper.ASCENDV1_INDEX_NAME, {"weight_map": weight_map})
    else:
        save_file({**weights, **scales}, quant / hf_mapper.ASCENDV1_WEIGHTS_NAME)

    reads = []
    writes = []
    previous = []

    @contextmanager
    def track_open(path, framework):
        with safe_open(path, framework=framework) as handle:

            def read(key):
                assert all(ref() is None for ref in previous)
                if path.parent == quant:
                    reads.append(key)
                return handle.get_tensor(key)

            yield SimpleNamespace(keys=handle.keys, get_tensor=read)

    def track_save(tensors, path):
        writes.append((path.name, set(reads)))
        reads.clear()
        previous[:] = [weakref.ref(tensor) for tensor in tensors.values()]
        save_file(tensors, path)

    monkeypatch.setattr(hf_mapper, "safe_open", track_open)
    monkeypatch.setattr(hf_mapper, "save_file", track_save)
    layout = hf_mapper.COMPONENT_LAYOUT["dit"]
    hf_mapper._replace_weights_preserving_layout(source / "transformer", quant, output, layout)

    first = "diffusion_pytorch_model-00001-of-00002.safetensors"
    second = "diffusion_pytorch_model-00002-of-00002.safetensors"
    assert writes == [
        (first, {"model.img_in.weight", "model.img_in.weight_scale", "orphan.input_scale"}),
        (second, {"model.proj_out.weight", "model.proj_out.weight_scale"}),
    ]
    assert all(ref() is None for ref in previous)
    index = json.loads((output / layout["index_name"]).read_text(encoding="utf-8"))
    assert index["metadata"]["total_size"] == 52
    assert index["weight_map"]["orphan.input_scale"] == first
    assert index["weight_map"]["proj_out.weight_scale"] == second
    with safe_open(output / second, framework="pt") as handle:
        assert torch.equal(handle.get_tensor("proj_out.weight"), weights["model.proj_out.weight"])
        assert torch.equal(handle.get_tensor("proj_out.weight_scale"), scales["model.proj_out.weight_scale"])
        assert torch.equal(handle.get_tensor("proj_out.bias"), torch.tensor([1.0, 2.0]))


@pytest.mark.parametrize("output", [".", "nested", ".."])
def test_overlap_rejected_before_mapping(tmp_path, output):
    source = tmp_path / "source"
    source.mkdir()
    with pytest.raises(InvalidModelError, match="overlap"):
        build_hf_replacement_tree(source, source / output)
    assert not list(source.iterdir())
