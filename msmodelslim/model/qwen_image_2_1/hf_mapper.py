#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
Copyright (c) 2026 Huawei Technologies Co., Ltd.
msmodelslim is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:
         http://license.coscl.org.cn/MulanPSL2
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

# Qwen-Image-2.1 HuggingFace 目录回写。
# 量化阶段按 expert 落 AscendV1 中间产物，最后一个 expert 完成后把权重复制回
# transformer/ 与 text_encoder/ 的官方文件名，供 vLLM-Omni + MindIE-SD 按 HF 结构加载。

from __future__ import annotations

import json
import os
import shutil
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.logging import get_logger

from .constants import EXPERT_DIT, EXPERT_TEXT_ENCODER, TEXT_ENCODER_DIR, TRANSFORMER_DIR

ASCENDV1_WEIGHTS_NAME = "quant_model_weights.safetensors"
ASCENDV1_INDEX_NAME = "quant_model_weights.safetensors.index.json"
QUANT_DESC_NAME = "quant_model_description.json"
STAGING_DIR_NAME = ".hf_mapped_staging"

COMPONENT_LAYOUT = {
    EXPERT_DIT: {
        "hf_dir": TRANSFORMER_DIR,
        "index_name": "diffusion_pytorch_model.safetensors.index.json",
        "weight_name": "diffusion_pytorch_model.safetensors",
    },
    EXPERT_TEXT_ENCODER: {
        "hf_dir": TEXT_ENCODER_DIR,
        "index_name": "model.safetensors.index.json",
        "weight_name": "model.safetensors",
    },
}

_DESC_META_KEYS = {
    "version",
    "model_quant_type",
    "metadata",
    "group_size",
    "optional",
}


def validate_output_path(source_root: Path, quant_root: Path) -> None:
    """Keep the original checkpoint outside staging and replacement operations."""
    source_root = source_root.resolve()
    quant_root = quant_root.resolve()
    if quant_root.is_relative_to(source_root) or source_root.is_relative_to(quant_root):
        raise InvalidModelError(
            "Qwen-Image-2.1 input and output directories must not overlap.",
            action="Use a separate save path outside the model directory.",
        )


def build_hf_replacement_tree(source_root: Path, quant_root: Path) -> None:
    """Replace both quantized components in a copy of the Hugging Face tree."""
    source_root = Path(source_root).resolve()
    quant_root = Path(quant_root).resolve()
    validate_output_path(source_root, quant_root)

    staging_root = quant_root / STAGING_DIR_NAME
    _remove_path(staging_root)
    staging_root.mkdir(parents=True)

    # Map first: expert output `text_encoder/` shares a name with the HF directory.
    for expert_name in COMPONENT_LAYOUT:
        _map_component(expert_name, source_root, quant_root, staging_root)

    for relative_dir in (TRANSFORMER_DIR, TEXT_ENCODER_DIR, EXPERT_DIT):
        _remove_path(quant_root / relative_dir)
    _clone_tree(source_root, quant_root)

    for layout in COMPONENT_LAYOUT.values():
        hf_dir = layout["hf_dir"]
        _copy_tree(staging_root / hf_dir, quant_root / hf_dir)

    _remove_path(staging_root)
    get_logger().info("Wrote Qwen-Image-2.1 HuggingFace quantized tree to %s", quant_root)


def _map_component(expert_name: str, source_root: Path, quant_root: Path, staging_root: Path) -> None:
    layout = COMPONENT_LAYOUT[expert_name]
    source_dir = source_root / layout["hf_dir"]
    quant_dir = _resolve_quant_dir(quant_root, expert_name)
    if not source_dir.is_dir():
        raise InvalidModelError(
            f"Source HuggingFace directory missing: {source_dir}",
            action="Pass the original Qwen-Image-2.1 root as --model_path.",
        )
    out_dir = staging_root / layout["hf_dir"]
    source_keys = _replace_weights_preserving_layout(source_dir, quant_dir, out_dir, layout)
    _write_quant_description(quant_dir, out_dir, source_dir, layout, source_keys)


def _resolve_quant_dir(quant_root: Path, expert_name: str) -> Path:
    expert_dir = quant_root / expert_name
    if (expert_dir / ASCENDV1_INDEX_NAME).is_file() or (expert_dir / ASCENDV1_WEIGHTS_NAME).is_file():
        return expert_dir
    raise InvalidModelError(
        f"AscendV1 quantized weights not found for expert {expert_name!r} under {quant_root}",
        action="Run the Qwen-Image-2.1 bundle practice so each expert saves AscendV1 artifacts.",
    )


def _index_quant_tensors(quant_dir: Path) -> dict[str, tuple[Path, str]]:
    """Map each AscendV1 key to its file and original name without loading tensor data."""
    index_path = quant_dir / ASCENDV1_INDEX_NAME
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(set(weight_map.values()))
    elif (quant_dir / ASCENDV1_WEIGHTS_NAME).is_file():
        shards = [ASCENDV1_WEIGHTS_NAME]
    else:
        raise InvalidModelError(
            f"Neither {ASCENDV1_INDEX_NAME} nor {ASCENDV1_WEIGHTS_NAME} found in {quant_dir}",
            action="Check the expert save directory after AscendV1 export.",
        )

    locations = {}
    for shard in shards:
        path = quant_dir / shard
        with safe_open(path, framework="pt") as handle:
            for key in handle.keys():
                locations[key] = (path, key)
    return locations


def align_quant_tensors(quant_tensors: dict, source_keys: set[str]) -> dict:
    """Align tensor or location keys with the HuggingFace checkpoint, preserving their values."""
    aligned: dict = {}
    for key, value in quant_tensors.items():
        aligned_key = _align_key(key, source_keys)
        if aligned_key in aligned:
            raise InvalidModelError(
                f"Quantized key collision after HuggingFace alignment: {key} -> {aligned_key}",
                action="Check whether quantized names already mix prefixed and unprefixed keys.",
            )
        aligned[aligned_key] = value
    return aligned


def _align_key(key: str, source_keys: set[str]) -> str:
    if key in source_keys:
        return key
    primary_key, sidecar_tail = _split_sidecar_key(key)
    if sidecar_tail is not None:
        aligned_base = _align_sidecar_base(primary_key, source_keys)
        return f"{aligned_base}{sidecar_tail}"
    return _align_primary_key(key, source_keys)


def _align_primary_key(key: str, source_keys: set[str]) -> str:
    if key in source_keys:
        return key
    if key.startswith("model.") and key[len("model.") :] in source_keys:
        return key[len("model.") :]
    prefixed = f"model.{key}"
    if prefixed in source_keys:
        return prefixed
    return key


def _split_sidecar_key(key: str) -> tuple[str, str | None]:
    """Return the primary tensor name and the sidecar tail, if any.

    AscendV1 stores scales as ``<weight_key>_scale``, so ``foo.weight_scale``
    belongs to ``foo.weight`` rather than ``foo``.
    """
    if key.endswith(".weight_dual_scale"):
        return key[: -len("_dual_scale")], "_dual_scale"
    if key.endswith(".weight_scale"):
        return key[: -len("_scale")], "_scale"
    if key.endswith(".weight_offset"):
        return key[: -len("_offset")], "_offset"
    for suffix in (".input_scale", ".input_offset", ".deq_scale", ".quant_bias"):
        if key.endswith(suffix):
            return key[: -len(suffix)], suffix
    return key, None


def _align_sidecar_base(base: str, source_keys: set[str]) -> str:
    aligned = _align_primary_key(base, source_keys)
    if aligned != base or aligned in source_keys:
        return aligned
    if any(key == base or key.startswith(f"{base}.") for key in source_keys):
        return base
    if base.startswith("model."):
        stripped = base[len("model.") :]
        if any(key == stripped or key.startswith(f"{stripped}.") for key in source_keys):
            return stripped
    prefixed = f"model.{base}"
    if any(key == prefixed or key.startswith(f"{prefixed}.") for key in source_keys):
        return prefixed
    return base


@contextmanager
def _open_source_weights(source_dir: Path, layout: dict):
    """Keep a single-file checkpoint open for both key discovery and backfilling."""
    index_path = source_dir / layout["index_name"]
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        yield index.get("weight_map") or {}, index, None
        return
    weight_path = source_dir / layout["weight_name"]
    if not weight_path.is_file():
        raise InvalidModelError(
            f"HuggingFace weights missing under {source_dir}",
            action=f"Expected {layout['index_name']} or {layout['weight_name']}.",
        )
    with safe_open(weight_path, framework="pt") as handle:
        weight_map = {key: layout["weight_name"] for key in handle.keys()}
        yield weight_map, None, handle


def _plan_output_weights(source_weight_map: dict[str, str], quant_locations: dict, source_dir: Path) -> dict[str, str]:
    """Place scales alongside their weights and assign unmatched sidecars before writing."""
    if not source_weight_map:
        raise InvalidModelError(
            f"Empty HuggingFace weight map under {source_dir}",
            action="Check the source checkpoint and its weight index.",
        )
    output_weight_map = source_weight_map.copy()
    first_shard = min(source_weight_map.values())
    extra_primary = []
    for key in quant_locations:
        if key in source_weight_map:
            continue
        base, suffix = _split_sidecar_key(key)
        if suffix is None:
            extra_primary.append(key)
        else:
            output_weight_map[key] = source_weight_map.get(base, first_shard)
    if extra_primary:
        get_logger().warning(
            "Quantized keys not present in HuggingFace source %s: %s",
            source_dir,
            sorted(extra_primary)[:20],
        )
    return output_weight_map


def _write_output_shard(
    output_path: Path,
    shard_keys: list[str],
    quant_locations: dict[str, tuple[Path, str]],
    source_path: Path,
    single_file,
) -> int:
    """Read and save one HF shard. Only its byte count survives this call."""
    by_file = defaultdict(list)
    missing_keys = []
    for key in shard_keys:
        if key in quant_locations:
            path, original_key = quant_locations[key]
            by_file[path].append((key, original_key))
        else:
            missing_keys.append(key)

    tensors = {}
    for path, entries in by_file.items():
        with safe_open(path, framework="pt") as handle:
            for key, original_key in entries:
                tensors[key] = handle.get_tensor(original_key)
    if missing_keys:
        source = nullcontext(single_file) if single_file is not None else safe_open(source_path, framework="pt")
        with source as handle:
            for key in missing_keys:
                tensors[key] = handle.get_tensor(key)

    save_file(tensors, output_path)
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())


def _replace_weights_preserving_layout(source_dir: Path, quant_dir: Path, out_dir: Path, layout: dict) -> set[str]:
    _clear_directory(out_dir)
    for path in source_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix == ".safetensors" or path.name == layout["index_name"]:
            continue
        relative_path = path.relative_to(source_dir)
        _copy_path(path, out_dir / relative_path)

    with _open_source_weights(source_dir, layout) as (source_weight_map, source_index, single_file):
        source_keys = set(source_weight_map)
        quant_locations = align_quant_tensors(_index_quant_tensors(quant_dir), source_keys)
        output_weight_map = _plan_output_weights(source_weight_map, quant_locations, source_dir)
        keys_by_shard = defaultdict(list)
        for key, shard in output_weight_map.items():
            keys_by_shard[shard].append(key)

        output_total_size = 0
        for shard, keys in sorted(keys_by_shard.items()):
            output_total_size += _write_output_shard(
                out_dir / shard, keys, quant_locations, source_dir / shard, single_file
            )

    missing_primary = source_keys - quant_locations.keys()
    if missing_primary:
        get_logger().info(
            "Backfilled %d unquantized HuggingFace keys for %s",
            len(missing_primary),
            source_dir.name,
        )

    if source_index is not None:
        output_metadata = dict(source_index.get("metadata") or {})
        output_metadata["total_size"] = output_total_size
        (out_dir / layout["index_name"]).write_text(
            json.dumps({"metadata": output_metadata, "weight_map": output_weight_map}, indent=2),
            encoding="utf-8",
        )

    return source_keys


def _write_quant_description(
    quant_dir: Path, out_dir: Path, source_dir: Path, layout: dict, source_keys: set[str]
) -> None:
    desc_path = quant_dir / QUANT_DESC_NAME
    description = {}
    if desc_path.is_file():
        description = json.loads(desc_path.read_text(encoding="utf-8"))

    native_desc = {}
    for key, value in description.items():
        if key in _DESC_META_KEYS or key.startswith("fa_layer_states/"):
            native_desc[key] = value
            continue
        native_desc[_align_key(key, source_keys)] = value

    output_keys = set()
    index_path = out_dir / layout["index_name"]
    if index_path.is_file():
        output_keys = set(json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") or {})
    else:
        weight_name = layout["weight_name"]
        if (out_dir / weight_name).is_file():
            with safe_open(out_dir / weight_name, framework="pt") as handle:
                output_keys = set(handle.keys())

    for key in sorted(output_keys):
        native_desc.setdefault(key, "FLOAT")
    (out_dir / QUANT_DESC_NAME).write_text(json.dumps(native_desc, indent=2), encoding="utf-8")

    missing = sorted(source_keys - output_keys)
    if missing:
        raise InvalidModelError(
            f"HuggingFace mapping lost source keys under {source_dir}: {missing[:20]}",
            action="Check quantized expert outputs and source checkpoint keys.",
        )


def _clone_tree(source_root: Path, target_root: Path) -> None:
    staged_dirs = {layout["hf_dir"] for layout in COMPONENT_LAYOUT.values()}
    for source_dir, dir_names, file_names in os.walk(source_root, topdown=True):
        source_dir = Path(source_dir)
        if source_dir == source_root:
            # Prune only the top-level components that will be copied from staging.
            dir_names[:] = [name for name in dir_names if name not in staged_dirs]
        relative_dir = source_dir.relative_to(source_root)
        target_dir = target_root / relative_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for dir_name in dir_names:
            (target_dir / dir_name).mkdir(exist_ok=True)
        for file_name in file_names:
            _copy_path(source_dir / file_name, target_dir / file_name)


def _copy_tree(source_dir: Path, target_dir: Path) -> None:
    _clear_directory(target_dir)
    shutil.copytree(source_dir, target_dir, dirs_exist_ok=True, copy_function=_copy_path)


def _copy_path(source: Path, target: Path) -> None:
    source = Path(source)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    shutil.copy2(source, target)


def _clear_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
