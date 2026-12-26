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

Python 3.8 最低支持版本的兼容性守卫：

  * 语法必须能被 3.8 解析（``ast.parse(..., feature_version=(3, 8))``）；
  * 注解里的 PEP 604（``int | None``）与 PEP 585（``tuple[...]`` / ``dict[...]``）
    在 3.8/3.9 下会在函数定义时求值并抛 ``TypeError``，因此要么模块显式带
    ``from __future__ import annotations``（延迟注解），要么只能用 ``typing`` 里的
    ``Optional`` / ``Tuple`` 等写法；
  * 子进程导入 ``msmodelslim.core.quantization_algorithm`` 必须不报错
    （该包在 ``__init__`` 里无条件导入 vptq）。
"""

import ast
import pathlib
import subprocess
import sys

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[5]
VPTQ_DIR = _REPO_ROOT / "msmodelslim" / "core" / "quantization_algorithm" / "vptq"
W2A8_IR = _REPO_ROOT / "msmodelslim" / "core" / "quantization_schema" / "w2a8_vptq.py"

_PEP585_BUILTINS = ("list", "dict", "tuple", "set", "frozenset", "type")
# 3.8 不支持下标的常见标准库泛型（可作为函数参数注解，但不能出现在导入期求值的模块/类变量注解里）
_PY39_NON_SUBSCRIPTABLE = ("ContextVar", "asyncio.Task")


def _modules():
    return sorted(VPTQ_DIR.glob("*.py")) + [W2A8_IR]


def _has_future_annotations(tree: ast.Module) -> bool:
    return any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body[:8]
    )


def _annotation_nodes(tree: ast.Module):
    for node in ast.walk(tree):
        annotations = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            for arg in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
                if arg.annotation is not None:
                    annotations.append(arg.annotation)
            if args.vararg is not None and args.vararg.annotation is not None:
                annotations.append(args.vararg.annotation)
            if args.kwarg is not None and args.kwarg.annotation is not None:
                annotations.append(args.kwarg.annotation)
            if node.returns is not None:
                annotations.append(node.returns)
        elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
            annotations.append(node.annotation)
        yield from annotations


def _runtime_unsafe_annotations(tree: ast.Module):
    unsafe = []
    for annotation in _annotation_nodes(tree):
        for sub in ast.walk(annotation):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                unsafe.append("PEP 604 (|)")
            elif (
                isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id in _PEP585_BUILTINS
            ):
                unsafe.append(f"PEP 585 ({sub.value.id}[])")
    return sorted(set(unsafe))


@pytest.mark.parametrize("path", _modules(), ids=lambda p: p.name)
def test_vptq_source_parses_with_py38_grammar(path):
    ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 8))


def _import_time_unsafe_annotations(tree: ast.Module):
    """模块/类变量注解在 3.8 导入期就会求值，禁止用 3.9+ 才可下标的类型。"""
    unsafe = []
    for node in tree.body:
        targets = []
        if isinstance(node, ast.AnnAssign) and node.annotation is not None:
            targets.append(node.annotation)
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, ast.AnnAssign) and child.annotation is not None:
                    targets.append(child.annotation)
        for ann in targets:
            for sub in ast.walk(ann):
                if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                    if sub.value.id in _PY39_NON_SUBSCRIPTABLE or sub.value.id in _PEP585_BUILTINS:
                        unsafe.append(f"{sub.value.id}[] (module/class annotation)")
    return sorted(set(unsafe))


@pytest.mark.parametrize("path", _modules(), ids=lambda p: p.name)
def test_vptq_annotations_are_py38_safe(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    unsafe = _runtime_unsafe_annotations(tree)
    if not _has_future_annotations(tree):
        assert not unsafe, (
            f"{path.name} 未启用 from __future__ import annotations，且存在 3.8/3.9 运行期不安全的注解: {unsafe}"
        )
    # 模块/类变量注解即使有 future import 也会在 3.8 求值
    import_unsafe = _import_time_unsafe_annotations(tree)
    assert not import_unsafe, f"{path.name} 模块/类变量注解在 3.8 导入期不安全: {import_unsafe}"


def test_quantization_algorithm_package_imports_on_supported_python():
    """最低支持版本（3.8）的进程导入入口：quantization_algorithm 会无条件导入 vptq。"""
    code = (
        "import sys; "
        "assert sys.version_info >= (3, 8), sys.version_info; "
        "import msmodelslim.core.quantization_algorithm; "
        "import msmodelslim.core.quantization_schema.w2a8_vptq; "
        "from msmodelslim.core.quantization_algorithm.vptq.pack import unpack_vptq_2bit"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"import failed: {result.stderr}"
