# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ops package never imports the harness, and of the gear's own rules (``khai_data_services.gear``)
only the plug-in imports ``khai_data_services.gear.decisions``, to register them
(``Registries.decisions``): no other ops module reads a rule.
lint-imports cannot name ``khai.harness`` — a subpackage of the external ``khai`` distribution — so
this AST check covers that boundary."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = ("khai_data_services.gear", "khai.harness")
# the data container is torch-free: no ops module imports the model libraries, lazily or not
FORBIDDEN_LIBRARIES = ("torch", "pytorch_lightning", "transformers", "onnx", "tensorrt")
# the one ops module that may import the gear, and what of it
ALLOWED = {"ops/plugin.py": "khai_data_services.gear.decisions"}


def _imports(source):
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


def test_ops_never_imports_the_gear_or_the_harness():
    offenders = []
    for source in (ROOT / "ops").rglob("*.py"):
        for name in _imports(source):
            if name == ALLOWED.get(source.relative_to(ROOT).as_posix()):
                continue
            for forbidden in FORBIDDEN + FORBIDDEN_LIBRARIES:
                if name == forbidden or name.startswith(forbidden + "."):
                    offenders.append(f"{source.relative_to(ROOT)}: {name}")
    assert offenders == []


PACK_COMPONENTS = ("evaluator", "data_enhancer", "embedder", "inferencer", "trainer", "exporter")


def test_ops_never_reads_a_model_packs_component():
    """The data ops read files, not a bound pack: no attribute access names a pack component, and the only
    ``.gap_analyzer`` read is the task registry's analyzer class (``Task.gap_analyzer``, in ``analysis.py``)."""
    components, analyzers = [], set()
    for source in (ROOT / "ops").rglob("*.py"):
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.Attribute) and node.attr in PACK_COMPONENTS:
                components.append(f"{source.relative_to(ROOT)}:{node.lineno}: .{node.attr}")
            if isinstance(node, ast.Attribute) and node.attr == "gap_analyzer":
                analyzers.add(source.relative_to(ROOT).as_posix())
    assert components == []
    assert analyzers == {"ops/analysis.py"}
