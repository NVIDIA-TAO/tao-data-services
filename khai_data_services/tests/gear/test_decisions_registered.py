# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The data gear's decisions as the plug-in registers them: valid JSON Schemas, exactly the points
``gear/gear.yaml`` names and the layouts ``gear/steps.yaml`` names, served by ``decide`` Jobs, and
rules that import the standard library, ``khai.core`` and their own package only."""

import ast
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import yaml
from jsonschema import Draft202012Validator
from khai.core.cv.vocab import Operation
from khai.op import plugins
from khai.op.api import register_gear_decisions
from khai.op.container import describe
from khai.op.decisions import decide
from khai.op.plugins import Registries
from khai_data_services.gear.decisions import DECISIONS
from khai_data_services.ops.plugin import PLUGIN

PACKAGE = Path(__file__).resolve().parents[2]
OWN = "khai_data_services"
GEAR = yaml.safe_load((PACKAGE / "gear" / "gear.yaml").read_text())
POINTS = {"routing": "route.failures", "iteration_settings": "decide.iteration.settings",
          "failure_modes": "decide.failure-modes"}


def registered():
    """The decisions the plug-in registers, by component."""
    tables = Registries()
    register_gear_decisions(tables, DECISIONS)
    return tables.decisions


def _imports(source):
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield "." * node.level + (node.module or "")


class RegisteredDecisionsTests(unittest.TestCase):
    def test_every_registered_decision_has_valid_json_schemas(self):
        for component, decision in registered().items():
            with self.subTest(component=component):
                Draft202012Validator.check_schema(decision.input_schema)
                Draft202012Validator.check_schema(decision.output_schema)
                self.assertEqual(decision.component, component)

    def test_the_plug_in_registers_exactly_the_points_gear_yaml_names(self):
        named = {point: declared["component"] for point, declared in GEAR["decisions"].items()}
        self.assertEqual(named, POINTS)
        asked = {decision.point: component for component, decision in registered().items() if decision.point}
        self.assertEqual(asked, named)
        self.assertTrue(all(declared["summary"] for declared in GEAR["decisions"].values()))

    def test_the_rules_that_never_ask_are_registered_without_a_decision_point(self):
        """The two layouts ``steps.yaml`` names, the rule a ``hybrid_mining`` round starts with
        and the stage result the workflows name."""
        unasked = sorted(component for component, decision in registered().items() if decision.point is None)
        steps = yaml.safe_load((PACKAGE / "gear" / "steps.yaml").read_text())
        layouts = sorted(spec["layout"] for spec in steps.values() if "layout" in spec)
        self.assertEqual(layouts, ["data.mine.layout", "data.route.layout"])
        self.assertEqual(unasked, sorted([*layouts, "data.mine.seeds", "data.result"]))

    def test_the_plug_in_offers_decide_and_describes_each_point(self):
        self.assertIn(Operation.DECIDE, PLUGIN.operations)
        with mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: PLUGIN.name}):
            plugins.reset()
            try:
                document = describe()
            finally:
                plugins.reset()
        self.assertIn("decide", document["operations"])
        described = document["capabilities"]["gears"]["data_gear"]["decisions"]
        self.assertEqual({point: entry["component"] for point, entry in described.items()}, POINTS)
        for entry in described.values():
            self.assertEqual(entry["input_schema"], dict(registered()[entry["component"]].input_schema))

    def test_a_decide_request_runs_the_registered_rule(self):
        request = {"point": "failure_modes", "component": "decide.failure-modes", "ask": False, "answer": None,
                   "input": {"report": {"failures": [
                       {"id": "f1", "kind": "missed", "slice": None, "rank": 1, "sample_ids": ["a"]}]}}}
        result = decide(request, registered())
        self.assertEqual(result["decision"]["failure_modes"][0]["failure_id"], "f1")
        self.assertEqual(set(decide({**request, "ask": True}, registered())), {"pending"})


class DecisionImportRuleTests(unittest.TestCase):
    def test_the_gear_imports_the_standard_library_khai_core_and_its_own_package_only(self):
        allowed = ("khai.core", f"{OWN}.gear", f"{OWN}.contracts")
        offenders = []
        for source in sorted((PACKAGE / "gear").rglob("*.py")):
            for name in _imports(source):
                inside = any(name == prefix or name.startswith(prefix + ".") for prefix in allowed)
                if not inside and name.split(".")[0] not in sys.stdlib_module_names:
                    offenders.append(f"{source.relative_to(PACKAGE)}: {name}")
        self.assertEqual(offenders, [])
        self.assertGreater(len(list((PACKAGE / "gear").rglob("*.py"))), 8)


if __name__ == "__main__":
    unittest.main()
