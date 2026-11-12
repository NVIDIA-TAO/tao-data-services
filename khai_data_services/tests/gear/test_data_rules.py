# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``iteration_settings`` decision: each DEFT iteration's mining params and epochs — carried over
from the harness's test_cv_iteration_settings unchanged, plus this package's own contracts."""

import ast
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from khai.core.cv.defaults import load
from khai.core.cv.workflows.steps import steps as catalog_steps
from khai.core.validation import validate_json

from khai.harness.cv.errors import DecisionRequired
from khai.harness.cv.runner.compose import default_registry
from khai.harness.cv.runner.mining import hybrid_params

from khai_data_services import gear
from khai_data_services.gear.decisions import ITERATION_SETTINGS, IterationSettings


SPACE = "space.v1"


POLICY = {"embedding_space": SPACE, "top_k": 5, "max_samples": 100, "similarity_threshold": 0.0}


REPORT = {
    "sample_count": 10,
    "failures": [
        {"kind": "hard", "affected_count": 3},
        {"kind": "soft", "affected_count": 1},
    ],
}


def request(**changes):
    """A settings request of iteration 2 of 3 that asks, from the workflow's policy and 5 epochs."""
    return {
        "schema_version": 1,
        "round": 2,
        "rounds": 3,
        "configuration": dict(POLICY),
        "epochs": 5,
        "previous": None,
        "evidence": {
            "report": REPORT,
            "evaluation": {"metrics": {"retrieval_map": 0.4}},
            "accepted": {"metrics": {"retrieval_map": 0.36}},
            "kept": [True],
            "selected": 90,
        },
        "ask": True,
        **changes,
    }


def invoke(settings_request, decision=None):
    return IterationSettings().invoke_with_context(settings_request, SimpleNamespace(decision=decision))


class IterationSettingsTests(unittest.TestCase):
    def test_without_asking_the_previous_else_the_workflow_settings_are_kept(self):
        result = invoke(request(ask=False))
        self.assertEqual(result, {"schema_version": 1, "configuration": POLICY, "epochs": 5})
        previous = {"schema_version": 1, "configuration": {**POLICY, "top_k": 9}, "epochs": 2}
        result = invoke(request(ask=False, previous=previous))
        self.assertEqual(result["configuration"]["top_k"], 9)
        self.assertEqual(result["epochs"], 2)

    def test_asking_parks_with_a_valid_recommendation_and_the_evidence(self):
        with self.assertRaises(DecisionRequired) as raised:
            invoke(request())
        ask = raised.exception.ask
        self.assertEqual(ask.point, ITERATION_SETTINGS)
        validate_json(ask.recommendation, ask.answer_schema)
        self.assertEqual(
            ask.recommendation,
            {
                "schema_version": 1,
                "mining": {"top_k": 5, "max_samples": 100, "similarity_threshold": 0.0},
                "epochs": 5,
            },
        )
        self.assertEqual(ask.context["latest_metrics"], {"retrieval_map": 0.4})
        self.assertEqual(ask.context["accepted_metrics"], {"retrieval_map": 0.36})
        self.assertEqual((ask.context["last_mined"], ask.context["kept"]), (90, [True]))
        self.assertEqual(ask.context["failures"], 2)
        self.assertEqual(ask.context["gap_shares"][0], {"kind": "hard", "share": 0.75})
        self.assertNotIn("report", ask.context)  # never the per-sample evidence

    def test_the_answer_cannot_change_the_pinned_space_or_go_outside_the_contract(self):
        with self.assertRaises(DecisionRequired) as raised:
            invoke(request())
        schema = raised.exception.ask.answer_schema
        good = {
            "schema_version": 1,
            "mining": {"top_k": 3, "max_samples": 50, "similarity_threshold": 0.2},
            "epochs": 2,
        }
        for wrong in (
            {**good, "mining": {**good["mining"], "embedding_space": "other"}},
            {**good, "mining": {**good["mining"], "top_k": 0}},
            {**good, "epochs": 0},
            {**good, "method": "hybrid_mining"},
            {"schema_version": 1, "mining": good["mining"]},  # epochs left out
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                validate_json(wrong, schema)

    def test_the_answer_sets_the_iteration_and_keeps_the_space(self):
        answer = {
            "schema_version": 1,
            "mining": {"top_k": 3, "max_samples": 50, "similarity_threshold": 0.2},
            "epochs": 2,
            "rationale": "few failures left",
        }
        result = invoke(request(), answer)
        self.assertEqual(result["configuration"], {**answer["mining"], "embedding_space": SPACE})
        self.assertEqual((result["epochs"], result["rationale"]), (2, "few failures left"))

    def test_a_model_without_an_epoch_count_decides_only_mining(self):
        no_epochs = request()
        del no_epochs["epochs"]
        with self.assertRaises(DecisionRequired) as raised:
            invoke(no_epochs)
        self.assertNotIn("epochs", raised.exception.ask.answer_schema["properties"])
        self.assertNotIn("epochs", invoke({**no_epochs, "ask": False}))

    def test_the_registered_component_checks_its_request_for_either_method(self):
        info = default_registry().describe(IterationSettings.descriptor.id)
        hybrid = HybridIterationSettingsTests.hybrid_request()
        for settings_request in (request(), hybrid):
            validate_json(settings_request, info["input_schema"])
            validate_json(invoke({**settings_request, "ask": False}), info["output_schema"])
        with self.assertRaises(ValueError):
            validate_json({**request(), "round": 0}, info["input_schema"])




class HybridIterationSettingsTests(unittest.TestCase):
    """With the site's ``hybrid_mining``, an iteration chooses khai's ``HybridMiningParams`` (the
    compute ``chunk_size`` stays as the site set it)."""

    @staticmethod
    def hybrid_request():
        params = hybrid_params(load(), {"top_k": 5, "max_samples": 50}, prompts=False)
        return request(method="hybrid_mining", configuration=params)

    def setUp(self):
        self.request = self.hybrid_request()
        self.params = self.request["configuration"]

    def test_the_site_params_take_the_plans_budget_and_explore_only_with_a_prompt_bank(self):
        self.assertEqual((self.params["max_samples"], self.params["neighbors_per_query"]), (50, 5))
        self.assertEqual(self.params["exploration_fraction"], 0.0)
        explored = hybrid_params(load(), {"max_samples": 50}, prompts=True)
        self.assertEqual(explored["exploration_fraction"], 0.3)  # khai's default

    def test_the_agent_chooses_text_scale_similarities_within_the_contract(self):
        with self.assertRaises(DecisionRequired) as raised:
            invoke(self.request)
        ask = raised.exception.ask
        self.assertEqual(ask.context["method"], "hybrid_mining")
        self.assertNotIn("chunk_size", ask.recommendation["mining"])
        validate_json(ask.recommendation, ask.answer_schema)
        mining = {
            **ask.recommendation["mining"],
            "min_similarity": 0.18,
            "hard_min_similarity": 0.0,
            "similarity_step": 0.02,
        }
        answer = {"schema_version": 1, "mining": mining, "epochs": 1}
        validate_json(answer, ask.answer_schema)
        result = invoke(self.request, answer)
        self.assertEqual(result["configuration"], {**mining, "chunk_size": self.params["chunk_size"]})
        for wrong in (
            {**mining, "chunk_size": 8},  # pinned
            {**mining, "top_k": 3},  # a neighbour selector's param
            {**mining, "exploration_fraction": 1.5},
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                validate_json({**answer, "mining": wrong}, ask.answer_schema)
        inconsistent = {**answer, "mining": {**mining, "hard_min_similarity": 0.5}}
        with self.assertRaisesRegex(ValueError, "similarities"):
            invoke(self.request, inconsistent)


class PackageTests(unittest.TestCase):
    def test_the_package_exports_the_gear_tables(self):
        for name in ("GEAR", "STEPS", "PREPARE", "DEFAULTS", "register"):
            assert getattr(gear, name, None) is not None, name
        assert {"analyze", "check_pool", "route", "mine", "check", "augment", "generate",
                "auto_label", "verify"} == set(gear.STEPS)
        assert set(gear.PREPARE) == {"mine"}

    def test_every_step_type_is_in_the_data_gear_catalog(self):
        catalog = {name for name, step in catalog_steps().items() if step.gear == "data_gear"}
        assert set(gear.STEPS) <= catalog


def test_the_package_imports_only_allowed_harness_modules():
    """The gear imports the harness only through the allowed runner/document modules, and never
    the op runtime (``khai.op`` — lint-imports cannot name a subpackage of the external ``khai``
    distribution, so this AST check covers that boundary)."""
    ALLOWED = ("khai.harness.cv.documents", "khai.harness.cv.errors", "khai.harness.cv.registries.packaged",
               "khai.harness.cv.runner.engine", "khai.harness.cv.runner.gears.common",
               "khai.harness.cv.runner.mining")
    for source in Path(gear.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(source.read_text())):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                if name == "khai.op" or name.startswith("khai.op."):
                    raise AssertionError(f"{source.name}: {name}")
                if name.startswith("khai.harness"):
                    assert any(name == a or name.startswith(a + ".") for a in ALLOWED), f"{source.name}: {name}"


def test_importing_the_gear_package_first_never_cycles():
    code = ("import khai_data_services.gear\n"
            "from khai.harness.cv.runner import gears\n"
            "assert any(p.__name__ == 'khai_data_services.gear' for p in gears.packages())\n")
    subprocess.run([sys.executable, "-c", code], check=True)
