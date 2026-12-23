# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``iteration_settings`` decision (``gear/decisions/iteration``) as a pure rule: each DEFT
iteration's mining params and epochs — the cases of tao-khai's ``test_cv_gear_data_rules``, with
the method contracts in the input and the answer in the call."""

import json
import unittest
from pathlib import Path

from khai.core.validation import validate_json
from khai.op.decisions import DecisionCall
from khai_data_services.gear.decisions import DECISIONS
from khai_data_services.gear.decisions.iteration import (
    COMPONENT,
    INPUT_SCHEMA,
    OUTPUT_SCHEMA,
    POINT,
    decide_settings,
)
from khai_data_services.gear.mining import configuration_schema, hybrid_params

SPACE = "space.v1"
POLICY = {"embedding_space": SPACE, "top_k": 5, "max_samples": 100, "similarity_threshold": 0.0, "chunk_size": 512}
REPORT = {
    "sample_count": 10,
    "failures": [
        {"kind": "hard", "affected_count": 3},
        {"kind": "soft", "affected_count": 1},
    ],
}
HYBRID_CONTRACT = Path(__file__).parents[1] / "ops" / "fixtures" / "methods" / "mining.hybrid_mining.json"


def described_methods():
    """The data image's described ``mining.hybrid_mining`` contract (the golden fixture of
    ``capabilities.methods``)."""
    return {"mining.hybrid_mining": {"operation": "mine", **json.loads(HYBRID_CONTRACT.read_text())}}


def site_defaults():
    """A hybrid site's defaults as a layout receives them: the method, and the described
    contract's defaults as its resolved params."""
    resolved = {**described_methods()["mining.hybrid_mining"]["defaults"], "neighbors_per_query": 5, "max_samples": 50}
    return {"methods": {"mining": {"default": "hybrid_mining", "hybrid_mining": resolved}}}


def request(**changes):
    """A settings input of iteration 2 of 3, from the workflow's policy and 5 epochs."""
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
        **changes,
    }


def decided(settings_request, answer=None):
    """The decision of a call that does not ask (the policy answerer), or of an answered one."""
    return decide_settings(DecisionCall(settings_request, answer, ask=False))["decision"]


def asked(settings_request):
    """The pending question of a call that asks."""
    return decide_settings(DecisionCall(settings_request, None, ask=True))["pending"]


class IterationSettingsTests(unittest.TestCase):
    def test_without_asking_the_previous_else_the_workflow_settings_are_kept(self):
        result = decided(request())
        self.assertEqual(result, {"schema_version": 1, "configuration": POLICY, "epochs": 5})
        previous = {"schema_version": 1, "configuration": {**POLICY, "top_k": 9}, "epochs": 2}
        result = decided(request(previous=previous))
        self.assertEqual(result["configuration"]["top_k"], 9)
        self.assertEqual(result["epochs"], 2)

    def test_the_reason_says_whose_settings_were_kept(self):
        first = decide_settings(DecisionCall(request(), None, ask=False))
        self.assertEqual(first["reason"], "kept the workflow's settings")
        previous = {"schema_version": 1, "configuration": dict(POLICY), "epochs": 2}
        later = decide_settings(DecisionCall(request(previous=previous), None, ask=False))
        self.assertEqual(later["reason"], "kept the previous iteration's settings")

    def test_asking_parks_with_a_valid_recommendation_and_the_evidence(self):
        ask = asked(request())
        self.assertEqual(ask["point"], POINT)
        self.assertIn("Iteration 2 of 3", ask["question"])
        self.assertIn("how many epochs", ask["question"])
        validate_json(ask["recommendation"], ask["answer_schema"])
        self.assertEqual(
            ask["recommendation"],
            {
                "schema_version": 1,
                "mining": {"top_k": 5, "max_samples": 100, "similarity_threshold": 0.0},
                "epochs": 5,
            },
        )
        context = ask["context"]
        self.assertEqual(context["latest_metrics"], {"retrieval_map": 0.4})
        self.assertEqual(context["accepted_metrics"], {"retrieval_map": 0.36})
        self.assertEqual((context["last_mined"], context["kept"]), (90, [True]))
        self.assertEqual(context["failures"], 2)
        self.assertEqual(context["gap_shares"][0], {"kind": "hard", "share": 0.75})
        self.assertNotIn("report", context)  # never the per-sample evidence

    def test_the_answer_cannot_change_the_pinned_space_or_go_outside_the_contract(self):
        schema = asked(request())["answer_schema"]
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
            with self.subTest(refused=wrong), self.assertRaises(ValueError):
                decided(request(), wrong)  # the rule refuses it too, whoever sends the answer

    def test_the_answer_sets_the_iteration_and_keeps_the_space(self):
        answer = {
            "schema_version": 1,
            "mining": {"top_k": 3, "max_samples": 50, "similarity_threshold": 0.2},
            "epochs": 2,
            "rationale": "few failures left",
        }
        for ask in (True, False):   # an answer settles the decision whether or not the call asks
            answered = decide_settings(DecisionCall(request(), answer, ask))
            result = answered["decision"]
            self.assertEqual(result["configuration"], {**answer["mining"], "embedding_space": SPACE, "chunk_size": 512})
            self.assertEqual((result["epochs"], result["rationale"]), (2, "few failures left"))
            self.assertEqual(answered["reason"], "few failures left")

    def test_a_model_without_an_epoch_count_decides_only_mining(self):
        no_epochs = request()
        del no_epochs["epochs"]
        ask = asked(no_epochs)
        self.assertNotIn("epochs", ask["answer_schema"]["properties"])
        self.assertNotIn("how many epochs", ask["question"])
        self.assertNotIn("epochs", decided(no_epochs))

    def test_the_registered_decision_checks_its_input_for_either_method(self):
        entry = DECISIONS[COMPONENT]
        self.assertEqual((entry["input_schema"], entry["output_schema"]), (INPUT_SCHEMA, OUTPUT_SCHEMA))
        hybrid = HybridIterationSettingsTests.hybrid_request()
        for settings_request in (request(), hybrid, {**hybrid, "methods": None}):
            validate_json(settings_request, INPUT_SCHEMA)
            validate_json(decided(settings_request), OUTPUT_SCHEMA)
        for wrong in ({**request(), "round": 0}, {**request(), "ask": True}):   # ask is the call's
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                validate_json(wrong, INPUT_SCHEMA)


class HybridIterationSettingsTests(unittest.TestCase):
    """With the site's ``hybrid_mining``, an iteration chooses the method's params from the
    described contract the input carries (the compute ``chunk_size`` stays as the site set it)."""

    @staticmethod
    def hybrid_request():
        params = hybrid_params(site_defaults(), {})
        return request(method="hybrid_mining", configuration=params, methods=described_methods())

    def setUp(self):
        self.request = self.hybrid_request()
        self.params = self.request["configuration"]

    def test_the_site_params_take_the_plans_budget_and_explore_only_with_a_prompt_bank(self):
        self.assertEqual((self.params["max_samples"], self.params["neighbors_per_query"]), (50, 5))
        self.assertEqual(self.params["exploration_fraction"], 0.0)
        explored = hybrid_params(site_defaults(), {"scoring": {"prompts": ["a"]}})
        self.assertEqual(
            explored["exploration_fraction"],
            described_methods()["mining.hybrid_mining"]["defaults"]["exploration_fraction"],
        )  # the contract's default

    def test_the_answer_schema_is_the_described_contracts_without_the_pinned_field(self):
        contract = described_methods()["mining.hybrid_mining"]
        mining = asked(self.request)["answer_schema"]["properties"]["mining"]
        self.assertEqual(set(mining["properties"]), set(contract["schema"]["properties"]) - {"chunk_size"})
        self.assertEqual(configuration_schema("hybrid_mining", described_methods()), contract["schema"])
        # without the described contracts in the input: khai.core's own model, the same fields
        fallback = asked({**self.request, "methods": None})["answer_schema"]["properties"]["mining"]
        self.assertEqual(set(fallback["properties"]), set(mining["properties"]))

    def test_the_agent_chooses_text_scale_similarities_within_the_contract(self):
        ask = asked(self.request)
        self.assertEqual(ask["context"]["method"], "hybrid_mining")
        self.assertNotIn("chunk_size", ask["recommendation"]["mining"])
        validate_json(ask["recommendation"], ask["answer_schema"])
        mining = {
            **ask["recommendation"]["mining"],
            "min_similarity": 0.18,
            "hard_min_similarity": 0.0,
            "similarity_step": 0.02,
        }
        answer = {"schema_version": 1, "mining": mining, "epochs": 1}
        validate_json(answer, ask["answer_schema"])
        result = decided(self.request, answer)
        self.assertEqual(result["configuration"], {**mining, "chunk_size": self.params["chunk_size"]})
        for wrong in (
            {**mining, "chunk_size": 8},  # pinned
            {**mining, "top_k": 3},  # a neighbour selector's param
            {**mining, "exploration_fraction": 1.5},
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                validate_json({**answer, "mining": wrong}, ask["answer_schema"])
        inconsistent = {**answer, "mining": {**mining, "hard_min_similarity": 0.5}}
        with self.assertRaisesRegex(ValueError, "similarities"):
            decided(self.request, inconsistent)


if __name__ == "__main__":
    unittest.main()
