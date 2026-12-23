# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``routing`` decision (``gear/decisions/routing``) as a pure rule — the cases of tao-khai's
routing tests (``test_cv_runner_policies``, ``test_cv_runner_model_gear``), with the enhancers
the route step configures in the input and the answer in the call. Which tasks an enhancer serves
is not checked by the router (the engine's registration and the selecting Job own that)."""

import json
import unittest
from copy import deepcopy
from pathlib import Path

from khai.core.errors import KhaiError
from khai.core.validation import validate_json
from khai.op.decisions import DecisionCall
from khai_data_services.gear.decisions.routing import (
    INPUT_SCHEMA,
    OUTPUT_SCHEMA,
    PATHS,
    check_routes,
    decide_routing,
    default_routes,
    gap_shares,
    route_failures,
)

FIXTURES = Path(__file__).parent / "fixtures"
NEIGHBORS = {"id": "select.annotated.embedding-neighbors", "version": "1.0.0"}


def recorded_referring_analysis():
    """The failure report the Mask Grounding DINO analyzer answers for five referring expressions
    (recorded from the analyzer; the same fixture tao-khai's routing tests read)."""
    return json.loads((FIXTURES / "referring_analysis.json").read_text())


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.report = recorded_referring_analysis()
        self.enhancers = [NEIGHBORS, {"id": "test.select", "version": "1.0.0"}]

    def test_explicit_rules_propose_only_listed_enhancers(self):
        rule = {"component_id": "test.select", "version": "1.0.0", "configuration": {"max_samples": 10}}
        rules = {f["kind"]: rule for f in self.report["failures"]}
        result = route_failures(self.report, rules, self.enhancers)
        self.assertEqual(result["status"], "proposed")
        self.assertEqual(result, route_failures(self.report, rules, self.enhancers))
        self.assertEqual(json.loads(json.dumps(result)), result)   # plain JSON, no vocabulary members
        self.assertEqual(route_failures(self.report, {}, self.enhancers)["status"], "needs_review")
        empty = {**deepcopy(self.report), "failures": []}
        self.assertEqual(route_failures(empty, {}, self.enhancers)["status"], "no_action")
        for invalid in [
            {**rule, "version": "missing"},
            {**rule, "component_id": "analyze.mask-grounding-dino.referring"},   # not a listed enhancer
        ]:
            with self.assertRaises(ValueError):
                route_failures(self.report, {"referring.low_mask_iou": invalid}, self.enhancers)

    def test_the_listed_enhancers_carry_no_task_profiles(self):
        """Which tasks an enhancer serves is not the router's to check: the list is the one
        enhancer the route layout configures, by id and version."""
        listed = INPUT_SCHEMA["properties"]["enhancers"]["items"]
        self.assertEqual(sorted(listed["properties"]), ["id", "version"])
        other_task = {**deepcopy(self.report), "task_profile": "depth.metric.v1"}
        rule = {"component_id": "test.select", "version": "1.0.0", "configuration": {}}
        routed = route_failures(other_task, {self.report["failures"][0]["kind"]: rule}, self.enhancers)
        self.assertEqual(routed["task_profile"], "depth.metric.v1")

    def test_benchmark_context_and_inconsistent_support_are_rejected(self):
        for mutation in [
            lambda r: r.pop("context"),
            lambda r: r["context"].update(dataset_role="benchmark"),
            lambda r: r["failures"][0].update(affected_count=20),
            lambda r: r["failures"].append(deepcopy(r["failures"][0])),
            lambda r: r["failures"][0]["sample_ids"].append("another-sample"),
        ]:
            bad = deepcopy(self.report)
            mutation(bad)
            with self.assertRaises(ValueError):
                route_failures(bad, {}, self.enhancers)

    def test_a_failure_may_list_a_sample_of_its_affected_ids(self):
        sampled = deepcopy(self.report)
        failure = sampled["failures"][0]
        failure.update(affected_count=failure["support"], affected_fraction=1.0)
        self.assertLess(len(failure["sample_ids"]), failure["affected_count"])
        result = route_failures(sampled, {}, self.enhancers)
        self.assertEqual(result["decisions"][0]["query_sample_ids"], failure["sample_ids"])

    def test_failures_of_other_kinds_are_left_out_not_reviewed(self):
        """``only_kinds``: failures of other kinds get no decision, so nothing reviews or mines
        them; the report digest stays the whole report's."""
        only = "referring.low_mask_iou"
        rule = {"component_id": "test.select", "version": "1.0.0", "configuration": {}}
        result = route_failures(self.report, {only: rule}, self.enhancers, [only])

        chosen = {failure["id"] for failure in self.report["failures"] if failure["kind"] == only}
        self.assertEqual(result["status"], "proposed")
        self.assertEqual({d["failure_id"] for d in result["decisions"]}, chosen)
        self.assertTrue(all(d["disposition"] == "propose" for d in result["decisions"]))
        self.assertEqual(
            result["report_digest"], route_failures(self.report, {}, self.enhancers)["report_digest"]
        )
        # without only_kinds the same rules leave the other kinds for review
        unfiltered = route_failures(self.report, {only: rule}, self.enhancers)
        self.assertEqual(unfiltered["status"], "needs_review")

    def test_no_failure_of_the_named_kinds_routes_nothing(self):
        only = "referring.low_mask_iou"
        report = deepcopy(self.report)
        report["failures"] = [f for f in report["failures"] if f["kind"] != only]
        result = route_failures(report, {}, self.enhancers, [only])
        self.assertEqual((result["status"], result["decisions"]), ("no_action", []))


class RoutingDecisionTests(unittest.TestCase):
    """The router asks a ``routing`` decision for the reported kinds and routes them with the
    answer down the path the answer names."""

    def setUp(self):
        self.report = recorded_referring_analysis()
        self.kinds = sorted({failure["kind"] for failure in self.report["failures"]})
        self.mining = {
            "component_id": NEIGHBORS["id"],
            "version": "1.0.0",
            "configuration": {"top_k": 2, "max_samples": 1, "similarity_threshold": 0.9},
        }
        self.request = {
            "report": self.report,
            "rules": {},
            "paths": {"mine": self.mining},
            "enhancers": [NEIGHBORS],
        }

    def ask(self, request=None):
        return decide_routing(DecisionCall(request or self.request, None, ask=True))["pending"]

    def test_an_unrouted_kind_parks_a_routing_decision_whose_default_is_an_answer(self):
        ask = self.ask()
        self.assertEqual(ask["point"], "routing")
        self.assertIn(self.kinds[0], ask["question"])
        validate_json(ask["recommendation"], ask["answer_schema"])
        self.assertEqual(ask["recommendation"]["routes"], {kind: "mine" for kind in self.kinds})
        self.assertEqual(ask["context"]["gaps"], gap_shares(self.report))
        for wrong in (
            {"schema_version": 1, "routes": {kind: "generate" for kind in self.kinds}},  # not configured
            {"schema_version": 1, "routes": {}},  # a kind left out
            {"schema_version": 1, "routes": {**ask["recommendation"]["routes"], "other": "mine"}},
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                validate_json(wrong, ask["answer_schema"])
            with self.subTest(refused=wrong), self.assertRaises(KhaiError):
                decide_routing(DecisionCall(self.request, wrong, ask=True))

    def test_the_answer_routes_each_kind_down_its_path(self):
        answer = self.ask()["recommendation"]
        for ask in (True, False):   # the resumed Job carries the answer whether or not it asks
            answered = decide_routing(DecisionCall(self.request, answer, ask))
            result = answered["decision"]
            self.assertEqual(result["status"], "proposed")
            self.assertEqual(
                {d["component"]["component_id"] for d in result["decisions"]}, {self.mining["component_id"]}
            )
            self.assertEqual(answered["reason"], "routed as answered")
            validate_json(result, OUTPUT_SCHEMA)

    def test_the_input_schema_takes_the_request_with_the_listed_enhancers(self):
        validate_json(self.request, INPUT_SCHEMA)
        without = {key: value for key, value in self.request.items() if key != "enhancers"}
        for wrong in (without, {**self.request, "ask": True}, {**self.request, "enhancers": [{"id": "x"}]}):
            with self.subTest(wrong=sorted(wrong)), self.assertRaises(ValueError):
                validate_json(wrong, INPUT_SCHEMA)

    def test_an_asking_router_parks_even_when_every_kind_has_a_rule(self):
        routed = {**self.request, "rules": {kind: self.mining for kind in self.kinds}}
        self.assertEqual(self.ask(routed)["recommendation"]["routes"], {kind: "mine" for kind in self.kinds})

    def test_routed_kinds_need_no_decision_and_no_path_means_no_default(self):
        routed = {**self.request, "rules": {kind: self.mining for kind in self.kinds}}
        result = decide_routing(DecisionCall(routed, None, ask=False))
        self.assertEqual(result["decision"]["status"], "proposed")
        self.assertEqual(result["reason"], "routed by the workflow's rules")
        with self.assertRaisesRegex(ValueError, "needs a path"):
            self.ask({**self.request, "paths": {}})

    def test_without_asking_an_unrouted_kind_ends_in_review_not_in_the_recommendation(self):
        result = decide_routing(DecisionCall(self.request, None, ask=False))["decision"]
        self.assertEqual(result["status"], "needs_review")
        self.assertTrue(all(decision["component"] is None for decision in result["decisions"]))

    def test_only_kinds_leaves_the_other_kinds_out_and_asks_only_about_the_chosen(self):
        """With ``only_kinds`` the routing covers only failures of those kinds; a kind outside
        them is neither routed nor reviewed, and the decision asks only about the chosen kinds."""
        only = ["referring.low_mask_iou"]
        request = {**self.request, "only_kinds": only, "rules": {only[0]: self.mining}}

        result = decide_routing(DecisionCall(request, None, ask=False))["decision"]
        chosen = {f["id"] for f in self.report["failures"] if f["kind"] == only[0]}
        self.assertEqual(result["status"], "proposed")
        self.assertEqual({d["failure_id"] for d in result["decisions"]}, chosen)

        ask = self.ask(request)
        self.assertEqual(ask["recommendation"]["routes"], {only[0]: "mine"})
        answered = decide_routing(DecisionCall(request, ask["recommendation"], ask=True))
        self.assertEqual(answered["decision"]["status"], "proposed")
        self.assertEqual({d["failure_id"] for d in answered["decision"]["decisions"]}, chosen)

    def test_no_failure_of_the_only_kinds_asks_nothing(self):
        """When no failure of ``only_kinds`` is reported, nothing is asked even when the call may
        ask: the explicit routing answers ``no_action``."""
        only = ["referring.low_mask_iou"]
        report = deepcopy(self.report)
        report["failures"] = [f for f in report["failures"] if f["kind"] != only[0]]
        request = {**self.request, "report": report, "only_kinds": only}

        for ask in (False, True):
            result = decide_routing(DecisionCall(request, None, ask))
            self.assertNotIn("pending", result)
            self.assertEqual((result["decision"]["status"], result["decision"]["decisions"]),
                             ("no_action", []))

    def test_the_input_schema_takes_only_kinds(self):
        only = ["referring.low_mask_iou"]
        validate_json({**self.request, "only_kinds": only}, INPUT_SCHEMA)
        for wrong in ([], ["a", "a"], [""]):
            with self.subTest(only_kinds=wrong), self.assertRaises(ValueError):
                validate_json({**self.request, "only_kinds": wrong}, INPUT_SCHEMA)

    def test_gap_shares_split_the_affected_samples_by_kind(self):
        report = {
            "failures": [
                {"kind": "night_ir", "affected_count": 3},
                {"kind": "occlusion", "affected_count": 1},
                {"kind": "night_ir", "affected_count": 4},
            ]
        }
        self.assertEqual(
            gap_shares(report),
            [{"kind": "night_ir", "share": 7 / 8}, {"kind": "occlusion", "share": 1 / 8}],
        )
        self.assertEqual(gap_shares({"failures": []}), [])

    def test_an_attribute_confusion_is_routed_to_mining(self):
        """``attribute.confusion`` (deterministic_v2's kind) takes the configured mining path like the
        task's other failures."""
        failure = {
            **deepcopy(self.report["failures"][0]),
            "id": "failure_confusion",
            "kind": "attribute.confusion",
        }
        request = {**self.request, "report": {**deepcopy(self.report), "failures": [failure]}}
        ask = self.ask(request)
        self.assertEqual(ask["recommendation"]["routes"], {"attribute.confusion": "mine"})
        answered = decide_routing(DecisionCall(request, ask["recommendation"], ask=True))
        self.assertEqual(answered["decision"]["status"], "proposed")
        self.assertEqual(
            {d["component"]["component_id"] for d in answered["decision"]["decisions"]},
            {self.mining["component_id"]},
        )

    def test_routing_sends_each_kind_down_a_configured_path(self):
        self.assertEqual(list(PATHS), ["mine", "augment", "generate"])
        self.assertEqual(
            default_routes(["missed", "confused"], list(PATHS)), {"missed": "mine", "confused": "mine"}
        )
        self.assertEqual(default_routes(["missed"], [PATHS[1]]), {"missed": "augment"})
        answer = {"schema_version": 1, "routes": {"missed": "augment", "confused": "mine"}}
        self.assertEqual(check_routes(answer, ["missed", "confused"], list(PATHS)), answer["routes"])
        for routes in ({"missed": "generate", "confused": "mine"}, {"missed": "mine"}):
            with self.subTest(routes=routes), self.assertRaises(KhaiError):
                check_routes(
                    {"schema_version": 1, "routes": routes}, ["missed", "confused"], list(PATHS[:2])
                )


if __name__ == "__main__":
    unittest.main()
