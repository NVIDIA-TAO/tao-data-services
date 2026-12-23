# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``failure_modes`` decision (``gear/decisions/failure_modes``) as a pure rule — the case of
tao-khai's ``test_cv_runner_model_gear`` and the decision around it."""

import unittest

from khai.core.errors import KhaiError
from khai.core.validation import validate_json
from khai.op.decisions import DecisionCall
from khai_data_services.gear.decisions.failure_modes import (
    INPUT_SCHEMA,
    OUTPUT_SCHEMA,
    check_answer,
    decide_failure_modes,
    failure_modes,
)

REPORT = {
    "failures": [
        {"id": "f2", "kind": "missed", "slice": None, "rank": 2, "sample_ids": ["c"]},
        {"id": "f1", "kind": "confused", "slice": "small", "rank": 1, "sample_ids": ["a", "b"]},
    ]
}
BAD = {
    "schema_version": 1,
    "failure_modes": [{"failure_id": "f1", "mode": "m", "root_cause": "label_noise", "samples": ["c"]}],
}


class FailureModesTests(unittest.TestCase):
    def test_failure_modes_default_to_the_report_groups_and_answers_stay_inside_it(self):
        answer = failure_modes(REPORT)
        self.assertEqual(
            [(m["failure_id"], m["root_cause"]) for m in answer["failure_modes"]],
            [("f1", "unmapped_failure"), ("f2", "unmapped_failure")],
        )
        self.assertIs(check_answer(REPORT, answer), answer)
        self.assertIsNone(failure_modes({"failures": []}))
        with self.assertRaises(KhaiError):
            check_answer(REPORT, BAD)  # samples of another group

    def test_without_asking_the_decision_is_the_coded_answer(self):
        validate_json({"report": REPORT}, INPUT_SCHEMA)
        result = decide_failure_modes(DecisionCall({"report": REPORT}, None, ask=False))
        self.assertEqual(result, {"decision": failure_modes(REPORT),
                                  "reason": "one mode per gap-report failure group"})
        validate_json(result["decision"], OUTPUT_SCHEMA)

    def test_asking_parks_with_the_coded_answer_as_the_recommendation(self):
        ask = decide_failure_modes(DecisionCall({"report": REPORT}, None, ask=True))["pending"]
        self.assertEqual(ask["point"], "failure_modes")
        self.assertIn("2 failure groups", ask["question"])
        self.assertEqual(ask["recommendation"], failure_modes(REPORT))
        validate_json(ask["recommendation"], ask["answer_schema"])
        self.assertEqual(ask["context"]["groups"][0],
                         {"failure_id": "f1", "kind": "confused", "slice": "small", "samples": 2})

    def test_an_answer_is_kept_inside_the_report(self):
        answer = {**failure_modes(REPORT), "rationale": "small objects are confused"}
        answer["failure_modes"][0]["root_cause"] = "label_noise"
        result = decide_failure_modes(DecisionCall({"report": REPORT}, answer, ask=True))
        self.assertEqual(result, {"decision": answer, "reason": "small objects are confused"})
        with self.assertRaises(KhaiError):
            decide_failure_modes(DecisionCall({"report": REPORT}, BAD, ask=True))

    def test_a_report_without_failures_decides_nothing_and_never_asks(self):
        for ask in (True, False):
            result = decide_failure_modes(DecisionCall({"report": {"failures": []}}, None, ask))
            self.assertEqual(result, {"decision": None, "reason": "the gap report has no failure"})
            validate_json(result["decision"], OUTPUT_SCHEMA)


if __name__ == "__main__":
    unittest.main()
