# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gear's part of a stage result (``gear/decisions/result``, component ``data.result``) against
what tao-khai's own result function of the DEFT workflows returned for the cases of its tests
(``fixtures/result_cases.json``, recorded by ``fixtures/make_result_cases.py``): the decision's
``result`` merged over the engine's default parts is that function's output, and a run that did
not succeed gives the same reason for no result.
"""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator
from khai.core.errors import ValidationError
from khai.op.decisions import Decision, decide
from khai_data_services.gear.decisions import DECISIONS
from khai_data_services.gear.decisions.result import (
    COMPONENT,
    INPUT_SCHEMA,
    OUTPUT_SCHEMA,
    stage_result,
)

FIXTURES = Path(__file__).parent / "fixtures"
GEAR = yaml.safe_load((Path(__file__).resolve().parents[2] / "gear" / "gear.yaml").read_text())
CASES = {case["name"]: case for case in json.loads((FIXTURES / "result_cases.json").read_text())["cases"]}
PARTS = ("metrics", "checkpoint", "report", "artifacts")
# The settled input of the decision; ``decisions`` and ``documents`` are what the old function
# also read (the session's answered decisions, the JSON artifacts the results reference).
SETTLED = ("schema_version", "gear", "workflow", "settings", "kpi", "run", "results", "steps")
# What the history makes of an artifact's content, as (section, field): null without ``documents``.
FROM_ARTIFACTS = (
    ("action", "similarity"),
    ("effect", "miss_at_1_before"),
    ("effect", "miss_at_1_after"),
    ("effect", "seeds_fixed"),
)


def _decided(decision_input):
    registered = {name: Decision(component=name, **entry) for name, entry in DECISIONS.items()}
    call = {"component": COMPONENT, "input": decision_input, "ask": False, "answer": None}
    return decide(call, registered)["decision"]


def _merged(case, decision):
    """The stage result's parts: the decision's ``result`` over the engine's default ones."""
    defaults = {**{part: case["input"]["run"][part] for part in PARTS}, "details": {}}
    return {**defaults, **decision["result"]}


def test_the_recorded_cases_are_the_ones_of_tao_khais_tests():
    assert len(CASES) == 6
    assert sum("no_result" in case["expected"] for case in CASES.values()) == 3
    for case in CASES.values():
        assert set(SETTLED) <= set(case["input"]) and case["input"]["gear"] == "data_gear"
        assert case["input"]["workflow"] in ("deft", "deft_mining")
        Draft202012Validator(INPUT_SCHEMA).validate(case["input"])


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_decision_returns_what_tao_khais_function_returned(name):
    case = CASES[name]
    decision = _decided(case["input"])
    assert decision == stage_result(case["input"])
    if "no_result" in case["expected"]:
        assert decision == {"schema_version": 1, **case["expected"]}
        return
    assert _merged(case, decision) == case["expected"]
    assert list(decision["result"]) == ["details"]
    Draft202012Validator(GEAR["result"]).validate(decision["result"]["details"])


def test_without_the_referenced_documents_only_what_they_hold_is_missing():
    """The settled input alone (no ``documents``, no ``decisions``): every number copied from a
    step result is the function's; what it read in an artifact is null, and the confusions and the
    decisions are empty."""
    case = CASES["the_rounds_with_the_decisions_answered_in_them"]
    settled = {key: case["input"][key] for key in SETTLED}
    [record] = _decided(settled)["result"]["details"]["rounds"]
    outside, expected = case["expected"]["details"]["rounds"]
    assert outside["iteration"] == 0  # only decisions: the settled input carries none
    stripped = deepcopy(expected)
    for section, field in FROM_ARTIFACTS:
        stripped[section][field] = None
    stripped["root_causes"]["top_confusions"] = []
    stripped["decisions"] = []
    assert record == stripped
    Draft202012Validator(GEAR["result"]).validate({"rounds": [record]})


def test_a_run_that_did_not_succeed_gives_no_result():
    least = {"schema_version": 1, "run": {"status": "failed"}, "results": {}}
    assert _decided(least) == {"schema_version": 1, "no_result": "failed"}
    cancelled = {**least, "run": {"status": "cancelled", "stop_cause": "cancel_requested"}}
    assert _decided(cancelled) == {"schema_version": 1, "no_result": "cancel_requested"}
    Draft202012Validator(OUTPUT_SCHEMA).validate(_decided(least))


def test_a_run_without_rounds_gives_an_empty_history():
    least = {"schema_version": 1, "run": {"status": "succeeded"}, "results": {"baseline": {"metrics": {}}}}
    assert _decided(least) == {"schema_version": 1, "result": {"details": {"rounds": []}}}


def test_the_decision_never_asks_and_checks_its_input():
    assert DECISIONS[COMPONENT]["point"] is None
    registered = {name: Decision(component=name, **entry) for name, entry in DECISIONS.items()}
    least = {"schema_version": 1, "run": {"status": "succeeded"}, "results": {}}
    asking = {"component": COMPONENT, "input": least, "ask": True, "answer": None}
    assert set(decide(asking, registered)) == {"decision", "reason"}
    with pytest.raises(ValidationError, match="Invalid input of decision data.result"):
        _decided({"schema_version": 1, "results": {}})
