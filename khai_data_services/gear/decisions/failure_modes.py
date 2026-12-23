# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decision point ``failure_modes`` (after ``analyze``, component ``decide.failure-modes``):
the failure modes and root causes read from the gap report.

Skeleton. The coded default names one failure mode per ranked failure group of the gap report (its
kind, slice and samples) with the root cause ``unmapped_failure``: the rule does not infer root
causes. The answerer reasons over the gap report and answers ``FailureModesDecision``;
``check_answer`` keeps that answer inside the report (known failure groups, their own samples,
contract root causes). Routing (``routing``) then sends each mode down one of the three paths.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.api import SCHEMA_VERSION
from khai.core.cv.api import fail
from khai.core.cv.api import Question, decided, pending
from khai.core.cv.api import json_schema
from khai.core.cv.api import ErrorCode

from khai_data_services.gear.decisions.answers import FailureModesDecision
from khai_data_services.gear.names import RootCause

COMPONENT = "decide.failure-modes"
POINT = "failure_modes"
QUESTION = (
    "Gap analysis found {count} failure groups. Name the failure mode and the root cause of each "
    "(root causes: {causes}); the recommendation leaves every root cause unmapped."
)
NO_FAILURE = "the gap report has no failure"
FAILURE = {
    "type": "object",
    "required": ["id", "kind", "rank", "sample_ids"],
    "properties": {
        "id": {"type": "string", "minLength": 1},
        "kind": {"type": "string", "minLength": 1},
        "rank": {"type": "integer", "minimum": 1},
        "slice": {"type": ["string", "null"]},
        "sample_ids": {"type": "array", "items": {"type": "string"}},
    },
}
INPUT_SCHEMA = {
    "type": "object",
    "required": ["report"],
    "additionalProperties": False,
    "properties": {
        "report": {
            "type": "object",
            "description": "The gap report (the analyzer's result): its ranked failure groups.",
            "required": ["failures"],
            "properties": {"failures": {"type": "array", "items": FAILURE}},
        }
    },
}
ANSWER_SCHEMA = json_schema(FailureModesDecision)  # what ``gear.yaml`` declares for the point
OUTPUT_SCHEMA = {
    "description": "The failure_modes answer (FailureModesDecision); null when the report has no "
    "failure.",
    "anyOf": [ANSWER_SCHEMA, {"type": "null"}],
}


def failure_modes(report: Mapping[str, Any]) -> dict[str, Any] | None:
    """The coded answer: one mode per failure group, best rank first (``None``: the report has no
    failure).
    """
    failures = sorted(report["failures"], key=lambda failure: (failure["rank"], failure["id"]))
    if not failures:
        return None
    modes = [
        {
            "failure_id": failure["id"],
            "mode": failure["kind"],
            "slice": failure.get("slice"),
            "root_cause": RootCause.UNMAPPED_FAILURE.value,
            "samples": list(failure["sample_ids"]),
        }
        for failure in failures
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "failure_modes": modes,
        "rationale": "one mode per gap-report failure group",
    }


def check_answer(report: Mapping[str, Any], answer: Mapping[str, Any]) -> Mapping[str, Any]:
    """An answer to ``failure_modes``, checked against the gap report it explains."""
    FailureModesDecision.check(answer, "failure_modes answer")
    groups = {failure["id"]: set(failure["sample_ids"]) for failure in report["failures"]}
    for mode in answer["failure_modes"]:
        if mode.get("failure_id") not in groups:
            fail(
                ErrorCode.INVALID_ARGUMENTS,
                f"Failure mode {mode.get('mode')} names no failure group of the gap report",
            )
        if mode.get("root_cause") not in RootCause.values():
            fail(
                ErrorCode.INVALID_ARGUMENTS,
                f"Unknown root cause {mode.get('root_cause')}",
                remediation=f"Use one of {list(RootCause.values())}",
            )
        if not set(mode.get("samples", ())) <= groups[mode["failure_id"]]:
            fail(
                ErrorCode.INVALID_ARGUMENTS,
                f"Failure mode {mode.get('mode')} names samples outside its failure group",
            )
    return answer


def _question(report: Mapping[str, Any], recommended: Mapping[str, Any]) -> Question:
    """The failure-modes question over the report's failure groups (each group's kind, slice and
    sample count as the evidence; never the samples).
    """
    text = QUESTION.format(count=len(report["failures"]), causes=", ".join(RootCause.values()))
    groups = [
        {"failure_id": mode["failure_id"], "kind": mode["mode"], "slice": mode["slice"],
         "samples": len(mode["samples"])}
        for mode in recommended["failure_modes"]
    ]
    return Question(POINT, text, ANSWER_SCHEMA, recommended, {"groups": groups})


def decide_failure_modes(call: Any) -> dict[str, Any]:
    """``decide.failure-modes``: the submitted answer, kept inside the report; else ``None`` for a
    report without failures; else the question when the call may ask; else the coded answer (one
    unmapped mode per failure group).
    """
    report = call.input["report"]
    if call.answer is not None:
        answer = check_answer(report, call.answer)
        return decided(dict(answer), answer.get("rationale") or "answered")
    recommended = failure_modes(report)
    if recommended is None:
        return decided(None, NO_FAILURE)
    if call.ask:
        return pending(_question(report, recommended))
    return decided(recommended, recommended["rationale"])


__all__ = [
    "ANSWER_SCHEMA",
    "COMPONENT",
    "INPUT_SCHEMA",
    "OUTPUT_SCHEMA",
    "POINT",
    "check_answer",
    "decide_failure_modes",
    "failure_modes",
]
