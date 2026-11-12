# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decision point ``failure_modes`` (after ``analyze``): the failure modes and root causes read from
the gap report.

Skeleton. The coded default names one failure mode per ranked failure group of the gap report (its kind,
slice and samples) with the root cause ``unmapped_failure``: the rule does not infer root causes. Astra
reasons over the gap report and answers ``FailureModesDecision``; ``check_answer`` keeps that answer
inside the report (known failure groups, their own samples, contract root causes). Routing (``routing``)
then sends each mode down one of the three paths.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.schema.decisions import FailureModesDecision
from khai.core.cv.vocab import ErrorCode, RootCause

from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.errors import fail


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
