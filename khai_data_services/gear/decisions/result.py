# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What only this gear reports of a stage (component ``data.result``), as a pure rule: the DEFT
history of the run, one record per round (``gear/report``), as the result's ``details.rounds``.

A workflow file names the rule (``result: data.result``; ``workflows/deft.yaml`` and
``deft_mining.yaml`` do). The engine computes a stage's result header and its default parts from
the run, then runs this rule once, when the workflow's run has ended. It answers no decision point
and never asks.

Input (``DecisionCall.input``): ``{"schema_version", "gear", "workflow", "settings", "run",
"results", "steps"}``. The rule requires only what it reads:

==================  ============================================================================
``run.status``      how the run ended; only a ``succeeded`` run gives a result
``run.stop_cause``  the reason a run that did not succeed gives no result (``failed`` without one)
``results``         every step's result document by step id; the history reads the steps the
                    workflows name (``gear/report``)
``decisions``       optional: the gear decisions answered in the session (``{"step", "point",
                    ...}``), which the history lists by round; none when left out
``documents``       optional: the JSON artifacts the results reference, by sha256. The history
                    opens two kinds: an evaluation's ``predictions`` (the per-query list) and a
                    mine step's ``provenance.selection`` (the matches). One that is not here reads
                    as unreadable: the numbers made from it are null (``top_confusions`` empty)
==================  ============================================================================

Output (the ``decision``): ``{"schema_version", "result": {"details": {"rounds": [...]}}}`` -
``details`` replaces the engine's default part and satisfies ``gear.yaml`` ``result``; every other
part stays the engine's - or ``{"schema_version", "no_result": "<reason>"}`` for a run that did not
succeed.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.cv.api import SCHEMA_VERSION
from khai.core.cv.api import decided
from khai.core.cv.api import RunResultStatus

from khai_data_services.gear.report import RESULT_SCHEMA, Run, iteration_records

COMPONENT = "data.result"
SUCCEEDED = RunResultStatus.SUCCEEDED.value
NO_REASON = "failed"  # why a run that names no stop cause gives no result
_VERSION = {"const": SCHEMA_VERSION}
INPUT_SCHEMA = {
    "type": "object",
    "required": ["schema_version", "run", "results"],
    "properties": {
        "schema_version": _VERSION,
        "run": {
            "type": "object",
            "description": "The engine's default result parts; the status and the stop cause are read.",
            "required": ["status"],
            "properties": {
                "status": {"type": "string", "minLength": 1},
                "stop_cause": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            },
        },
        "results": {
            "type": "object",
            "description": "Every step's result document, by step id.",
        },
        "decisions": {
            "type": "array",
            "description": "The gear decisions answered in the session, each naming its step.",
            "items": {"type": "object"},
        },
        "gpu_by_step": {
            "type": ["object", "null"],
            "description": "The run's GPU-seconds by step id (a round's ``cost``), None when its Jobs' usage is unrecorded.",
        },
        "execution_by_step": {
            "type": ["object", "null"],
            "description": "The time each step's Jobs count against the plan's execution budget (a round's "
            "``cost.execution_seconds``), None for a step recorded before it was kept or when none is.",
        },
        "documents": {
            "type": "object",
            "description": "The JSON artifacts the results reference, by sha256.",
        },
        "kpi": {
            "type": "object",
            "description": "The task's KPI; the first objective's metric names a round record's baseline.",
        },
        "steps": {
            "type": "array",
            "description": "The run's steps in order; each may carry its stored result's reference (``result``).",
            "items": {"type": "object"},
        },
    },
}
_RESULT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "result"],
    "properties": {
        "schema_version": _VERSION,
        "result": {
            "type": "object",
            "description": "The parts that replace the engine's default ones: this gear gives details.",
            "additionalProperties": False,
            "required": ["details"],
            "properties": {"details": {**RESULT_SCHEMA, "required": ["rounds"]}},
        },
    },
}
_NO_RESULT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "no_result"],
    "properties": {"schema_version": _VERSION, "no_result": {"type": "string", "minLength": 1}},
}
OUTPUT_SCHEMA = {"type": "object", "oneOf": [_RESULT, _NO_RESULT]}


@dataclass(frozen=True)
class Documents:
    """The JSON artifacts the input carries, by sha256 (``documents``)."""

    by_digest: Mapping[str, Any]

    def read(self, reference: Any) -> Any:
        """The JSON value of ``reference``; ``ValueError`` when the input does not carry it."""
        digest = reference.get("sha256") if isinstance(reference, Mapping) else None
        if digest not in self.by_digest:
            raise ValueError(f"The decision's input carries no document for the artifact {digest}")
        return self.by_digest[digest]


def stage_result(request: Mapping[str, Any]) -> dict[str, Any]:
    """The gear's part of the stage result (see the module): the DEFT history of a run that
    succeeded, else why there is no result.
    """
    run = request["run"]
    if run["status"] != SUCCEEDED:
        return {"schema_version": SCHEMA_VERSION, "no_result": run.get("stop_cause") or NO_REASON}
    documents = Documents(request.get("documents") or {})
    objectives = (request.get("kpi") or {}).get("objectives") or []
    history = Run(
        request["results"],
        documents.read,
        request.get("decisions") or (),
        request.get("gpu_by_step"),
        (objectives[0] or {}).get("metric") if objectives else None,
        {step["id"]: step.get("result") for step in request.get("steps") or [] if "id" in step},
        request.get("execution_by_step"),
    )
    rounds = iteration_records(history)
    baseline = rounds[0]["baseline"] if rounds else None
    details = {"rounds": rounds}
    if baseline is not None:
        details["baseline"] = baseline
    return {"schema_version": SCHEMA_VERSION, "result": {"details": details}}


def decide_result(call: Any) -> dict[str, Any]:
    """``data.result`` as a decision. The call's ``answer`` and ``ask`` play no part."""
    result = stage_result(call.input)
    if "no_result" in result:
        return decided(result, f"the run gives no result: {result['no_result']}")
    return decided(result, f"{len(result['result']['details']['rounds'])} DEFT round records")


__all__ = ["COMPONENT", "INPUT_SCHEMA", "OUTPUT_SCHEMA", "Documents", "decide_result", "stage_result"]
