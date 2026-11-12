# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Iteration settings: before an iteration routes its failures, how its mine step mines and how many
epochs its train step runs (decision point ``iteration_settings``).

The choices are the mine request's ``configuration`` (the site's mining method's params,
``runner/mining``, without its pinned fields) and the train request's ``epochs`` (only for a model
that accepts an epoch count); the answer schema is cut from khai's contracts.

The coded rule recommends the previous iteration's settings, or the workflow's in the first
iteration. When the run's answerer decides (``ask``), the step parks on the decision and the Data
Gear agent answers from the evidence: the latest and the accepted evaluation's metrics, each
iteration's kept flag, the previous iteration's mined count and the gap report's failure shares.

khai's ``vocab.DecisionPoint`` has no point for these choices: ``iteration_settings`` and this
component are the harness's own.
"""

from copy import deepcopy
from typing import Any

from khai.core.cv.schema import ComponentDescriptor, kind_schemas
from khai.core.cv.schema.components import ComponentSchemas
from khai.core.cv.schema.methods.mining import HybridMiningParams
from khai.core.cv.vocab import COMPONENT_VERSION, ComponentKind

from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.errors import DecisionAsk
from khai.harness.cv.runner.gears.common.decisions.parking import Question, decide
from khai_data_services.gear.decisions.routing import gap_shares
from khai.harness.cv.runner.mining import HYBRID, KNN, PINNED, configuration_schema

ITERATION_SETTINGS = "iteration_settings"  # the decision point
SETTINGS_COMPONENT = "decide.iteration.settings"
QUESTION = (
    "Iteration {round} of {rounds}: choose how this iteration mines (the mining params){epochs}. "
    "The recommendation keeps the previous iteration's settings."
)
EPOCHS_PART = " and how many epochs it trains"


def mining_schema(method: str) -> dict[str, Any]:
    """The mine configuration contract of ``method`` without its pinned fields."""
    configuration = configuration_schema(method)
    for name in PINNED[method]:
        configuration["properties"].pop(name, None)
    configuration["required"] = [k for k in configuration.get("required", []) if k not in PINNED[method]]
    return configuration


def epochs_schema() -> dict[str, Any]:
    """The train request's ``epochs`` contract (a positive integer)."""
    epochs = deepcopy(kind_schemas(ComponentKind.TRAINER)[0]["properties"]["epochs"])
    choices = [part for part in epochs.get("anyOf", [epochs]) if part.get("type") != "null"]
    return choices[0]


def answer_schema(with_epochs: bool, method: str) -> dict[str, Any]:
    """The exact answer schema: the mining params of ``method``, and the epochs when wanted."""
    properties = {
        "schema_version": {"const": SCHEMA_VERSION},
        "rationale": {"type": "string"},
        "mining": mining_schema(method),
    }
    required = ["schema_version", "mining"]
    if with_epochs:
        properties["epochs"] = epochs_schema()
        required.append("epochs")
    return {
        "type": "object",
        "required": required,
        "additionalProperties": False,
        "properties": properties,
    }


def settings_schemas() -> ComponentSchemas:
    """The component's request and result: the mining ``method`` and the workflow's settings, the
    previous iteration's result (``previous``) and the evidence in; the iteration's mine
    ``configuration`` and ``epochs`` out.
    """
    evidence = {"type": "object", "additionalProperties": True}
    configuration = {"anyOf": [configuration_schema(KNN), configuration_schema(HYBRID)]}
    nullable_object = {"anyOf": [{"type": "object"}, {"type": "null"}]}
    inputs = {
        "type": "object",
        "required": ["schema_version", "round", "rounds", "configuration", "evidence", "ask"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "round": {"type": "integer", "minimum": 1},
            "rounds": {"type": "integer", "minimum": 1},
            "method": {"enum": [KNN, HYBRID]},
            "configuration": deepcopy(configuration),
            "epochs": epochs_schema(),
            "previous": nullable_object,
            "evidence": evidence,
            "ask": {"type": "boolean"},
        },
    }
    outputs = {
        "type": "object",
        "required": ["schema_version", "configuration"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "configuration": deepcopy(configuration),
            "epochs": epochs_schema(),
            "rationale": {"type": "string"},
        },
    }
    return ComponentSchemas(inputs, outputs)


def _metrics(evaluation: Any) -> Any:
    """An evaluation result's metrics (``None`` when there is none yet)."""
    return evaluation.get("metrics") if isinstance(evaluation, dict) else None


def evidence_view(evidence: dict[str, Any]) -> dict[str, Any]:
    """What the answerer sees: metrics, kept flags, the last mined count and the failure shares
    (never the report's per-sample evidence).
    """
    report = evidence.get("report") or {}
    view = {
        "latest_metrics": _metrics(evidence.get("evaluation")),
        "accepted_metrics": _metrics(evidence.get("accepted")),
        "kept": list(evidence.get("kept") or []),
        "last_mined": evidence.get("selected"),
    }
    if report.get("failures") is not None:
        view["failures"] = len(report["failures"])
        view["proxy_samples"] = report.get("sample_count")
        view["gap_shares"] = gap_shares(report)
    return view


def keep_previous(request: dict[str, Any]) -> dict[str, Any]:
    """The coded answer: the previous iteration's settings, else the workflow's (``request``: the
    component's request).
    """
    source = request.get("previous") or request
    pinned = PINNED[request.get("method", KNN)]
    answer = {
        "schema_version": SCHEMA_VERSION,
        "mining": {k: v for k, v in source["configuration"].items() if k not in pinned},
    }
    if "epochs" in request:
        answer["epochs"] = source.get("epochs", request["epochs"])
    return answer


def _consistent(answer: dict[str, Any], method: str, pinned: dict[str, Any]) -> dict[str, Any]:
    """``answer`` when its hybrid params hold together as a whole; else ``ValueError``."""
    if method == HYBRID:
        HybridMiningParams.check({**answer["mining"], **pinned}, "iteration_settings mining")
    return answer


class IterationSettings:
    """The ``iteration_settings`` decision as a component: the recommendation (the previous
    iteration's settings, else the workflow's), or the Data Gear agent's answer when the request
    asks.
    """

    descriptor = ComponentDescriptor(
        id=SETTINGS_COMPONENT,
        version=COMPONENT_VERSION,
        kind=ComponentKind.ROUTING,
        description="An iteration's mining params and epochs; asks when the run's answerer decides.",
    )
    schemas = settings_schemas()

    def invoke_with_context(self, request, context):
        """This iteration's mine ``configuration`` (pinned fields kept) and ``epochs``."""
        with_epochs, method = "epochs" in request, request.get("method", KNN)
        configuration = request["configuration"]
        pinned = {k: configuration[k] for k in PINNED[method] if k in configuration}
        recommended = keep_previous(request)
        question = Question(
            QUESTION.format(
                round=request["round"],
                rounds=request["rounds"],
                epochs=EPOCHS_PART if with_epochs else "",
            ),
            DecisionAsk(
                ITERATION_SETTINGS,
                answer_schema(with_epochs, method),
                recommended,
                {
                    "round": request["round"],
                    "rounds": request["rounds"],
                    "method": method,
                    **evidence_view(request["evidence"]),
                },
            ),
            lambda answer: _consistent(answer, method, pinned),
        )
        answer = decide(request, context, question)
        result = {"schema_version": SCHEMA_VERSION, "configuration": {**pinned, **answer["mining"]}}
        if with_epochs:
            result["epochs"] = answer["epochs"]
        if answer.get("rationale"):
            result["rationale"] = answer["rationale"]
        return result


__all__ = [
    "ITERATION_SETTINGS",
    "SETTINGS_COMPONENT",
    "IterationSettings",
    "answer_schema",
    "keep_previous",
]
