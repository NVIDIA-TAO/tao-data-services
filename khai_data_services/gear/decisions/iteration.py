# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Iteration settings: before an iteration routes its failures, how its mine step mines and how many
epochs its train step runs (decision point ``iteration_settings``, component
``decide.iteration.settings``).

The choices are the mine request's ``configuration`` (the site's mining method's params,
``gear/mining``, without its pinned fields) and the train request's ``epochs`` (only for a
model that accepts an epoch count); the answer schema is cut from khai's contracts.

The coded rule recommends the previous iteration's settings, or the workflow's in the first
iteration. When the run's answerer decides (the call may ``ask``), the decision asks (``pending``)
and the Data Gear agent answers from the evidence: the latest and the accepted evaluation's
metrics, each iteration's kept flag, the previous iteration's mined count and the gap report's
failure shares.

The rule is pure. What the engine used to hold arrives in the input: ``methods``, the site's
described method contracts (``capabilities.methods``), which give the hybrid answer schema; the
submitted answer arrives with the call. khai's ``vocab.DecisionPoint`` has no point for these
choices: ``iteration_settings`` is the data gear's own.
"""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from khai.core.cv.api import SCHEMA_VERSION
from khai.core.cv.api import Question, decided, pending
from khai.core.cv.api import HybridMiningParams
from khai.core.cv.api import check_json

from khai_data_services.contracts import MiningDeterministicV2
from khai_data_services.gear.decisions.routing import gap_shares
from khai_data_services.gear.mining import (
    DETERMINISTIC_V2,
    HYBRID,
    KNN,
    METHOD_NAMES,
    PINNED,
    configuration_schema,
)

POINT = "iteration_settings"
COMPONENT = "decide.iteration.settings"
QUESTION = (
    "Iteration {round} of {rounds}: choose how this iteration mines (the mining params){epochs}. "
    "The recommendation keeps the previous iteration's settings."
)
EPOCHS_PART = " and how many epochs it trains"
METHODS = {
    "description": "The site's described method contracts (capabilities.methods of the describe "
    'documents): "<module>.<method>" -> {operation, schema, defaults}. The mining.hybrid_mining '
    "entry's schema is the hybrid answer schema; null or absent: khai.core's HybridMiningParams.",
    "anyOf": [{"type": "object", "additionalProperties": {"type": "object"}}, {"type": "null"}],
}


def mining_schema(method: str, methods: Mapping[str, Any] | None) -> dict[str, Any]:
    """The mine configuration contract of ``method`` without its pinned fields."""
    configuration = configuration_schema(method, methods)
    for name in PINNED[method]:
        configuration["properties"].pop(name, None)
    configuration["required"] = [k for k in configuration.get("required", []) if k not in PINNED[method]]
    return configuration


def epochs_schema() -> dict[str, Any]:
    """The iteration's training budget, a positive integer."""
    return {"type": "integer", "minimum": 1}


def answer_schema(request: Mapping[str, Any]) -> dict[str, Any]:
    """The exact answer schema of a settings ``request``: the mining params of its method (from
    its ``methods`` contracts when it carries them), and the epochs when it carries an epoch count.
    """
    properties = {
        "schema_version": {"const": SCHEMA_VERSION},
        "rationale": {"type": "string"},
        "mining": mining_schema(request.get("method", KNN), request.get("methods")),
    }
    required = ["schema_version", "mining"]
    if "epochs" in request:
        properties["epochs"] = epochs_schema()
        required.append("epochs")
    return {
        "type": "object",
        "required": required,
        "additionalProperties": False,
        "properties": properties,
    }


def declared_answer() -> dict[str, Any]:
    """The answer's JSON Schema as ``gear.yaml`` declares it: the mining params of either method
    and the epochs. A question narrows it to its request's method and to whether the model takes
    an epoch count (``answer_schema``).
    """
    return {
        "type": "object",
        "required": ["schema_version", "mining"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "rationale": {"type": "string"},
            "mining": {"anyOf": [mining_schema(method, None) for method in METHOD_NAMES]},
            "epochs": epochs_schema(),
        },
    }


def settings_schemas() -> tuple[dict[str, Any], dict[str, Any]]:
    """``(input, output)`` JSON Schemas: the mining ``method`` and the workflow's settings, the
    previous iteration's result (``previous``), the evidence and the described ``methods`` in; the
    iteration's mine ``configuration`` and ``epochs`` out.
    """
    evidence = {"type": "object", "additionalProperties": True}
    configuration = {"anyOf": [configuration_schema(method, None) for method in METHOD_NAMES]}
    nullable_object = {"anyOf": [{"type": "object"}, {"type": "null"}]}
    inputs = {
        "type": "object",
        "required": ["schema_version", "round", "rounds", "configuration", "evidence"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "round": {"type": "integer", "minimum": 1},
            "rounds": {"type": "integer", "minimum": 1},
            "method": {"enum": list(METHOD_NAMES)},
            "configuration": deepcopy(configuration),
            "epochs": epochs_schema(),
            "previous": nullable_object,
            "evidence": evidence,
            "methods": deepcopy(METHODS),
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
    return inputs, outputs


def _metrics(evaluation: Any) -> Any:
    """An evaluation result's metrics (``None`` when there is none yet)."""
    return evaluation.get("metrics") if isinstance(evaluation, dict) else None


def evidence_view(evidence: Mapping[str, Any]) -> dict[str, Any]:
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


def keep_previous(request: Mapping[str, Any]) -> dict[str, Any]:
    """The coded answer: the previous iteration's settings, else the workflow's (``request``: the
    decision's input).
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


def _pinned(request: Mapping[str, Any]) -> dict[str, Any]:
    """The configuration fields an iteration never changes, as the workflow set them."""
    configuration = request["configuration"]
    return {k: configuration[k] for k in PINNED[request.get("method", KNN)] if k in configuration}


def _checked(request: Mapping[str, Any], answer: Mapping[str, Any]) -> Mapping[str, Any]:
    """``answer`` when it meets the request's answer schema and its hybrid params hold together as
    a whole; else ``ValueError``.
    """
    check_json(answer, answer_schema(request), "iteration_settings answer")
    if request.get("method", KNN) == HYBRID:
        params = {**answer["mining"], **_pinned(request)}
        HybridMiningParams.check(params, "iteration_settings mining")
    elif request.get("method", KNN) == DETERMINISTIC_V2:
        params = {**answer["mining"], **_pinned(request)}
        MiningDeterministicV2.check(params, "iteration_settings mining")
    return answer


def _question(request: Mapping[str, Any]) -> Question:
    """The settings question of ``request``: its answer schema, the kept settings as the
    recommendation and the evidence view.
    """
    text = QUESTION.format(
        round=request["round"],
        rounds=request["rounds"],
        epochs=EPOCHS_PART if "epochs" in request else "",
    )
    context = {
        "round": request["round"],
        "rounds": request["rounds"],
        "method": request.get("method", KNN),
        **evidence_view(request["evidence"]),
    }
    return Question(POINT, text, answer_schema(request), keep_previous(request), context)


def _settings(request: Mapping[str, Any], answer: Mapping[str, Any]) -> dict[str, Any]:
    """This iteration's mine ``configuration`` (pinned fields kept) and ``epochs`` from ``answer``."""
    result = {"schema_version": SCHEMA_VERSION, "configuration": {**_pinned(request), **answer["mining"]}}
    if "epochs" in request:
        result["epochs"] = answer["epochs"]
    if answer.get("rationale"):
        result["rationale"] = answer["rationale"]
    return result


def decide_settings(call: Any) -> dict[str, Any]:
    """``decide.iteration.settings``: the submitted answer's settings; else the question when the
    call may ask; else the recommendation (the previous iteration's settings, or the workflow's).
    """
    request = call.input
    if call.answer is not None:
        answer = _checked(request, call.answer)
        return decided(_settings(request, answer), answer.get("rationale") or "set as answered")
    if call.ask:
        return pending(_question(request))
    kept = "the previous iteration's" if request.get("previous") else "the workflow's"
    return decided(_settings(request, keep_previous(request)), f"kept {kept} settings")


INPUT_SCHEMA, OUTPUT_SCHEMA = settings_schemas()
ANSWER_SCHEMA = declared_answer()

__all__ = [
    "ANSWER_SCHEMA",
    "COMPONENT",
    "INPUT_SCHEMA",
    "OUTPUT_SCHEMA",
    "POINT",
    "answer_schema",
    "decide_settings",
    "keep_previous",
]
