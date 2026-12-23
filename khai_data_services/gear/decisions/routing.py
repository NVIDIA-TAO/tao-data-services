# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routing policy: map ranked failures to explicitly registered enhancer proposals (decision point
``routing``, component ``route.failures``).

This is the Gap Analysis -> Routing contract. Routing proposes; it never invokes an enhancer or
launches a job. When the run's answerer decides (the call may ``ask``), the router always asks a
``routing`` decision (``pending``) whose answer routes each reported kind down one of the paths the
input configures (``paths``: the fix each path applies); otherwise it routes by the input's rules
alone and unrouted kinds end in ``needs_review``, which stops the loop.

Each failure kind goes down one of three paths (``PATHS``, named by their step / operation): mining
& filtering (``mine``), mining & augmentation (``augment``) and data generation (``generate``); each
path's output is then auto-labelled and verified. The coded default (``default_routes``) sends
every kind down the first path the workflow configures, in that order; the answerer may answer
another configured path per kind (``check_routes``).

The rule is pure; the submitted answer arrives with the call. ``enhancers`` in the input stands in
for the engine's component registry: the ``route`` layout lists the one enhancer it configures
(this gear's own selecting component), and a rule may only name a listed one, at its exact
version. Whether that component exists and serves the report's task is not checked here any more:
the engine registers a gear's components from its ``components.yaml`` (which carries no task
profiles) and refuses a step that names an unregistered one, and the selecting Job refuses a
report of a task its pool's format does not serve.
"""

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from khai.core.cv.api import SCHEMA_VERSION
from khai.core.cv.api import fail
from khai.core.cv.api import Question, decided, pending
from khai.core.cv.api import check_json, digest, json_schema
from khai.core.cv.api import ErrorCode, Role

from khai_data_services.contracts import Disposition, RoutingReason, RoutingStatus
from khai_data_services.contracts import routing_schemas as contract_schemas
from khai_data_services.gear.decisions.answers import RoutingDecision
from khai_data_services.gear.names import GearOperation, MINE

COMPONENT = "route.failures"
POINT = "routing"
# What ``gear.yaml`` declares for the point; a question narrows it to its kinds and paths
# (``routing_schema``).
ANSWER_SCHEMA = json_schema(RoutingDecision)
# Mining & filtering, mining & augmentation, generation
PATHS = (MINE, GearOperation.AUGMENT, GearOperation.GENERATE)
QUESTION = (
    "Gap analysis found failure kinds no rule routes: {kinds}. Route each down one of the configured "
    "paths ({paths})."
)
ENHANCERS = {
    "type": "array",
    "description": "The enhancer components the route step configures: a rule may only name one "
    "of them, at its exact version.",
    "items": {
        "type": "object",
        "required": ["id", "version"],
        "properties": {
            "id": {"type": "string", "minLength": 1},
            "version": {"type": "string", "minLength": 1},
        },
    },
}


def default_routes(kinds: Sequence[str], paths: Sequence[str]) -> dict[str, str]:
    """The coded answer: every failure kind down the first of ``paths`` (the workflow's configured
    paths, in ``PATHS`` order).
    """
    if not paths:
        fail(ErrorCode.INVALID_WORKFLOW, "Routing needs a path: mine, augment or generate in the round")
    return {kind: paths[0] for kind in kinds}


def check_routes(
    answer: Mapping[str, Any], kinds: Sequence[str], paths: Sequence[str]
) -> Mapping[str, str]:
    """An answer to ``routing`` (``RoutingDecision``): every failure kind routed, each down a
    configured path.
    """
    RoutingDecision.check(answer, "routing answer")
    routes = answer["routes"]
    if set(routes) != set(kinds):
        fail(
            ErrorCode.INVALID_ARGUMENTS,
            f"A routing answer routes every failure kind exactly: {sorted(kinds)}",
        )
    wrong = {kind: path for kind, path in routes.items() if path not in paths}
    if wrong:
        fail(
            ErrorCode.INVALID_ARGUMENTS,
            f"Routes outside the configured paths {list(paths)}: {wrong}",
        )
    return routes


def configured_paths(request: Mapping[str, Any]) -> tuple[str, ...]:
    """The paths a routing input configures (``paths``), in ``PATHS`` order."""
    return tuple(path for path in PATHS if path in request.get("paths", {}))


def gap_shares(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """``[{kind, share}]``: each failure kind's share of the report's affected samples (largest
    first).
    """
    counts: dict[str, int] = {}
    for failure in report["failures"]:
        counts[failure["kind"]] = counts.get(failure["kind"], 0) + failure["affected_count"]
    total = sum(counts.values())
    if not total:
        return []
    largest_first = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [{"kind": kind, "share": count / total} for kind, count in largest_first]


def routing_schema(kinds: Sequence[str], paths: Sequence[str]) -> dict[str, Any]:
    """The exact answer schema of a ``routing`` decision: every one of ``kinds`` routed down one of
    ``paths``.
    """
    routes = {
        "type": "object",
        "required": list(kinds),
        "additionalProperties": False,
        "properties": {kind: {"enum": list(paths)} for kind in kinds},
    }
    return {
        "type": "object",
        "required": ["schema_version", "routes"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "rationale": {"type": "string"},
            "routes": routes,
        },
    }


def _check_rules(rules: Mapping[str, Any], enhancers: Sequence[Mapping[str, Any]]) -> None:
    """``ValueError`` unless every rule names a listed enhancer at its exact version."""
    listed = {(enhancer["id"], enhancer["version"]) for enhancer in enhancers}
    for rule in rules.values():
        if (rule["component_id"], rule["version"]) not in listed:
            raise ValueError("routing rules must name a listed enhancer and exact version")


def _consistent(failure: Mapping[str, Any], sample_count: int) -> bool:
    """Whether a failure's counts agree: its affected samples, its support and the report's size."""
    return (
        len(failure["sample_ids"]) <= failure["affected_count"]
        and failure["affected_count"] <= failure["support"]
        and failure["support"] <= sample_count
        and math.isclose(failure["affected_fraction"], failure["affected_count"] / failure["support"])
    )


def _routed(failure: Mapping[str, Any], rule: Mapping[str, Any] | None) -> dict[str, Any]:
    """Routing's decision for one failure: its kind's ``rule`` proposed, or review without one."""
    return {
        "failure_id": failure["id"],
        "disposition": (Disposition.PROPOSE if rule else Disposition.REVIEW).value,
        "reason_code": (
            RoutingReason.MATCHED_EXPLICIT_RULE if rule else RoutingReason.NO_ROUTING_RULE
        ).value,
        "component": deepcopy(rule) if rule else None,
        "selectors": deepcopy(failure.get("selectors", {})),
        "query_sample_ids": failure["sample_ids"][:],
    }


def _status(decisions: Sequence[Mapping[str, Any]]) -> RoutingStatus:
    """``needs_review`` when a failure has no rule, ``proposed`` otherwise, ``no_action`` without
    failures.
    """
    if any(decision["disposition"] == Disposition.REVIEW for decision in decisions):
        return RoutingStatus.NEEDS_REVIEW
    return RoutingStatus.PROPOSED if decisions else RoutingStatus.NO_ACTION


def route_failures(
    report: Mapping[str, Any],
    rules: Mapping[str, Any],
    enhancers: Sequence[Mapping[str, Any]],
    kinds: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The routing result of a proxy gap ``report`` under ``rules`` (failure kind -> ``{component_id,
    version, configuration}``): each failure, by rank, proposed to its kind's enhancer or marked for
    review when no rule names its kind; status ``needs_review``, ``proposed`` or ``no_action`` (no
    failure). ``enhancers``: the enhancer components the step configures (``ENHANCERS``). With
    ``kinds``, failures of other kinds are left out: no decision, so nothing reviews or mines them,
    and ``no_action`` when none of those kinds failed. The report digest stays the whole report's.

    ``ValueError`` when a rule names no listed enhancer at that version, when the report is not
    proxy evidence, or when its failure counts disagree. A failure may list fewer ``sample_ids``
    than its ``affected_count`` (an analyzer can keep a sample of a large group), never more.
    """
    inputs, outputs = contract_schemas()
    check_json({"report": report, "rules": rules}, inputs, "routing request")
    if report["context"]["dataset_role"] != Role.PROXY:
        raise ValueError("routing requires proxy evidence")
    _check_rules(rules, enhancers)
    seen, decisions = set(), []
    for failure in sorted(report["failures"], key=lambda f: (f["rank"], f["id"])):
        if failure["id"] in seen:
            raise ValueError("duplicate failure identity")
        seen.add(failure["id"])
        if not _consistent(failure, report["sample_count"]):
            raise ValueError("inconsistent failure support")
        if kinds is not None and failure["kind"] not in kinds:
            continue
        decisions.append(_routed(failure, rules.get(failure["kind"])))
    result = {
        "schema_version": SCHEMA_VERSION,
        "task_profile": report["task_profile"],
        "report_digest": digest(report),
        "rules_digest": digest(rules),
        "status": _status(decisions).value,
        "decisions": decisions,
    }
    check_json(result, outputs, "routing result")
    return result


def routing_schemas() -> tuple[dict[str, Any], dict[str, Any]]:
    """``(input, output)`` JSON Schemas of ``route.failures``: the routing kind's request with the
    listed ``enhancers`` and ``only_kinds`` (route only the failures of those kinds), and its result.
    """
    inputs, outputs = contract_schemas()
    inputs["properties"]["enhancers"] = deepcopy(ENHANCERS)
    inputs["required"] = [*inputs["required"], "enhancers"]
    inputs["properties"]["only_kinds"] = {
        "type": "array",
        "items": {"type": "string", "minLength": 1},
        "minItems": 1,
        "uniqueItems": True,
    }
    return inputs, outputs


def _question(request: Mapping[str, Any]) -> Question:
    """The routing question over every reported kind (of ``only_kinds``, when given) and the
    configured paths."""
    report = request["report"]
    kinds = _routed_kinds(request)
    paths = configured_paths(request)
    recommended = {"schema_version": SCHEMA_VERSION, "routes": default_routes(kinds, paths)}
    text = QUESTION.format(kinds=", ".join(kinds), paths=", ".join(paths))
    return Question(POINT, text, routing_schema(kinds, paths), recommended, {"gaps": gap_shares(report)})


def _answered(request: Mapping[str, Any], answer: Mapping[str, Any]) -> dict[str, Any]:
    """The routing result of an answer: the input's rules with each answered kind's path fix on top."""
    kinds = _routed_kinds(request)
    routes = check_routes(answer, kinds, configured_paths(request))
    fixes = {kind: deepcopy(request["paths"][path]) for kind, path in routes.items()}
    return route_failures(
        request["report"],
        {**request["rules"], **fixes},
        request["enhancers"],
        request.get("only_kinds"),
    )


def decide_routing(call: Any) -> dict[str, Any]:
    """``route.failures``: without an answer and without asking, the explicit routing by the
    input's rules (unrouted kinds end in ``needs_review``); when the call may ask, the ``routing``
    question (the first configured path per kind is the recommendation); with the answer, the
    routing with every reported kind down its answered path. With ``only_kinds``, only failures of
    those kinds are routed or asked about; when none of them failed, nothing is asked (``no_action``).
    """
    request = call.input
    if call.answer is None and (not call.ask or not _routed_kinds(request)):
        result = route_failures(
            request["report"],
            request["rules"],
            request["enhancers"],
            request.get("only_kinds"),
        )
        return decided(result, "routed by the workflow's rules")
    question = _question(request)
    if call.answer is None:
        return pending(question)
    return decided(_answered(request, call.answer), call.answer.get("rationale") or "routed as answered")


def _routed_kinds(request: Mapping[str, Any]) -> list[str]:
    """The reported failure kinds the request routes: all of them, or those of ``only_kinds``."""
    only = request.get("only_kinds")
    return sorted(
        {failure["kind"] for failure in request["report"]["failures"] if only is None or failure["kind"] in only}
    )


INPUT_SCHEMA, OUTPUT_SCHEMA = routing_schemas()

__all__ = [
    "ANSWER_SCHEMA",
    "COMPONENT",
    "INPUT_SCHEMA",
    "OUTPUT_SCHEMA",
    "PATHS",
    "POINT",
    "check_routes",
    "configured_paths",
    "decide_routing",
    "default_routes",
    "gap_shares",
    "route_failures",
    "routing_schema",
]
