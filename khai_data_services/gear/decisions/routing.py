# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routing policy: map ranked failures to explicitly registered enhancer proposals (decision point
``routing``).

This is the Gap Analysis -> Routing contract. Routing proposes; it never invokes an enhancer or launches
a job. When the run's answerer decides (``ask``), the router always parks the step on a ``routing``
decision (``DecisionRequired``) whose answer routes each reported kind down one of the paths the
request configures (``paths``: the fix each path applies); otherwise unrouted kinds end in
``needs_review`` and stop the loop.

Each failure kind goes down one of three paths (``PATHS``, named by their step / operation): mining &
filtering (``mine``), mining & augmentation (``augment``) and data generation (``generate``); each path's
output is then auto-labelled and verified. The coded default (``default_routes``) sends every kind down
the first path the workflow configures, in that order; Astra may answer another configured path per kind
(``check_routes``). Today the route step's rules name the mining component only: augmentation and
generation are not built yet (building a workflow with their steps fails).
"""

import math
from copy import deepcopy

from khai.core.cv.schema import ComponentDescriptor, kind_schemas
from khai.core.cv.schema.components import ComponentSchemas
from khai.core.cv.schema.decisions import RoutingDecision
from khai.core.cv.validation import digest
from khai.core.cv.vocab import (
    COMPONENT_VERSION,
    ComponentId,
    ComponentKind,
    DecisionPoint,
    Disposition,
    ErrorCode,
    Operation,
    Role,
    RoutingReason,
    RoutingStatus,
)

from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.errors import DecisionAsk, fail
from khai.harness.cv.runner.engine.components import check_json
from khai.harness.cv.runner.gears.common.decisions.parking import Question, decide

# Mining & filtering, mining & augmentation, generation
PATHS = (Operation.MINE, Operation.AUGMENT, Operation.GENERATE)
QUESTION = (
    "Gap analysis found failure kinds no rule routes: {kinds}. Route each down one of the configured "
    "paths ({paths})."
)


def default_routes(kinds, paths):
    """The coded answer: every failure kind down the first of ``paths`` (the workflow's configured
    paths, in ``PATHS`` order).
    """
    if not paths:
        fail(ErrorCode.INVALID_WORKFLOW, "Routing needs a path: mine, augment or generate in the round")
    return {kind: paths[0].value for kind in kinds}


def check_routes(answer, kinds, paths):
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
    wrong = {kind: path for kind, path in routes.items() if path not in {p.value for p in paths}}
    if wrong:
        fail(
            ErrorCode.INVALID_ARGUMENTS,
            f"Routes outside the configured paths {[p.value for p in paths]}: {wrong}",
        )
    return routes


def configured_paths(request):
    """The paths a routing request configures (``paths``), in ``PATHS`` order."""
    return tuple(path for path in PATHS if path.value in request.get("paths", {}))


def gap_shares(report):
    """``[{kind, share}]``: each failure kind's share of the report's affected samples (largest
    first).
    """
    counts = {}
    for failure in report["failures"]:
        counts[failure["kind"]] = counts.get(failure["kind"], 0) + failure["affected_count"]
    total = sum(counts.values())
    if not total:
        return []
    largest_first = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [{"kind": kind, "share": count / total} for kind, count in largest_first]


def routing_schema(kinds, paths):
    """The exact answer schema of a ``routing`` decision: every one of ``kinds`` routed down one of
    ``paths``.
    """
    routes = {
        "type": "object",
        "required": list(kinds),
        "additionalProperties": False,
        "properties": {kind: {"enum": [path.value for path in paths]} for kind in kinds},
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


def route_failures(report, rules, registry):
    """The routing result of a proxy gap ``report`` under ``rules`` (failure kind -> ``{component_id,
    version, configuration}``): each failure, by rank, proposed to its kind's enhancer or marked for
    review when no rule names its kind; status ``needs_review``, ``proposed`` or ``no_action`` (no
    failure).

    ``ValueError`` when a rule names no registered enhancer at that version or one that does not serve
    the report's task, when the report is not proxy evidence, or when its failure counts disagree.
    """
    inputs, outputs = kind_schemas(ComponentKind.ROUTING)
    check_json({"report": report, "rules": rules}, inputs, "routing request")
    if report["context"]["dataset_role"] != Role.PROXY:
        raise ValueError("routing requires proxy evidence")
    catalog = {(c["id"], c["version"]): c for c in registry.list()}
    for rule in rules.values():
        component = catalog.get((rule["component_id"], rule["version"]))
        if component is None or component["kind"] != ComponentKind.ENHANCER:
            raise ValueError("routing rules must name a registered enhancer and exact version")
        if component["task_profiles"] and report["task_profile"] not in component["task_profiles"]:
            raise ValueError("routing component does not support the report task")
    seen, decisions = set(), []
    for failure in sorted(report["failures"], key=lambda f: (f["rank"], f["id"])):
        if failure["id"] in seen:
            raise ValueError("duplicate failure identity")
        seen.add(failure["id"])
        if (
            failure["affected_count"] != len(failure["sample_ids"])
            or failure["affected_count"] > failure["support"]
            or failure["support"] > report["sample_count"]
            or not math.isclose(
                failure["affected_fraction"], failure["affected_count"] / failure["support"]
            )
        ):
            raise ValueError("inconsistent failure support")
        rule = rules.get(failure["kind"])
        decisions.append(
            {
                "failure_id": failure["id"],
                "disposition": Disposition.PROPOSE if rule else Disposition.REVIEW,
                "reason_code": RoutingReason.MATCHED_EXPLICIT_RULE
                if rule
                else RoutingReason.NO_ROUTING_RULE,
                "component": deepcopy(rule) if rule else None,
                "selectors": deepcopy(failure.get("selectors", {})),
                "query_sample_ids": failure["sample_ids"][:],
            }
        )
    result = {
        "schema_version": SCHEMA_VERSION,
        "task_profile": report["task_profile"],
        "report_digest": digest(report),
        "rules_digest": digest(rules),
        "status": RoutingStatus.NEEDS_REVIEW
        if any(d["disposition"] == Disposition.REVIEW for d in decisions)
        else RoutingStatus.PROPOSED
        if decisions
        else RoutingStatus.NO_ACTION,
        "decisions": decisions,
    }
    check_json(result, outputs, "routing result")
    return result


def router_schemas() -> ComponentSchemas:
    """The routing kind's schemas, its request with ``ask`` (the run's answerer decides: park on a
    ``routing`` decision).
    """
    inputs, outputs = kind_schemas(ComponentKind.ROUTING)
    inputs = deepcopy(inputs)
    inputs["properties"]["ask"] = {"type": "boolean"}
    return ComponentSchemas(inputs, outputs)


class FailureRouter:
    """The router: with ``ask`` off, the explicit routing (unrouted kinds end in ``needs_review``);
    with ``ask`` on it always parks on a ``routing`` decision (the configured rules' routes are the
    recommendation), and the answer routes every reported kind down the configured paths.
    """

    descriptor = ComponentDescriptor(
        id=ComponentId.FAILURE_ROUTER,
        version=COMPONENT_VERSION,
        kind=ComponentKind.ROUTING,
        description="Map observed failures to enhancer proposals; asks when the run's answerer decides.",
    )
    schemas = router_schemas()

    def __init__(self, registry):
        self.registry = registry

    def _asked(self, request, report):
        """The routing ``Question`` over every reported kind and the configured paths."""
        kinds = sorted({failure["kind"] for failure in report["failures"]})
        paths = configured_paths(request)
        recommended = {"schema_version": SCHEMA_VERSION, "routes": default_routes(kinds, paths)}
        ask = DecisionAsk(
            DecisionPoint.ROUTING.value,
            routing_schema(kinds, paths),
            recommended,
            {"gaps": gap_shares(report)},
        )
        text = QUESTION.format(kinds=", ".join(kinds), paths=", ".join(p.value for p in paths))

        def within(answer):
            routes = check_routes(answer, kinds, paths)
            rules = {**request["rules"], **{k: deepcopy(request["paths"][p]) for k, p in routes.items()}}
            return route_failures(report, rules, self.registry)

        return Question(text, ask, within)

    def invoke_with_context(self, request, context):
        """Explicit routing; when the request asks, a parked ``routing`` decision then the answer's."""
        if context.decision is None and not request.get("ask"):
            return route_failures(request["report"], request["rules"], self.registry)
        return decide(request, context, self._asked(request, request["report"]))
