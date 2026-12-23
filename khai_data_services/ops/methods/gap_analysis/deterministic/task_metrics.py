# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic attribute-group gap analysis from the retrieval measurements (no VLM, no model).

Every evaluated query is scored with its own ranking (Rank-1, Match@14, Zero@14, First@14); its caption is assigned to
keyword attribute groups (color, top/bottom clothing, shoes, accessories, hair/head, body/view/action, pattern/logo) and
the groups ``(dataset, query_type, attribute)`` are ranked by the mean metric over their own queries. The worst groups are
the report's failure groups; their samples are the failing queries, worst first (see ``groups``). The report has the shape
``astra_attribute`` returns, so ``mine`` consumes it unchanged.

Request (``run``): ``rows`` and per-row ``predictions`` (``{"top": [image ids], "gt": [image ids]}``, ``None`` for a row that
is not an evaluated query) of one dataset, ``identity`` (``model``, ``task_profile``, ``protocol`` of the report) and optionally
``query_types``. A row carries ``sample_id`` and ``caption`` (khai manifest rows and PAS eval pairs both work), optionally
``dataset``, ``query_type`` and ``role``. Every decision value is a Job param (``groups.DEFAULTS`` fills what the Job omits).
"""
from collections.abc import Mapping
from typing import Any, ClassVar

from khai.core.cv.api import content_id
from khai.core.cv.api import COMPONENT_VERSION
from khai.op.api import SCHEMA_VERSION
from khai.op.api import register

from khai_data_services.contracts import GAP_REPORT_KIND
from khai_data_services.ops.methods.gap_analysis import params
from khai_data_services.ops.methods.gap_analysis.base import GapAnalysisMethod
from khai_data_services.ops.methods.gap_analysis.deterministic import groups as gp

FAILURE_KIND = "attribute.weak_group"
RANKING_POLICY = ("task-metrics: attribute groups (dataset, query type, keyword attribute) ranked by the mean metric over their own "
                  "queries, worst first; ties by queries, then label")


@register("task_metrics")
class TaskMetrics(GapAnalysisMethod):
    """Weak attribute groups from the measured per-query ranking, deterministic."""

    params_model = params.TaskMetrics
    defaults: ClassVar[dict] = {"minimum_support": 1, "hardness_threshold": 0.0}
    version = COMPONENT_VERSION

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The gap report of ``request`` (see the module docstring). Raises ``ValueError`` when a row has no prediction slot,
        the metric is unknown, no query has a ranking or no group has ``min_num_queries`` queries.
        """
        params = {**gp.DEFAULTS, **self.params}
        metric = str(params["metric_name"])
        if metric not in gp.METRICS:
            raise ValueError(f"gap_analysis.task_metrics: metric_name must be one of {gp.METRICS}, not {metric!r}")
        rows = list(request["rows"])
        predictions = list(request.get("predictions") or [None] * len(rows))
        types = gp.query_types_of(request.get("query_types") or params["query_types"])
        records, skipped = gp.query_records(rows, predictions, types, metric)
        if not records:
            raise ValueError("No query has a ranking: score with trace_depth >= 1 (the measurements' top_ids / gt_ids)")
        everything = gp.group_stats(records, metric)
        weak = gp.weak_groups(everything, int(params["min_num_queries"]), int(params["weak_attribute_topk"]))
        if not weak:
            raise ValueError("No attribute group has min_num_queries queries; lower min_num_queries")
        chosen = gp.select_queries(records, weak, int(params["target_rows"]), params)
        failures = []
        for group in weak:
            picked = chosen[group["key"]]
            if not picked:
                continue
            failures.append({"id": content_id("failure", [FAILURE_KIND, group["label"]]), "kind": FAILURE_KIND,
                             "slice": group["label"], "support": group["num_queries"], "affected_count": group["num_failed"],
                             "affected_fraction": group["failure_rate"], "priority_score": group["score"],
                             "sample_ids": [r["sample_id"] for r in picked],
                             "metric": {"name": metric, "value": group["metric_value"]}})
        if not failures:
            raise ValueError("The weak groups have no failing query to mine; set failed_only to false or lower min_num_queries")
        for rank, failure in enumerate(failures, 1):
            failure["rank"] = rank
        selected = {r["sample_id"] for picked in chosen.values() for r in picked}
        samples = [{"sample_id": r["sample_id"], "hardness": 1.0 - r["measured"]["Match@14"], "bad": r["failed"],
                    "failures": [FAILURE_KIND] if r["failed"] else [], "evidence": {"selected": r["sample_id"] in selected,
                                                                                    **r["measured"]},
                    "slices": {"attribute": r["attributes"], "dataset": [r["dataset"]], "query_type": [r["query_type"]]}}
                   for r in records]
        return {"schema_version": SCHEMA_VERSION, "kind": GAP_REPORT_KIND, **request["identity"],
                "analyzer": f"{type(self).__module__}:{type(self).__qualname__}", "analyzer_version": self.version,
                "options": params, "sample_count": len(samples), "bad_sample_count": sum(s["bad"] for s in samples),
                "minimum_support": int(params["min_num_queries"]), "samples": samples, "failures": failures,
                "ranking_policy": RANKING_POLICY,
                "summary": {"queries": len(records), "failed_queries": sum(r["failed"] for r in records), "skipped": dict(skipped),
                            "groups": len(everything), "metric": metric, "selected_rows": len(selected),
                            "weak_groups": [{k: g[k] for k in ("label", "num_queries", "num_failed", "metric_value", "score")}
                                            for g in weak]},
                "limitations": ["Failures are observed measurements, not causal explanations.",
                                "Attribute groups are caption keywords, not verified image attributes."]}
