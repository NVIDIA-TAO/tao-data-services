# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attribute-group gap analysis verified by a VLM (Astra).

A query *fails* when its top-1 image violates an attribute the query asks for (decided from the images' attribute
metadata, not from "top-1 is not the paired image": a query such as "a blue top" is satisfied by many images). The
weak groups are ``(attribute, value)`` pairs; for each the analysis knows how many queries asked for it and how
many top-1 images violated it. The VLM then checks sampled failures: a violation is *confirmed* only when the claim is
true in the reference image and false in the retrieved one, which filters out metadata noise. A group's score is its
violation (``topk``) or its excess violations over the global rate (``budget``), times its confirmation rate shrunk
towards a prior. The report lists the weak groups as failure groups with the failing queries as their samples, in the
shape ``GapAnalyzer.analyze`` returns, so ``mine`` consumes it unchanged.

Request (``run``): ``rows`` and per-row ``predictions`` (``{"top": [image ids], "gt": [image ids]}``) of one dataset, its
``images`` folder, ``identity`` (``model``, ``task_profile``, ``protocol`` of the report) and optionally ``cache_path`` /
``seed_cache`` (the VLM verdict cache). A row carries ``sample_id``, ``image_id``, ``file_name``, ``caption``, ``query_type``,
optionally ``dataset``, ``requested`` (``{attribute: value | [values]}`` the caption asks for; a missing value is a
wildcard) and ``attributes`` (the same shape: what the row's image shows). Every decision value is a Job param.
"""
import logging
import os
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, ClassVar

from khai.core.cv.api import content_id
from khai.core.cv.api import COMPONENT_VERSION
from khai.core.cv.api import ProviderError
from khai.op.api import SCHEMA_VERSION
from khai.op.api import register

from khai_data_services.contracts import GAP_REPORT_KIND
from khai_data_services.ops.methods.gap_analysis import params
from khai_data_services.ops.methods.gap_analysis.astra.astra_client import (
    AstraClient,
    AstraError,
    AstraRateLimited,
)
from khai_data_services.ops.methods.gap_analysis.base import GapAnalysisMethod

# The Job's error code when the VLM endpoint still rate-limits the analysis after its retries: the gateway fails the plan
# and resumes it later (tao-khai's ``khai.core.cv.vocab.ErrorCode.VLM_RATE_LIMITED``, spelled out while the pinned
# tao-khai predates it).
VLM_RATE_LIMITED = "vlm_rate_limited"
LOG = logging.getLogger(__name__)
Group = tuple[str, str]                     # (attribute name, value)
QueryKey = tuple[str, str, str]             # (dataset, query type, caption)
FAILURE_KIND = "attribute.violation"
VERDICTS_DETAILED_KEY = "verdicts_detailed"   # the report's per-claim VLM rows; the analyze flow moves them to their own file
MAX_CLAIMS_PER_CALL = 8
RANKING_POLICY = ("astra-attribute: (excess) violations x VLM confirmation rate, shrunk towards a prior; ties by queries "
                  "asking for the group, then label")


def values_of(value: Any) -> frozenset[str]:
    """The values of one attribute entry: a scalar or a list; ``None`` and ``""`` are no value (a wildcard)."""
    items = value if isinstance(value, (list, tuple, set, frozenset)) else [value]
    return frozenset(str(item) for item in items if item is not None and str(item) != "")


def label(group: Group) -> str:
    """``attribute=value``."""
    return f"{group[0]}={group[1]}"


def claim(group: Group) -> str:
    """The plain-English claim shown to the VLM."""
    return f"{group[0]}: {group[1]}"


def cause_of(a: bool | None, b: bool | None) -> str:
    """The cause class of one checked failure from the VLM's two answers: ``unverifiable`` when either is unknown (hidden,
    tiny or too poor to judge), ``reference_label`` when the reference image does not show the claim (the query label is
    doubtful), ``retrieved_label`` when the retrieved image shows it too (review the metadata), else ``model_error``."""
    if a is None or b is None:
        return "unverifiable"
    if a is False:
        return "reference_label"
    return "retrieved_label" if b else "model_error"


def requested_groups(row: Mapping[str, Any]) -> list[Group]:
    """The groups a query row asks for (empty values are wildcards)."""
    return sorted((name, value) for name, entry in (row.get("requested") or {}).items() for value in values_of(entry))


def violated_groups(row: Mapping[str, Any], attributes: Mapping[str, Any]) -> list[Group]:
    """The requested groups the image does not satisfy (an attribute the image lacks counts as a violation)."""
    return [(name, value) for name, value in requested_groups(row) if value not in values_of(attributes.get(name))]


def query_key(row: Mapping[str, Any]) -> QueryKey:
    """The identity of a query: dataset, type and caption (one query may carry several rows)."""
    return str(row.get("dataset") or ""), str(row.get("query_type") or ""), str(row.get("caption") or "")


def failure_records(rows: Sequence[Mapping[str, Any]], predictions: Sequence[Mapping[str, Any] | None],
                    query_types: Sequence[str]) -> dict[str, Any]:
    """Classify every predicted query as satisfied or failed and count the group statistics.

    A query that carries several rows (same caption, different metadata) is satisfied when any row is; otherwise the
    closest row (fewest violations) is used. A query whose top-1 image has no attributes is skipped.
    """
    images, by_query, ranking = {}, defaultdict(list), {}
    for row, prediction in zip(rows, predictions):
        if row.get("attributes"):
            images.setdefault(str(row["image_id"]), row)
        if not query_types or row.get("query_type") in query_types:
            by_query[query_key(row)].append(row)
            if prediction and prediction.get("top") and prediction.get("gt"):
                ranking.setdefault(query_key(row), prediction)
    records, skipped = [], Counter()
    for key in sorted(by_query):
        prediction = ranking.get(key)
        if prediction is None:
            skipped["no_ranking"] += 1
            continue
        top, reference = str(prediction["top"][0]), str(prediction["gt"][0])
        if top not in images:
            skipped["top1_without_attributes"] += 1
            continue
        best, bad = None, None
        for row in by_query[key]:
            violated = violated_groups(row, images[top]["attributes"])
            if bad is None or len(violated) < len(bad):
                best, bad = row, violated
        requested = requested_groups(best)
        records.append({"key": key, "sample_id": str(best["sample_id"]), "top": top, "reference": reference,
                        "requested": requested, "violated": bad, "failed": bool(bad),
                        "hardness": len(bad) / max(1, len(requested))})
    n_req, n_viol = Counter(), Counter()
    for record in records:
        n_req.update(record["requested"])
        n_viol.update(record["violated"])
    return {"records": records, "n_req": n_req, "n_viol": n_viol, "images": images, "skipped": skipped}


def plan_calls(records: Sequence[Mapping[str, Any]], candidates: Sequence[Group], samples_per_group: int, max_calls: int,
               seed: str) -> list[dict[str, Any]]:
    """The failed queries to verify: up to ``samples_per_group`` per candidate group, round-robin, deduplicated."""
    rng, wanted = random.Random(seed), set(candidates)
    per_group = {}
    for group in candidates:
        failing = [r for r in records if r["failed"] and group in r["violated"]]
        rng.shuffle(failing)
        per_group[group] = failing[:samples_per_group]
    planned, seen, depth = [], set(), 0
    while len(planned) < max_calls and any(len(v) > depth for v in per_group.values()):
        for group in candidates:
            if len(planned) >= max_calls:
                break
            if len(per_group[group]) > depth and per_group[group][depth]["key"] not in seen:
                record = per_group[group][depth]
                seen.add(record["key"])
                claims = sorted(record["violated"], key=lambda g: (g not in wanted, g))[:MAX_CLAIMS_PER_CALL]
                planned.append({"record": record, "claims": claims})
        depth += 1
    return planned


def run_verification(client: AstraClient, planned: Sequence[Mapping[str, Any]], images: Mapping[str, Mapping[str, Any]],
                     image_dir: str, workers: int, detailed: list[dict[str, Any]] | None = None) -> dict[Group, dict[str, int]]:
    """Ask the VLM about each planned query; ``{group: {"decided", "confirmed"}}``. When ``detailed`` is a list, one row per
    checked claim is appended to it (the group, caption, cause, the VLM's ``a``, ``b``, ``reason`` and ``issue``, and the
    reference and retrieved image file names), undecided claims included. The first call runs alone, so an
    authentication, model or vision problem surfaces before the fan-out; too many failed calls abort the analysis, and so
    does the first call still rate-limited after its retries (``AstraRateLimited``: the calls not started are cancelled).
    """
    def path(image_id: str) -> str:
        return os.path.join(image_dir, str(images[image_id]["file_name"]))

    def one(job: Mapping[str, Any]) -> tuple[Mapping[str, Any], list[dict[str, bool | None]]]:
        record = job["record"]
        return job, client.verify(record["key"][2], [claim(g) for g in job["claims"]], path(record["reference"]),
                                  path(record["top"]), record["reference"], record["top"])

    tally = defaultdict(lambda: {"decided": 0, "confirmed": 0})
    if not planned:
        return tally
    results, failures = [one(planned[0])], 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(one, job) for job in planned[1:]]
        for future in futures:
            try:
                results.append(future.result())
            except AstraRateLimited:
                cancelled = sum(other.cancel() for other in futures)
                LOG.error("The VLM endpoint still rate-limits the gap analysis after the retries: %d of %d calls done, "
                          "%d cancelled", len(results), len(planned), cancelled)
                raise
            except AstraError:
                failures += 1
    if failures > max(2, 0.05 * len(planned)):
        raise AstraError(f"{failures}/{len(planned)} VLM calls failed; refusing to rank on partial data")
    for job, verdicts in results:
        for group, verdict in zip(job["claims"], verdicts):
            if detailed is not None:
                record = job["record"]
                detailed.append({"group": label(group), "caption": record["key"][2],
                                 "cause": cause_of(verdict["a"], verdict["b"]), "a": verdict["a"], "b": verdict["b"],
                                 "reason": verdict["reason"], "issue": verdict["issue"],
                                 "reference_image": str(images[record["reference"]]["file_name"]),
                                 "retrieved_image": str(images[record["top"]]["file_name"])})
            if verdict["a"] is None or verdict["b"] is None:
                continue   # the model could not tell: left out of the statistics
            tally[group]["decided"] += 1
            tally[group]["confirmed"] += bool(verdict["a"] and not verdict["b"])
    return tally


def rank_groups(stats: Mapping[str, Any], params: Mapping[str, Any], candidates: Sequence[Group],
                tally: Mapping[Group, Mapping[str, int]] | None, count: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(weak groups, every group)``. ``tally`` is ``None`` without verification (confirmation rate 1).

    The confirmation rate is shrunk towards the global rate (or, with ``attribute_prior_strength`` > 0, towards the
    group's attribute rate). ``budget`` scores the excess violations over the global rate, so a large group that is
    clearly worse than average outranks a tiny group whose few queries all failed, and a group no worse than average
    scores zero; ``topk`` scores the violation rate.
    """
    n_req, n_viol, budget = stats["n_req"], stats["n_viol"], params["selection"] == "budget"
    base_rate = sum(n_viol.values()) / max(1, sum(n_req.values()))
    decided = sum(t["decided"] for t in (tally or {}).values())
    prior = sum(t["confirmed"] for t in (tally or {}).values()) / decided if decided else 1.0
    per_attribute = defaultdict(lambda: [0, 0])
    for group, t in (tally or {}).items():
        per_attribute[group[0]][0] += t["decided"]
        per_attribute[group[0]][1] += t["confirmed"]

    def prior_of(name: str) -> float:
        strength = params["attribute_prior_strength"]
        if strength <= 0:
            return prior
        seen, confirmed = per_attribute[name]
        return (confirmed + strength * prior) / (seen + strength)

    rows, wanted = [], set(candidates)
    for group, n in n_req.items():
        if n < params["minimum_support"] or group[0] in params["excluded_attributes"]:
            continue
        rate, excess = n_viol[group] / n, n_viol[group] - n * base_rate
        t = (tally or {}).get(group, {"decided": 0, "confirmed": 0})
        confirm = (t["confirmed"] + params["prior_strength"] * prior_of(group[0])) / (t["decided"] + params["prior_strength"]) if tally is not None else 1.0
        eligible = group in wanted and (tally is None or not budget or confirm >= params["min_confirm"]) and (not budget or excess > 0)
        rows.append({"group": group, "attribute": group[0], "value": group[1], "label": label(group), "num_queries": n,
                     "num_violations": n_viol[group], "violation_rate": rate, "vlm_decided": t["decided"],
                     "vlm_confirmed": t["confirmed"], "confirm_rate": confirm, "attribute_prior": prior_of(group[0]),
                     "score": (max(0.0, excess) if budget else rate) * confirm if group in wanted else 0.0, "eligible": eligible})
    rows.sort(key=lambda r: (-(r["score"] if r["eligible"] else -1.0), -r["num_queries"], r["label"]))
    weak, per_name = [], Counter()
    for row in rows:
        if not row["eligible"] or (params["max_groups_per_attribute"] and per_name[row["attribute"]] >= params["max_groups_per_attribute"]):
            continue
        weak.append(row)
        per_name[row["attribute"]] += 1
        if len(weak) >= count:
            break
    return weak, rows


def candidate_groups(stats: Mapping[str, Any], params: Mapping[str, Any]) -> list[Group]:
    """The groups worth verifying, most violated first: all of them without verification, else the best
    ``candidate_groups`` (at least ``weak_group_count``). Raises ``ValueError`` when too few groups have the support.
    """
    n_req, n_viol, budget = stats["n_req"], stats["n_viol"], params["selection"] == "budget"
    eligible = [g for g, n in n_req.items() if n >= params["minimum_support"] and g[0] not in params["excluded_attributes"]]
    needed = 1 if budget else params["weak_group_count"]
    if len(eligible) < needed:
        raise ValueError(f"Only {len(eligible)} groups have >= {params['minimum_support']} queries; need {needed}. "
                         "Lower minimum_support or analyse more query types.")
    base = sum(n_viol.values()) / max(1, sum(n_req.values()))
    if budget:   # impact first
        ordered = sorted(eligible, key=lambda g: (-(n_viol[g] - n_req[g] * base), label(g)))
        ordered = [g for g in ordered if n_viol[g] > n_req[g] * base]
    else:
        ordered = sorted(eligible, key=lambda g: (-n_viol[g] / n_req[g], -n_req[g], label(g)))
    return ordered if not params["verify"] else ordered[:max(params["weak_group_count"], params["candidate_groups"] if budget else 3 * params["weak_group_count"])]


def report_failures(weak: Sequence[Mapping[str, Any]], stats: Mapping[str, Any], params: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Failure groups in score order: the failing queries that ask for each weak group (hardest first, then by id), at most
    ``rows_per_group`` per group and (``budget``) ``target_rows`` over all groups; a group left without a query is dropped.
    """
    budget, left, failures = params["selection"] == "budget", params["target_rows"], []
    for group in weak:
        failing = sorted((r for r in stats["records"] if r["failed"] and group["group"] in r["violated"]),
                         key=lambda r: (-r["hardness"], r["sample_id"]))
        ids = [r["sample_id"] for r in failing][:min(params["rows_per_group"], left) if budget else params["rows_per_group"]]
        if not ids:
            continue
        left -= len(ids)
        selector = group["label"]
        failures.append({"id": content_id("failure", [FAILURE_KIND, selector]), "kind": FAILURE_KIND, "slice": selector,
                         "support": group["num_queries"], "affected_count": group["num_violations"],
                         "affected_fraction": group["violation_rate"], "priority_score": group["score"], "sample_ids": ids,
                         "vlm": {"decided": group["vlm_decided"], "confirmed": group["vlm_confirmed"], "confirm_rate": group["confirm_rate"]}})
        if budget and left <= 0:
            break
    for rank, failure in enumerate(failures, 1):
        failure["rank"] = rank
    return failures


def rate_limited(error: AstraRateLimited, params: Mapping[str, Any]) -> ProviderError:
    """The Job's error for a VLM endpoint that still rate-limits the analysis: ``vlm_rate_limited``, retryable, with the
    model and what the endpoint asked for (no key, no prompt)."""
    details = {"model": params["model"], "retries": error.retries}
    if error.retry_after is not None:
        details["retry_after_seconds"] = error.retry_after
    return ProviderError(VLM_RATE_LIMITED, str(error), details, retryable=True)


@register("astra_attribute")
class AstraAttribute(GapAnalysisMethod):
    """Attribute-group failures ranked by impact and verified by a VLM (Astra) on sampled failures."""

    params_model = params.AstraAttribute
    # the gap analysis of a model whose rows carry attribute prompts (its manifest's traits)
    default_for: ClassVar[dict] = {"traits": ["attribute_prompts"]}
    defaults: ClassVar[dict] = {"selection": "budget", "minimum_support": 20, "weak_group_count": 4, "target_rows": 4096,
                              "rows_per_group": 256, "candidate_groups": 30, "samples_per_group": 20, "min_confirm": 0.2,
                              "prior_strength": 5.0, "attribute_prior_strength": 0.0, "max_groups_per_attribute": 0,
                              "excluded_attributes": [], "verify": True, "max_calls": 800, "workers": 8,
                              "model": "azure/openai/gpt-6-astra", "base_url": "https://inference-api.nvidia.com/v1",
                              "api_key_env": "NVIDIA_API_KEY", "max_output_tokens": 1024, "timeout_s": 180.0,
                              "image_side": 512}
    version = COMPONENT_VERSION

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The gap report of ``request`` (see the module docstring). Raises ``ValueError`` when no query can be matched to
        an image with attributes or no weak group is found, ``AstraError`` when the VLM cannot be reached, and a retryable
        ``ProviderError`` ``vlm_rate_limited`` when the VLM endpoint still rate-limits it after the retries.
        """
        params, rows = self.params, list(request["rows"])
        predictions = list(request.get("predictions") or [None] * len(rows))
        if len(predictions) != len(rows) or not rows:
            raise ValueError("Gap analysis needs one prediction per row")
        stats = failure_records(rows, predictions, request.get("query_types") or ())
        if not stats["records"]:
            raise ValueError("No predicted query could be matched to an image with attributes")
        candidates = candidate_groups(stats, params)
        tally, client, planned, detailed = None, None, [], []
        if params["verify"]:
            planned = plan_calls(stats["records"], candidates, params["samples_per_group"], params["max_calls"],
                                 f"astra-gap-{request.get('round', 1)}")
            client = AstraClient(params, request.get("cache_path"), request.get("seed_cache"))
            try:
                tally = run_verification(client, planned, stats["images"], str(request["images"]), params["workers"], detailed)
            except AstraRateLimited as error:
                raise rate_limited(error, params) from None
        count = len(candidates) if params["selection"] == "budget" else params["weak_group_count"]
        weak, groups = rank_groups(stats, params, candidates, tally, count)
        failures = report_failures(weak, stats, params)
        if not failures:
            raise ValueError("No weak groups were found; lower minimum_support or min_confirm")
        records = stats["records"]
        identity = request["identity"]
        samples = [{"sample_id": r["sample_id"], "hardness": r["hardness"], "bad": r["failed"],
                    "failures": [FAILURE_KIND] if r["failed"] else [], "evidence": {"violated": [label(g) for g in r["violated"]]},
                    "slices": {"attribute": sorted({label(g) for g in r["requested"]})}} for r in records]
        return {"schema_version": SCHEMA_VERSION, "kind": GAP_REPORT_KIND, **identity,
                "analyzer": f"{type(self).__module__}:{type(self).__qualname__}", "analyzer_version": self.version,
                "options": dict(params), "sample_count": len(samples), "bad_sample_count": sum(s["bad"] for s in samples),
                "samples": samples, "failures": failures, "ranking_policy": RANKING_POLICY,
                VERDICTS_DETAILED_KEY: detailed,
                "summary": {"queries": len(records), "failed_queries": sum(r["failed"] for r in records),
                            "skipped": dict(stats["skipped"]), "groups": len(groups), "candidate_groups": len(candidates),
                            "weak_groups": [{k: g[k] for k in ("label", "num_queries", "num_violations", "violation_rate", "vlm_decided",
                                                              "vlm_confirmed", "confirm_rate", "score")} for g in weak],
                            "vlm": {"model": params["model"], "verified": params["verify"], "planned_calls": len(planned),
                                    "calls_made": client.calls_made if client else 0, "cache_hits": client.cache_hits if client else 0}},
                "limitations": ["Failures are observed measurements, not causal explanations.",
                                "A violation counts as confirmed only when a VLM sees the claim in the reference and not in the retrieved image."]}
