# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic gap analysis: per-query retrieval metrics, attribute-group ranking and failing-query selection.

Ported from the PAS DEFT ``analyze_clip_inference_gaps`` with its two known defects fixed:

* the score of a group is the real metric over the group's own queries (the old fallback tiers inherited the
  dataset's metric, so the ranking only reflected dataset mix);
* the group key keeps the dataset and query type, ``(dataset, query_type, attribute)``, so "weak on CUHK_PEDES" is not
  widened to every dataset that mentions the attribute.

No ``khai`` imports: everything here is a pure function of rows and rankings.
"""
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from khai_data_services.ops.methods.gap_analysis.deterministic import keywords

DEPTH = 14                                   # the metrics' cut-off (Match@14, Zero@14, First@14)
METRICS = ("Rank-1", "Match@14", "Zero@14", "First@14")
HIGH_IS_WEAK = ("Zero@14", "First@14")       # for these a higher value is worse
Key = tuple[str, str, str]                   # (dataset, query type, attribute)
DEFAULTS = {"metric_name": "Rank-1", "min_num_queries": 100, "weak_attribute_topk": 4, "queries_per_slice": 256,
            "query_types": "", "max_rows_per_unique_text": 1, "max_rows_per_image": 1, "failed_only": True,
            "target_rows": 0}


def query_types_of(value: Any) -> frozenset[str]:
    """A ``query_types`` param (comma separated text or a list) as a set; empty means every type."""
    items = value.split(",") if isinstance(value, str) else (value or ())
    return frozenset(str(item).strip() for item in items if str(item).strip())


def label(key: Key) -> str:
    """``dataset / query_type / attribute`` (the failure's slice)."""
    return " / ".join(part for part in key if part)


def query_metrics(top: Sequence[Any], gt: Sequence[Any]) -> dict[str, float]:
    """The metrics of one ranked query: ``top`` the retrieved ids (best first), ``gt`` the relevant ids."""
    relevant = {str(item) for item in gt}
    flags = [str(item) in relevant for item in top][:DEPTH]
    correct = sum(flags)
    return {"Rank-1": 1.0 if flags and flags[0] else 0.0, "Match@14": correct / max(1, min(DEPTH, len(relevant))),
            "Zero@14": 1.0 if correct == 0 else 0.0, "First@14": float(next((i + 1 for i, ok in enumerate(flags) if ok), DEPTH + 1))}


def badness(metric: str, value: float) -> float:
    """``value`` of ``metric`` as a 0..1 score where higher is worse."""
    if metric == "Zero@14":
        return value
    if metric == "First@14":
        return (value - 1.0) / DEPTH
    return 1.0 - value


def is_failed(metric: str, measured: Mapping[str, float]) -> bool:
    """A query fails when nothing relevant is in its top 14 (``Zero@14``), else when its top-1 is not relevant."""
    return bool(measured["Zero@14"]) if metric == "Zero@14" else not measured["Rank-1"]


def query_records(rows: Sequence[Mapping[str, Any]], predictions: Sequence[Mapping[str, Any] | None], types: frozenset[str],
                  metric: str) -> tuple[list[dict[str, Any]], Counter]:
    """One record per evaluated query ``(dataset, query_type, caption)`` and the count of skipped rows by reason.

    ``rows`` carry ``sample_id``, ``caption`` and (optionally) ``dataset``, ``query_type``, ``role``, ``file_name`` /
    ``unique_name`` / ``image_path``; ``predictions`` is one ``{"top", "gt"}`` (or ``None``) per row. A row without a
    caption, a gallery row, or a row outside ``types`` is not a query. A query with several rows keeps the first.
    """
    if len(rows) != len(predictions):
        raise ValueError("Deterministic gap analysis needs one prediction per row")
    records, seen, skipped = [], set(), Counter()
    for row, prediction in zip(rows, predictions):
        caption = str(row.get("caption") or "").strip()
        qtype = str(row.get("query_type") or "").strip()
        if not caption or row.get("role") == "gallery" or (types and qtype not in types):
            skipped["not_a_query"] += 1
            continue
        key = (str(row.get("dataset") or "").strip(), qtype, caption)
        if key in seen:
            skipped["duplicate_query"] += 1
            continue
        if not prediction or not prediction.get("top") or not prediction.get("gt"):
            skipped["no_ranking"] += 1
            continue
        seen.add(key)
        measured = query_metrics(prediction["top"], prediction["gt"])
        records.append({"key": key, "sample_id": str(row["sample_id"]), "caption": caption, "norm": keywords.normalize(caption),
                        "dataset": key[0], "query_type": qtype, "attributes": keywords.attributes(caption), "measured": measured,
                        "failed": is_failed(metric, measured), "image": str(row.get("image_path") or row.get("unique_name")
                                                                            or row.get("file_name") or "")})
    return records, skipped


def group_stats(records: Sequence[Mapping[str, Any]], metric: str) -> list[dict[str, Any]]:
    """Every ``(dataset, query_type, attribute)`` group with its mean ``metric`` over its own queries, worst first."""
    sums = defaultdict(lambda: {"n": 0, "failed": 0, **{m: 0.0 for m in METRICS}})
    for record in records:
        for attribute in record["attributes"]:
            total = sums[(record["dataset"], record["query_type"], attribute)]
            total["n"] += 1
            total["failed"] += record["failed"]
            for name in METRICS:
                total[name] += record["measured"][name]
    groups = []
    for key, total in sums.items():
        value = total[metric] / total["n"]
        groups.append({"key": key, "label": label(key), "dataset": key[0], "query_type": key[1], "attribute": key[2],
                       "metric_name": metric, "metric_value": value, "num_queries": total["n"], "num_failed": total["failed"],
                       "failure_rate": total["failed"] / total["n"], "score": badness(metric, value)})
    groups.sort(key=lambda g: (-g["score"], -g["num_queries"], g["label"]))
    return groups


def weak_groups(groups: Sequence[Mapping[str, Any]], min_queries: int, topk: int) -> list[dict[str, Any]]:
    """The ``topk`` worst groups with at least ``min_queries`` queries (all of them when ``topk`` is 0)."""
    eligible = [g for g in groups if g["num_queries"] >= min_queries]
    return eligible[:topk] if topk else eligible


def select_queries(records: Sequence[Mapping[str, Any]], weak: Sequence[Mapping[str, Any]], budget: int, params: Mapping[str, Any]) -> dict[Key, list[dict[str, Any]]]:
    """The queries mined for each weak group: the worst first (lowest ``Match@14``, then id), a query going to the first
    weak group (by rank) with room that it belongs to. At most ``queries_per_slice`` per group, ``target_rows`` over all
    (0: no limit), ``max_rows_per_unique_text`` per caption and ``max_rows_per_image`` per image (0: no limit); with
    ``failed_only`` the queries the model already gets right are not selected.
    """
    chosen = {g["key"]: [] for g in weak}
    texts, images, total = Counter(), Counter(), 0
    limit = params["max_rows_per_unique_text"]
    image_limit = params["max_rows_per_image"]
    for record in sorted(records, key=lambda r: (r["measured"]["Match@14"], r["sample_id"])):
        if params["failed_only"] and not record["failed"]:
            continue
        if budget and total >= budget:
            break
        if limit and texts[record["norm"]] >= limit or image_limit and record["image"] and images[record["image"]] >= image_limit:
            continue
        for group in weak:
            key = group["key"]
            if (record["dataset"], record["query_type"]) != key[:2] or key[2] not in record["attributes"]:
                continue
            if params["queries_per_slice"] and len(chosen[key]) >= params["queries_per_slice"]:
                continue
            chosen[key].append(record)
            texts[record["norm"]] += 1
            images[record["image"]] += bool(record["image"])
            total += 1
            break
    return chosen


def applies(rows: Sequence[Mapping[str, Any]], measurements: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the deterministic method can analyse this evidence: some evaluable measurement carries a ranking (``top_ids``
    and ``gt_ids``) and every evaluable row has a caption (the groups are caption keywords). Otherwise the task's own
    gap analyzer runs.
    """
    evaluable = [(row, m) for row, m in zip(rows, measurements) if m.get("evaluable")]
    return (any(m.get("top_ids") and m.get("gt_ids") for _, m in evaluable)
            and all(str(row.get("caption") or "").strip() for row, _ in evaluable))


def measurement_predictions(measurements: Sequence[Mapping[str, Any]]) -> list[dict[str, Any] | None]:
    """The ranking of each row's query as ``{"top", "gt"}`` from the retrieval measurements (one per row, in row order):
    ``top_ids`` (nearest first) and ``gt_ids`` (the relevant items). ``None`` for a row that is not an evaluable query.
    ``ValueError`` when the evaluable measurements carry no ranking: score with ``trace_depth`` >= 1.
    """
    evaluable = [m for m in measurements if m.get("evaluable")]
    if evaluable and not any(m.get("top_ids") for m in evaluable):
        raise ValueError("gap_analysis.task_metrics (deterministic) needs the retrieval ranking in the measurements: set the "
                         "task scoring option trace_depth (>= 1)")
    return [{"top": list(m["top_ids"]), "gt": list(m["gt_ids"])} if m.get("evaluable") and m.get("top_ids") and m.get("gt_ids")
            else None for m in measurements]
