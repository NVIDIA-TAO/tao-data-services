# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEFT loop's history, one record per iteration: root causes, the action taken, its effect.
It is the data gear's part of a stage result (``gear.yaml`` ``result``: ``{"rounds": [...]}``),
which the ``data.result`` decision gives (``decisions/result``).

Built from a finished run's step results by step id, as the gear's workflows name them:
``baseline``, and per iteration ``N`` the steps ``i<N>_evaluate``, ``i<N>_gap``, ``i<N>_select``,
``i<N>_select_accumulate`` (the mine layout's accumulate Job), ``i<N>_train``, ``i<N>_best`` and
``i<N>_check``. Numbers are copied, counted or averaged, never judged; the records are bounded
(counts, the top confusions, a few example query ids per failure group).

A failure group (a gap analysis failure with a ``slice``, e.g. Astra's ``top outer type=shirt``)
carries the mean average precision of the queries it failed, before and after the iteration, and
the KPI change carries a 95% range from a paired bootstrap over the evaluable queries (fixed seed,
so it is reproducible).

Host-free: the caller gives the step results and ``read_json``, which reads the JSON value of an
artifact reference (an evaluation's per-query list, a selection's matches).
"""

import random
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

TOP_CONFUSIONS = 5
EXAMPLES = 3  # example query ids per failure group
BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED = 1000, 0
_ITERATION = re.compile(r"^i(\d+)_")

ReadJson = Callable[[Mapping[str, str]], Any]

_COUNT = {"anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}]}
_NUMBER = {"anyOf": [{"type": "number"}, {"type": "null"}]}
_SHARE = {"anyOf": [{"type": "object", "additionalProperties": {"type": "integer"}}, {"type": "null"}]}
_METRICS = {"type": "object", "additionalProperties": {"type": "number"}}
ROUND_SCHEMA = {
    "type": "object",
    "description": "One DEFT iteration: its root causes, the action taken, its effect and its cost "
    "(``gpu_seconds``, wall time x GPUs, and ``execution_seconds``, the time the plan's budget "
    "counts), with the gear decisions answered in it. Iteration 0 holds only the decisions outside "
    "an iteration.",
    "required": ["iteration", "baseline", "decisions"],
    "additionalProperties": False,
    "properties": {
        "iteration": {"type": "integer", "minimum": 0},
        "root_causes": {
            "type": "object",
            "required": ["failures", "top_confusions"],
            "properties": {
                "iteration": {"type": "integer", "minimum": 1},
                "dataset": {
                    "anyOf": [{"type": "object"}, {"type": "null"}],
                    "properties": {
                        "role": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "digest": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    },
                },
                "failures": {"type": "array", "items": {"type": "object", "required": ["kind"]}},
                "top_confusions": {"type": "array", "maxItems": TOP_CONFUSIONS, "items": {"type": "object"}},
            },
        },
        "action": {
            "type": "object",
            "required": ["seeds"],
            "properties": {
                "method": {},
                "min_similarity": _NUMBER,
                "max_samples": _COUNT,
                "top_k": _COUNT,
                "seeds": {"type": "integer", "minimum": 0},
                "selected": _COUNT,
                "similarity": {"anyOf": [{"type": "object", "required": ["min", "max"]}, {"type": "null"}]},
                "training_rows": _COUNT,
                "epochs": _COUNT,
            },
        },
        "effect": {
            "type": "object",
            "required": ["metric_before", "metric_after", "check"],
            "properties": {
                "metric_before": _METRICS,
                "metric_after": _METRICS,
                "miss_at_1_before": _SHARE,
                "miss_at_1_after": _SHARE,
                "seeds_fixed": _SHARE,
                "map_change": {"anyOf": [{"type": "object"}, {"type": "null"}]},
                "kept": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
                "check": {"type": "object", "required": ["reasons"]},
            },
        },
        "baseline": {
            "type": "object",
            "required": ["value", "metric", "evaluation"],
            "properties": {
                "value": _NUMBER,
                "metric": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "evaluation": {
                    "type": "object",
                    "required": ["step", "result"],
                    "properties": {"step": {"type": "string"}, "result": {}},
                },
            },
        },
        "cost": {"type": "object"},
        "decisions": {"type": "array", "items": {"type": "object"}},
    },
}
RESULT_SCHEMA = {
    "type": "object",
    "description": "The data gear's part of a stage result: the DEFT history, one entry per round.",
    "properties": {
        "rounds": {"type": "array", "items": ROUND_SCHEMA},
        "baseline": {
            "type": "object",
            "required": ["value", "metric", "evaluation"],
            "properties": {
                "value": _NUMBER,
                "metric": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "evaluation": {"type": "object"},
            },
        },
    },
}


@dataclass(frozen=True)
class Run:
    """A finished run as the history reads it: its step ``results`` by step id, ``read_json`` for
    the artifacts they reference, the gear ``decisions`` answered in it and ``usage``, the run's
    GPU-seconds by step id (a round's ``cost``; None without it). ``kpi_metric`` is the KPI the
    run optimized (None when the request names none); ``step_refs`` maps a step's id to its
    stored result's reference (a round record's ``baseline.evaluation``); ``execution`` is each
    step's time as the plan's budget counts it (see ``_cost``).
    """

    results: Mapping[str, Any]
    read_json: ReadJson
    decisions: Sequence[Mapping[str, Any]] = ()
    usage: Mapping[str, float] | None = None
    kpi_metric: str | None = None
    step_refs: Mapping[str, Any] = MappingProxyType({})
    execution: Mapping[str, float | None] | None = None

    def step(self, iteration: int, name: str) -> Mapping[str, Any]:
        """The result of step ``i<iteration>_<name>``; empty when the run has none."""
        return self.results.get(f"i{iteration}_{name}") or {}

    def before(self, iteration: int) -> Mapping[str, Any]:
        """The evaluation an iteration starts from: the baseline, or the earlier iteration's kept one."""
        if iteration == 1:
            return self.results.get("baseline") or {}
        return self.step(iteration - 1, "best").get("evaluation") or {}


def iteration_records(run: Run) -> list[dict[str, Any]]:
    """One record per iteration of the run: ``root_causes``, ``action``, ``effect``, ``cost`` (its
    steps' ``gpu_seconds``, wall time x GPUs, from ``usage`` by step id, and their
    ``execution_seconds``, the time their GPU Jobs ran as the plan's budget counts it, from
    ``execution`` by step id; see ``_cost``) and the gear ``decisions`` answered in it (matched by
    their step's ``i<N>_`` prefix); decisions outside an iteration (e.g. the baseline's) come first,
    as iteration 0.
    """
    iterations = sorted({int(m.group(1)) for key in run.results if (m := _ITERATION.match(key))})
    baseline = _baseline(run)
    records = [
        {"baseline": dict(baseline), **_record(n, run), "cost": _cost(n, run.usage, run.execution)}
        for n in iterations
    ]
    outside = [dict(d) for d in run.decisions if not _ITERATION.match(str(d.get("step", "")))]
    return (
        [{"iteration": 0, "baseline": dict(baseline), "decisions": outside}, *records]
        if outside
        else records
    )


def _baseline(run: Run) -> dict[str, Any]:
    """The stage's baseline every round is measured against: the baseline evaluation step's KPI
    value, the KPI metric's name and a reference to that step's stored result (``baseline`` is
    the id the workflows give the baseline evaluate step; its metrics are read when the run has
    none).
    """
    metrics = (run.results.get("baseline") or {}).get("metrics") or {}
    return {
        "value": metrics.get(run.kpi_metric) if run.kpi_metric else None,
        "metric": run.kpi_metric,
        "evaluation": {"step": "baseline", "result": run.step_refs.get("baseline")},
    }


def _record(n: int, run: Run) -> dict[str, Any]:
    """Iteration ``n``'s record."""
    queries_before = _queries(run.before(n), run.read_json)
    queries_after = _queries(run.step(n, "evaluate"), run.read_json)
    gap = run.step(n, "gap")
    analysis = gap.get("gap_report") or {}
    failures = gap.get("failures", [])
    provenance = run.step(n, "select").get("provenance") or {}
    seeds = provenance.get("query_sample_ids") or []
    return {
        "iteration": n,
        "root_causes": {
            "iteration": n,
            "dataset": _gap_dataset(gap),
            "failures": [_failure(f, queries_before, queries_after) for f in failures],
            # A nonzero hardness threshold counts a different population from the analyzer's
            # failure groups, which include every positive observation.
            "failed_queries": analysis.get("bad_sample_count") if not analysis.get("threshold") else None,
            "analyzed_queries": gap.get("sample_count"),
            "failed_map": {
                "before": _mean_ap(seeds, queries_before),
                "after": _mean_ap(seeds, queries_after),
            },
            "grouped_queries": _grouped_count(failures),
            "top_confusions": _confusions(queries_before),
        },
        "action": _action(n, run),
        "effect": _effect(n, run, (queries_before, queries_after)),
        "decisions": [dict(d) for d in run.decisions if str(d.get("step", "")).startswith(f"i{n}_")],
    }


def _gap_dataset(gap: Mapping[str, Any]) -> dict[str, Any] | None:
    """The dataset the round's gap report is about, ``{role, digest}``: the report's own ``dataset``
    (new reports), else the analyzed request's context; None when the step result names neither.
    """
    dataset = dict((gap.get("gap_report") or {}).get("dataset") or {})
    if not dataset:
        context = gap.get("context") or {}
        dataset = {"role": context.get("dataset_role"),
                   "digest": (context.get("dataset") or {}).get("sha256")}
    return dataset if any(dataset.values()) else None


def _action(n: int, run: Run) -> dict[str, Any]:
    """What iteration ``n`` did: how it mined, how much it selected and what it trained on."""
    provenance = run.step(n, "select").get("provenance") or {}
    similarities = _similarities(provenance.get("selection"), run.read_json)
    return {
        "method": provenance.get("method"),
        "min_similarity": (provenance.get("policy") or {}).get("min_similarity"),
        "max_samples": (provenance.get("policy") or {}).get("max_samples"),
        "top_k": (provenance.get("policy") or {}).get("top_k"),
        "seeds": len(provenance.get("query_sample_ids") or []),
        "selected": run.step(n, "select").get("count"),
        "similarity": (
            {"min": min(similarities), "max": max(similarities)} if similarities else None
        ),
        "training_rows": run.step(n, "select_accumulate").get("count"),
        "epochs": (run.step(n, "train").get("provenance") or {}).get("epochs"),
    }


def _effect(n: int, run: Run, queries: tuple) -> dict[str, Any]:
    """What iteration ``n`` changed; ``queries``: the per-query lists before and after it."""
    queries_before, queries_after = queries
    seeds = (run.step(n, "select").get("provenance") or {}).get("query_sample_ids") or []
    check = run.step(n, "check")
    return {
        "metric_before": dict(run.before(n).get("metrics", {})),
        "metric_after": dict(run.step(n, "evaluate").get("metrics", {})),
        "miss_at_1_before": _misses(queries_before),
        "miss_at_1_after": _misses(queries_after),
        "seeds_fixed": _fixed(seeds, queries_after),
        "map_change": _map_change(queries_before, queries_after),
        "kept": run.step(n, "best").get("accepted"),
        "check": {"cause": check.get("cause"), "reasons": check.get("reasons", [])},
    }


def _failure(
    failure: Mapping[str, Any], before: list[dict[str, Any]] | None, after: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """A gap analysis failure: its kind and counts; a group's (``slice``) also its id, label, a few
    example query ids and the mean AP of the queries it failed, before and after the iteration."""
    entry = {
        "kind": failure["kind"],
        "failing": failure.get("affected_count"),
        "of": failure.get("support"),
    }
    if failure.get("slice") is None:
        return entry
    ids = list(failure.get("sample_ids") or [])
    return {
        **entry,
        "id": failure.get("id"),
        "group": failure["slice"],
        "examples": ids[:EXAMPLES],
        "group_map": {"before": _mean_ap(ids, before), "after": _mean_ap(ids, after), "of": len(ids)},
    }


def _grouped_count(failures: Sequence[Mapping[str, Any]]) -> int | None:
    """Size of the union of failure groups, when their counts and IDs determine it."""
    groups = [f for f in failures if f.get("slice") is not None]
    if len(groups) == 1:
        return groups[0]["affected_count"]
    grouped = set()
    for group in groups:
        ids = set(group.get("sample_ids") or ())
        if len(ids) != group["affected_count"]:
            return None
        grouped.update(ids)
    return len(grouped)


def _ap(queries: list[dict[str, Any]] | None) -> dict[str, float]:
    """Average precision by query id, of the evaluable queries that report one."""
    return {
        q["sample_id"]: float(q["average_precision"])
        for q in queries or ()
        if q.get("evaluable") and isinstance(q.get("average_precision"), (int, float))
    }


def _mean_ap(ids: Sequence[str], queries: list[dict[str, Any]] | None) -> float | None:
    by_id = _ap(queries)
    values = [by_id[i] for i in ids if i in by_id]
    return sum(values) / len(values) if values else None


def _map_change(
    before: list[dict[str, Any]] | None, after: list[dict[str, Any]] | None
) -> dict[str, Any] | None:
    """The mean AP change over the queries evaluated both times, with the half-width of its 95% range
    (percentile bootstrap of the paired differences)."""
    first, second = _ap(before), _ap(after)
    diffs = [second[i] - first[i] for i in first if i in second]
    if not diffs:
        return None
    draw = random.Random(BOOTSTRAP_SEED)
    means = sorted(sum(draw.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(BOOTSTRAP_SAMPLES))
    low, high = means[int(0.025 * BOOTSTRAP_SAMPLES)], means[int(0.975 * BOOTSTRAP_SAMPLES) - 1]
    return {"change": sum(diffs) / len(diffs), "ci95": (high - low) / 2, "of": len(diffs)}


def _cost(
    n: int, usage: Mapping[str, float] | None, execution: Mapping[str, float | None] | None
) -> dict[str, float | None]:
    """Iteration ``n``'s GPU-seconds and execution seconds, each the sum over its ``i<n>_`` steps; None
    without its mapping, or when one of its steps is unknown (None)."""
    return {"gpu_seconds": _steps_total(n, usage), "execution_seconds": _steps_total(n, execution)}


def _steps_total(n: int, by_step: Mapping[str, float | None] | None) -> float | None:
    if by_step is None:
        return None
    seconds = [value for step, value in by_step.items() if step.startswith(f"i{n}_")]
    return None if any(value is None for value in seconds) else sum(seconds)


def _queries(evaluation: Mapping[str, Any], read_json: ReadJson) -> list[dict[str, Any]] | None:
    """The evaluation's per-query list, or None when it has none or it cannot be read."""
    reference = evaluation.get("predictions")
    if not reference:
        return None
    try:
        queries = read_json(reference)
    except (OSError, ValueError):
        return None
    return queries if isinstance(queries, list) else None


def _missed(query: Mapping[str, Any]) -> bool:
    """Whether an evaluable query missed at rank 1."""
    return bool(query.get("evaluable")) and not query.get("recall_at_1")


def _misses(queries: list[dict[str, Any]] | None) -> dict[str, int] | None:
    """How many evaluable queries missed at rank 1, of how many."""
    if queries is None:
        return None
    evaluable = [q for q in queries if q.get("evaluable")]
    return {"missed": sum(map(_missed, evaluable)), "of": len(evaluable)}


def _confusions(queries: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """The most frequent (identity, nearest identity) pairs among the missed queries."""
    pairs = Counter((q.get("identity"), q.get("nearest_identity")) for q in queries or () if _missed(q))
    return [
        {"identity": identity, "confused_with": nearest, "count": count}
        for (identity, nearest), count in pairs.most_common(TOP_CONFUSIONS)
    ]


def _fixed(seeds: Sequence[str], queries: list[dict[str, Any]] | None) -> dict[str, int] | None:
    """How many of the iteration's seed queries hit at rank 1 afterwards."""
    if not seeds or queries is None:
        return None
    hit = {q["sample_id"] for q in queries if q.get("evaluable") and q.get("recall_at_1")}
    return {"fixed": sum(seed in hit for seed in seeds), "of": len(seeds)}


def _similarities(reference: Any, read_json: ReadJson) -> list[float]:
    """The similarities of a selection's matches; none when it has no readable matches."""
    if not reference:
        return []
    try:
        matches = read_json(reference).get("matches", [])
    except (OSError, ValueError, AttributeError):
        return []
    return [m["similarity"] for m in matches if isinstance(m.get("similarity"), (int, float))]


__all__ = ["RESULT_SCHEMA", "ROUND_SCHEMA", "Run", "iteration_records"]
