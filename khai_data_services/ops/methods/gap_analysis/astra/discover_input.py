# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The router's input from the gap skill's ``discover`` mode: ``taxonomy.json``, ``descriptions.jsonl`` and the report.

``discover`` lets the VLM define the failure types (one taxonomy, reused by every round) and describe a stratified sample
of the failing queries. Its ``gap_report.json`` counts over that *sample*: ``support`` and ``affected_count`` are sample
sizes, so they must never be read as query counts. The population figures are in each failure's ``vlm_type``
(``estimated_failures``, weighted by stratum) and in ``priority_score`` (the estimated failures times the weighted share of
model errors). This module turns the three files into the report the router reads:

* one failure group per taxonomy type, named by the type's taxonomy name (the name is the cause's identity across rounds,
  so a round must reuse the first round's taxonomy);
* ``support`` = the evaluable queries (``sample_count``), ``affected_count`` = ``estimated_failures``, and the VLM confirm
  rate = ``priority_score / estimated_failures``, so the cause's model-error rate is ``priority_score / queries``;
* a type whose action is not ``mine`` (``review_labels``: the labels look wrong; ``check_visibility``: not enough to tell) is
  still a cause, but carries that action as ``gap_action``: the router never mines or generates for it and never calls it
  fixed (its model-error rate is 0 by construction, so the report shows its rate of all failures);
* a type outside the taxonomy (``OTHER``, ``NEW``: no stable identity) is returned apart, in ``set_aside``, and never
  becomes a cause.

The three files are cross-checked: the taxonomy names every type the report names, and the descriptions assign the same
number of samples to each type as the report counts. A mismatch is an error, not a guess.
"""
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

MINE = "mine"
OUTSIDE = ("OTHER", "NEW")   # the types a round can have outside its taxonomy


def read_jsonl(text: str) -> list[dict[str, Any]]:
    """The rows of a JSONL text, blank lines skipped."""
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def report_of(raw: Mapping[str, Any], taxonomy: Mapping[str, Any],
              descriptions: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The router's report and the ``set_aside`` types, from a ``discover`` report, its taxonomy and its descriptions.

    Raises ``ValueError`` for a report that is not a ``discover`` one, a type the taxonomy does not define, or descriptions
    that do not match the report's counts."""
    if raw.get("kind") != "khai.gap-report" or not str(raw.get("analyzer", "")).startswith("gap_skill.discover"):
        raise ValueError("not a gap skill discover report (expected analyzer 'gap_skill.discover:<task>')")
    names = {entry["id"]: entry["name"] for entry in taxonomy.get("types", [])}
    queries = raw["sample_count"]
    counted = Counter(row["type"] for row in descriptions)
    groups, set_aside = [], []
    for failure in raw["failures"]:
        kind = failure["vlm_type"]
        type_id = kind["id"]
        name = names.get(type_id)
        if name is None and type_id not in OUTSIDE:
            raise ValueError(f"type {type_id} is not in the taxonomy: a round must reuse the first round's taxonomy")
        if name is not None and name != failure["slice"]:
            raise ValueError(f"type {type_id} is {failure['slice']!r} in the report and {name!r} in the taxonomy")
        if counted[type_id] != failure["affected_count"]:
            raise ValueError(f"type {type_id}: the report counts {failure['affected_count']} samples, "
                             f"the descriptions {counted[type_id]}")
        estimated = kind["estimated_failures"]
        if name is None:
            set_aside.append({"id": type_id, "name": failure["slice"], "action": kind["action"], "estimated_failures": estimated,
                              "causes": dict(kind["causes"])})
            continue
        causes = kind["causes"]
        decided = causes["model_error"] + causes["label_error"]
        confirm = failure["priority_score"] / estimated if estimated else 0.0
        group = {"slice": name, "support": queries, "affected_count": estimated, "affected_fraction": estimated / queries,
                 "vlm": {"decided": decided, "confirmed": causes["model_error"], "confirm_rate": confirm}}
        if kind["action"] != MINE:
            group["gap_action"] = kind["action"]
        groups.append(group)
    summary = raw["summary"]
    return {"failures": groups, "summary": {"queries": queries, "failed_queries": summary["failing"]},
            "model": taxonomy.get("model"), "task_profile": raw.get("task"), "protocol": "gap_skill.discover"}, set_aside
