# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The router of an Astra gap analysis: from the round's gap analysis output to the root-cause ledger.

Input: the round's gap report (the weak groups with their query and violation counts) and the VLM evidence the analysis
wrote beside it (``astra_verdicts_detailed.jsonl``, one row per checked claim). Output: the root-cause ledger, the failure
groups of every round in one file, with the action suggested for each open cause. The detailed rows are the source of a
group's VLM counts (decided, confirmed); the report has the counts of queries and violations that the rows do not carry.

Each ``gap_analysis.astra_attribute`` run adds its round to the ledger of the rounds before it
(``gap_options.previous_ledger``: the file the last round wrote) and writes the whole ledger beside the VLM verdicts
(``root_cause_ledger.json``). The rounds are the facts; the causes are derived from them each time, so a rerun of a
round replaces that round and the ledger cannot drift.

A *failure group* is an ``(attribute, value)`` pair of the report's weak groups. It is a *cause* (``RC-nn``, kept across
rounds) in the ledger's words: only the weak groups the analysis kept, with the VLM's confirmation counted in its
``model_error_rate`` (the share of the queries asking for the group whose top-1 image is a VLM-confirmed model error:
the violation rate times the confirmation rate). A cause is ``fixed`` only when it is gone: the latest round no
longer finds it and the detailed VLM verdicts of that round prove it (at least ``min_decided`` decided claims of the
group, of which at most ``max_confirm_rate`` are confirmed model errors; the Job's ``fixed_min_decided`` and
``fixed_max_confirm_rate``, and with no rule nothing is ever fixed). Every other cause is ``open``, found or not: one the
latest round does not find keeps its last figures and is routed like the found ones. An open cause carries the analysis's ``suggestion`` for the next round: ``mine`` or
``generate`` (``generate`` when mining did not lower its model-error rate enough), asked of the VLM from the cause's
rates by round (``astra_client.AstraClient.advise``; ``source`` ``vlm``). A cause with a single round has no trend to read:
its suggestion is ``mine`` (``source`` ``first_round``), the first thing to try. A suggestion the VLM did not answer
usably has no action (``source`` ``vlm_unusable``): it is never filled in. The data gear only carries the suggestion out.

Generating data is only worth its cost once mining has used much of the pool. The Job may name ``sdg_min_pool_used`` (the
share of the mining pool already selected, 0 to 1) and gives the round's ``pool_used`` (the data gear knows the pool and
what it has mined); while ``pool_used`` is below it every open cause is suggested ``mine`` (``source``
``pool_below_threshold``) and the VLM is not asked. This is a rule in code, not in the prompt. A threshold without a
``pool_used`` is an error: SDG is never allowed by default.

A group missing from the latest report may have fallen out of the analysis's ranking or sampling rather than been fixed,
so absence alone never makes a cause ``fixed``.
"""
from collections.abc import Mapping, Sequence
from typing import Any

SCHEMA_VERSION = "khai.root-cause-ledger.v1"
LEDGER_FILE = "root_cause_ledger.json"


def evidence_of(detailed: Sequence[Mapping[str, Any]] | None) -> dict[str, dict[str, int]]:
    """The VLM counts by group label from the detailed verdict rows: ``{group: {"decided", "confirmed"}}``. A row the VLM
    could not decide (no ``cause``) is not counted; ``confirmed`` rows have ``cause`` ``model_error``."""
    counts: dict[str, dict[str, int]] = {}
    for row in detailed or ():
        if row.get("a") is None or row.get("b") is None:
            continue
        count = counts.setdefault(row["group"], {"decided": 0, "confirmed": 0})
        count["decided"] += 1
        count["confirmed"] += row.get("cause") == "model_error"
    return counts


def attempt_of(failure: Mapping[str, Any], round_number: int,
               evidence: Mapping[str, Mapping[str, int]] | None = None) -> dict[str, Any]:
    """One round's figures of a report failure group: the violation and confirmation rates and their product. The VLM
    counts come from ``evidence`` (see ``evidence_of``) when it has the group, else from the report's ``vlm``."""
    vlm = dict(failure.get("vlm") or {})
    vlm.update((evidence or {}).get(failure["slice"], {}))
    violation = failure["affected_fraction"]
    confirm = vlm.get("confirm_rate", 1.0)
    attempt = {"round": round_number, "queries": failure["support"], "violations": failure["affected_count"],
               "violation_rate": violation, "vlm_decided": vlm.get("decided", 0), "vlm_confirmed": vlm.get("confirmed", 0),
               "confirm_rate": confirm, "model_error_rate": violation * confirm, "verified": bool(vlm.get("decided"))}
    if failure.get("gap_action"):     # the gap analysis itself says this group is not a model error to mine for
        attempt["gap_action"] = failure["gap_action"]
    if failure.get("task_groups"):    # a group that is not an attribute group (astra_discover's failure type): the
        attempt["task_groups"] = list(failure["task_groups"])   # attribute groups its queries violate, for generating
    return attempt


def _round_of(report: Mapping[str, Any], round_number: int, suggestions: Mapping[str, Mapping[str, Any]] | None,
              pool_used: float | None = None, evidence: Mapping[str, Mapping[str, int]] | None = None) -> dict[str, Any]:
    summary = report.get("summary") or {}
    return {"round": round_number, "queries": summary.get("queries"), "failed_queries": summary.get("failed_queries"),
            "pool_used": pool_used, "evidence": {name: dict(count) for name, count in (evidence or {}).items()},
            "groups": {failure["slice"]: attempt_of(failure, round_number, evidence) for failure in report["failures"]},
            "suggestions": {name: dict(suggestion) for name, suggestion in (suggestions or {}).items()}}


def _trend(attempts: Sequence[Mapping[str, Any]]) -> dict[str, float | None] | None:
    """The last attempt's model-error rate against the attempt before it, or None with fewer than two attempts."""
    if len(attempts) < 2:
        return None
    before, after = attempts[-2]["model_error_rate"], attempts[-1]["model_error_rate"]
    return {"before": before, "after": after, "change": after - before,
            "relative_change": (after - before) / before if before else None}


REVIEW_REASONS = {
    "review_labels": "Most sampled failures look like label or evaluation errors, not model errors: review the labels. "
                     "Not confirmed by a person.",
    "check_visibility": "Too little evidence to tell what went wrong (unclear): check the images. Not confirmed by a person."}
FIXED_KEYS = frozenset({"min_decided", "max_confirm_rate", "min_reduction"})


def check_rule(rule: Mapping[str, Any] | None) -> None:
    """Raise ``ValueError`` for a fixed rule that is not made of ``min_decided`` (int >= 1) with ``max_confirm_rate`` (0 to
    1), both or neither, and/or ``min_reduction`` (above 0, at most 1); at least one rule is needed."""
    if rule is None:
        return
    proof = {"min_decided", "max_confirm_rate"} & set(rule)
    if not rule or set(rule) - FIXED_KEYS or (proof and len(proof) != 2):
        raise ValueError("The fixed rule is min_decided with max_confirm_rate and/or min_reduction")
    if proof and (rule["min_decided"] < 1 or not 0 <= rule["max_confirm_rate"] <= 1):
        raise ValueError("The fixed rule needs min_decided (>= 1) and max_confirm_rate (0 to 1)")
    if "min_reduction" in rule and not 0 < rule["min_reduction"] <= 1:
        raise ValueError("The fixed rule needs min_reduction above 0 and at most 1")


def _proved_gone(name: str, entry: Mapping[str, Any], rule: Mapping[str, Any] | None) -> bool:
    """Whether the round's detailed verdicts show the group's model errors gone: enough decided claims, few confirmed."""
    count = (entry.get("evidence") or {}).get(name)
    return bool(rule and "min_decided" in rule and count and count["decided"] >= rule["min_decided"]
                and count["confirmed"] <= rule["max_confirm_rate"] * count["decided"])


def _reduced(attempts: Sequence[Mapping[str, Any]], rule: Mapping[str, Any] | None) -> bool:
    """Whether the model-error rate has fallen by more than ``min_reduction`` of its first value (the baseline) since."""
    if not rule or "min_reduction" not in rule or len(attempts) < 2:
        return False
    baseline = attempts[0]["model_error_rate"]
    return bool(baseline) and (baseline - attempts[-1]["model_error_rate"]) / baseline > rule["min_reduction"]


def causes_of(rounds: Sequence[Mapping[str, Any]], rule: Mapping[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """The causes the rounds show: ``RC-nn`` in order of first appearance, with their attempts, status and trend. A cause
    is ``fixed`` when its model-error rate has fallen by more than the rule's ``min_reduction`` since its first round, or when the
    latest round does not find it and its detailed verdicts prove it gone (see ``rule``); a fixed cause that rises again is
    open again, as the status is worked out from every round each time."""
    causes: dict[str, dict[str, Any]] = {}
    keys: dict[str, str] = {}
    for entry in rounds:
        for name, attempt in entry["groups"].items():
            key = keys.setdefault(name, f"RC-{len(keys) + 1:02d}")
            cause = causes.setdefault(key, {"name": name, "found_in": entry["round"], "attempts": []})
            cause["attempts"].append(attempt)
    latest = rounds[-1]["round"] if rounds else None
    for cause in causes.values():
        last = cause["attempts"][-1]["round"]
        cause["last_seen"] = last
        review = cause["attempts"][-1].get("gap_action")
        gone = not review and last != latest and _proved_gone(cause["name"], rounds[-1], rule)
        reduced = not review and _reduced(cause["attempts"], rule)
        cause["status"] = "review" if review else "fixed" if gone or reduced else "open"
        if cause["status"] == "fixed":   # a fall past ``min_reduction`` since the baseline wins: it is measured
            cause["fixed_by"] = "reduction" if reduced else "verdicts"
        cause["checked_in_latest"] = (rounds[-1].get("evidence") or {}).get(cause["name"]) if last != latest else None
        cause["trend"] = _trend(cause["attempts"])
        if review:   # for a person: never mined or generated for, never fixed by a fall in its rate
            cause["suggestion"] = {"action": review, "source": "gap_skill", "reason": REVIEW_REASONS[review]}
        else:
            cause["suggestion"] = rounds[-1].get("suggestions", {}).get(cause["name"]) if cause["status"] == "open" else None
    return causes


def summary_of(causes: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    """How many causes were found, are fixed, are still open and are for a person to review (``review``: the gap analysis
    says the failures are not model errors), and how many open ones the analysis suggests to mine and
    to generate for (``unsuggested``: open causes without a usable suggestion)."""
    status = [cause["status"] for cause in causes.values()]
    actions = [(cause["suggestion"] or {}).get("action") for cause in causes.values() if cause["status"] == "open"]
    return {"found": len(status), "fixed": status.count("fixed"), "open": status.count("open"),
            "review": status.count("review"), "mine": actions.count("mine"), "generate": actions.count("generate"),
            "unsuggested": actions.count(None)}


def advice_inputs(report: Mapping[str, Any], round_number: int, previous: Mapping[str, Any] | None = None,
                  pool_used: float | None = None, min_pool_used: float | None = None,
                  detailed: Sequence[Mapping[str, Any]] | None = None,
                  rule: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """What the suggestions are made from, for the causes the latest round finds: ``{"first": {name: suggestion},
    "ask": {id: {"name", "rates"}}}``. ``first`` holds the causes suggested ``mine`` without asking the VLM: those with
    one round of history and, while ``pool_used`` is below ``min_pool_used``, all of them; ``ask`` holds the ones with a
    trend, for the VLM, each with its ``(round, rate)`` list. Raises ``ValueError`` for a ``min_pool_used`` without a
    ``pool_used`` or a share outside 0 to 1."""
    if min_pool_used is not None and pool_used is None:
        raise ValueError("sdg_min_pool_used is set but the Job gives no pool_used")
    if any(share is not None and not 0 <= share <= 1 for share in (pool_used, min_pool_used)):
        raise ValueError("pool_used and sdg_min_pool_used are shares of the pool, between 0 and 1")
    closed = min_pool_used is not None and pool_used < min_pool_used
    causes = build(report, round_number, previous, detailed=detailed, rule=rule)["causes"]
    first, ask = {}, {}
    for key, cause in causes.items():
        if cause["status"] != "open":
            continue
        if closed:
            first[cause["name"]] = {"action": "mine", "source": "pool_below_threshold",
                                    "reason": f"pool used {pool_used:.0%}, below {min_pool_used:.0%}: mining first"}
        elif cause["trend"] is None:
            first[cause["name"]] = {"action": "mine", "reason": "first round: no trend yet", "source": "first_round"}
        else:
            ask[key] = {"name": cause["name"], "rates": [(a["round"], a["model_error_rate"]) for a in cause["attempts"]]}
    return {"first": first, "ask": ask}


def suggestions_of(inputs: Mapping[str, Any], advice: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The round's suggestions by group name: ``inputs``' first-round ones and the VLM's ``advice`` for the others (an
    answer without an action keeps ``action`` ``None`` and ``source`` ``vlm_unusable``)."""
    suggestions = dict(inputs["first"])
    for key, group in inputs["ask"].items():
        if key in advice:
            answer = advice[key]
            suggestions[group["name"]] = {"action": answer["action"], "reason": answer["reason"],
                                          "source": "vlm" if answer["action"] else "vlm_unusable"}
    return suggestions


def build(report: Mapping[str, Any], round_number: int, previous: Mapping[str, Any] | None = None,
          suggestions: Mapping[str, Mapping[str, Any]] | None = None, pool_used: float | None = None,
          detailed: Sequence[Mapping[str, Any]] | None = None, rule: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The ledger after ``round_number``: the ``previous`` ledger's rounds (a later or equal round is replaced) and this one,
    with the round's ``suggestions`` (``{group name: {"action", "reason", "source"}}``) and ``pool_used``; ``detailed`` are
    the round's detailed VLM verdict rows and ``rule`` the fixed rule (see ``causes_of``).

    Raises ``ValueError`` for a previous ledger of another or a newer schema.
    """
    if previous is not None and previous.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"The previous ledger has schema {previous.get('schema_version')!r}; expected {SCHEMA_VERSION!r}")
    check_rule(rule)
    kept = [entry for entry in (previous or {}).get("rounds", []) if entry["round"] < round_number]
    rounds = [*kept, _round_of(report, round_number, suggestions, pool_used, evidence_of(detailed))]
    causes = causes_of(rounds, rule)
    return {"schema_version": SCHEMA_VERSION, "model": report.get("model"), "task_profile": report.get("task_profile"),
            "protocol": report.get("protocol"), "latest_round": round_number, "summary": summary_of(causes),
            "rounds": rounds, "causes": causes}
