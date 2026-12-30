# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The router step of an Astra analysis: the root-cause ledger of a round, shared by the native ``analyze`` flow
(``flows``) and the analyzer component (``analysis``)."""

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai_data_services.ops.methods.gap_analysis.astra import discover_input, router
from khai_data_services.ops.methods.gap_analysis.astra.astra_attribute import rate_limited
from khai_data_services.ops.methods.gap_analysis.astra.astra_client import AstraClient, AstraError, AstraRateLimited

_LOGGER = logging.getLogger(__name__)


def route(report: Mapping[str, Any], detailed: list[dict[str, Any]], round_number: int, params: Mapping[str, Any],
            gap_options: Mapping[str, Any]) -> dict[str, Any]:
    """The router: the root-cause ledger after this round (from the gap report and the detailed VLM verdicts), with the next action the VLM suggests for each open cause: one more VLM
    call, text only, over the causes' model-error rates by round. It is skipped when the analysis does not verify (no
    VLM), no cause has a trend yet, or the mining pool is used less than ``gap_options.sdg_min_pool_used`` (every cause
    is then suggested ``mine``; ``gap_options.pool_used`` is the used share, given by the data gear). A failed advice
    call (``AstraError`` after its retries, not a rate limit) leaves the asked causes without a usable suggestion (action
    ``None``, source ``vlm_unusable``, the error as the reason) instead of failing the analysis: a round without advice
    mines."""
    previous, pool_used = _previous_ledger(gap_options), gap_options.get("pool_used")
    rule = fixed_rule(gap_options)
    inputs = router.advice_inputs(report, round_number, previous, pool_used, gap_options.get("sdg_min_pool_used"), detailed,
                                  rule)
    advice = {}
    if inputs["ask"] and params["verify"]:
        try:
            advice = AstraClient(params).advise(inputs["ask"], pool_used=pool_used)
        except AstraRateLimited as error:
            raise rate_limited(error, params) from None
        except AstraError as error:
            _LOGGER.warning("router advice failed, no suggestion this round: %s", error)
            reason = f"the advice call failed: {str(error)[:300]}"
            advice = {key: {"action": None, "reason": reason} for key in inputs["ask"]}
    return router.build(report, round_number, previous, router.suggestions_of(inputs, advice), pool_used, detailed,
                        rule)


def route_types(report: Mapping[str, Any], round_number: int, params: Mapping[str, Any],
                gap_options: Mapping[str, Any], taxonomy: Mapping[str, Any]) -> dict[str, Any]:
    """The router for a ``gap_analysis.astra_discover`` round: the ledger after this round with a cause per failure type of
    the report (its ``types``: those for a person, ``gap_action``, included, under ``review``), the round's ``set_aside``
    (the described failures that fit no type) and the round's ``taxonomy``, which the next round reuses (it reads it from
    ``gap_options.previous_ledger``) so a type keeps its name, and so its cause, across rounds. There are no per-claim
    verdict rows, so only the ``fixed_min_reduction`` rule can make a cause fixed."""
    ledger = route({**report, "failures": report["types"]}, [], round_number, {**params, "verify": True}, gap_options)
    ledger["taxonomy"] = dict(taxonomy)
    ledger["set_aside"] = {"round": round_number, "types": list(report.get("set_aside") or [])}
    return ledger


def previous_taxonomy(gap_options: Mapping[str, Any]) -> dict[str, Any] | None:
    """The taxonomy the last round's ledger carries (``gap_options.previous_ledger``), or None for a first round or a
    ledger an ``astra_attribute`` round wrote (which has none)."""
    ledger = _previous_ledger(gap_options)
    return dict(ledger["taxonomy"]) if ledger and ledger.get("taxonomy") else None


def route_discover(folder: Path, round_number: int, params: Mapping[str, Any], gap_options: Mapping[str, Any]) -> dict[str, Any]:
    """The router for a gap skill ``discover`` round: ``folder`` holds its ``gap_report.json``, ``taxonomy.json`` and
    ``descriptions.jsonl`` (see ``discover_input``). The ledger is the same as ``route``'s (a cause per taxonomy type; those
    the gap analysis marks ``review_labels`` or ``check_visibility`` are for a person), plus ``set_aside``: the round's
    types outside the taxonomy (``OTHER``, ``NEW``).
    There are no per-claim verdict rows, so only the ``fixed_min_reduction`` rule can make a cause fixed."""
    folder = Path(folder)
    raw = json.loads((folder / "gap_report.json").read_text())
    taxonomy = json.loads((folder / "taxonomy.json").read_text())
    descriptions = discover_input.read_jsonl((folder / "descriptions.jsonl").read_text())
    report, set_aside = discover_input.report_of(raw, taxonomy, descriptions)
    ledger = route(report, [], round_number, {**params, "verify": params.get("verify", True)}, gap_options)
    ledger["set_aside"] = {"round": round_number, "types": set_aside}
    return ledger


def fixed_rule(gap_options: Mapping[str, Any]) -> dict[str, Any] | None:
    """The rules that make a cause ``fixed``: ``fixed_min_reduction`` (the share its model-error rate must fall by since its
    first round) and/or ``fixed_min_decided`` with ``fixed_max_confirm_rate`` (both or neither: the verdicts' proof that a
    cause no longer in the report is gone). With none, no cause is ever fixed."""
    keys = ("min_decided", "max_confirm_rate", "min_reduction")
    named = {key: gap_options[f"fixed_{key}"] for key in keys if f"fixed_{key}" in gap_options}
    if ("min_decided" in named) != ("max_confirm_rate" in named):
        raise ValueError("fixed_min_decided and fixed_max_confirm_rate go together")
    return named or None


def _previous_ledger(gap_options: Mapping[str, Any]) -> dict[str, Any] | None:
    """The ledger the last round wrote (``gap_options.previous_ledger``: the ledger itself, as a Job reads it from its
    staged artifact, or the path of its file), or None for the first round."""
    saved = gap_options.get("previous_ledger")
    if not saved:
        return None
    return dict(saved) if isinstance(saved, Mapping) else json.loads(Path(saved).read_text())
