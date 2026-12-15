# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The router step of an Astra analysis: the root-cause ledger of a round, shared by the native ``analyze`` flow
(``flows``) and the analyzer component (``analysis``)."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai_data_services.ops.methods.gap_analysis.astra import router
from khai_data_services.ops.methods.gap_analysis.astra.astra_attribute import rate_limited
from khai_data_services.ops.methods.gap_analysis.astra.astra_client import AstraClient, AstraRateLimited


def route(report: Mapping[str, Any], detailed: list[dict[str, Any]], round_number: int, params: Mapping[str, Any],
            gap_options: Mapping[str, Any]) -> dict[str, Any]:
    """The router: the root-cause ledger after this round (from the gap report and the detailed VLM verdicts), with the next action the VLM suggests for each open cause: one more VLM
    call, text only, over the causes' model-error rates by round. It is skipped when the analysis does not verify (no
    VLM), no cause has a trend yet, or the mining pool is used less than ``gap_options.sdg_min_pool_used`` (every cause
    is then suggested ``mine``; ``gap_options.pool_used`` is the used share, given by the data gear)."""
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
    return router.build(report, round_number, previous, router.suggestions_of(inputs, advice), pool_used, detailed,
                        rule)


def fixed_rule(gap_options: Mapping[str, Any]) -> dict[str, Any] | None:
    """The rule that makes a cause ``fixed`` (``fixed_min_decided`` and ``fixed_max_confirm_rate``, both or neither: with
    neither, no cause is ever fixed)."""
    named = {key: gap_options[f"fixed_{key}"] for key in ("min_decided", "max_confirm_rate") if f"fixed_{key}" in gap_options}
    if named and len(named) != 2:
        raise ValueError("fixed_min_decided and fixed_max_confirm_rate go together")
    return named or None


def _previous_ledger(gap_options: Mapping[str, Any]) -> dict[str, Any] | None:
    """The ledger the last round wrote (``gap_options.previous_ledger``), or None for the first round."""
    saved = gap_options.get("previous_ledger")
    return json.loads(Path(saved).read_text()) if saved else None
