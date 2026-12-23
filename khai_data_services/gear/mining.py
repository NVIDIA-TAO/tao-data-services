# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The data gear's mining method, as the gear's decisions read it: which method the site mines
with, the fields an iteration never changes, the complete ``hybrid_mining`` params of an iteration
and the mine configuration contract of each method. Pure: every value arrives in the arguments.

* ``knn_embedding``: the annotated-pool neighbour selector on the embeddings the data carries.
* ``hybrid_mining``: the bound model's ``score.<model>`` Job saves the mining scores, this stack's
  ``select`` reads them; no row needs an embedding.
* ``deterministic_v2``: positive and contrast pool pairs for the attribute confusions of the analyzed
  gap report's lowest-AP queries; the bound model's ``embed.<model>`` Job embeds the pool captions.

``defaults`` is the gear's defaults as a layout decision receives them (``state.defaults``); what
its ``methods.mining`` holds is the contract ``decisions/layouts`` states.

A hybrid iteration's params are the run's resolved method parameters; ``exploration_fraction`` is 0
unless the binding's configuration has a prompt bank (``scoring.prompts``). They are checked as a
whole (``HybridMiningParams``: the similarities must hold together), so a run value
that does not fit refuses the workflow before any Job.
"""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from khai.core.cv.api import fail
from khai.core.cv.api import HybridMiningParams
from khai.core.cv.api import json_schema
from khai.core.cv.api import ErrorCode

from khai_data_services.contracts import MiningDeterministicV2, selector_schemas

MINING = "mining"  # the module whose method a site chooses (the ops declare it: ``ops/modules.py``)
KNN, HYBRID = "knn_embedding", "hybrid_mining"
DETERMINISTIC_V2 = "deterministic_v2"
# configuration fields an iteration never changes, by method
PINNED = {KNN: ("embedding_space", "chunk_size"), HYBRID: ("chunk_size",), DETERMINISTIC_V2: ()}
METHOD_NAMES = (KNN, HYBRID, DETERMINISTIC_V2)
METHODS = "methods"  # the defaults' section, and the first part of an error's path


def mining_method(defaults: Mapping[str, Any]) -> str:
    """The mining method every mine Job of the site runs (``methods.mining.default``)."""
    return defaults[METHODS][MINING]["default"]


def is_hybrid(defaults: Mapping[str, Any]) -> bool:
    """Whether the site mines with ``hybrid_mining``."""
    return mining_method(defaults) == HYBRID


def has_prompts(config: Mapping[str, Any]) -> bool:
    """Whether a binding's configuration holds a prompt bank (``scoring.prompts``) for exploration."""
    return (config.get("scoring") or {}).get("prompts") is not None


def _resolved_defaults(defaults: Mapping[str, Any]) -> Mapping[str, Any]:
    """The site's resolved ``hybrid_mining`` default params; ``unknown_method`` when the defaults
    carry none.
    """
    resolved = defaults[METHODS][MINING].get(HYBRID)
    if resolved is None:
        fail(
            ErrorCode.UNKNOWN_METHOD,
            f"No method {HYBRID!r} for module {MINING} in the gear's defaults",
            path=[METHODS, MINING, HYBRID],
        )
    return resolved


def hybrid_params(
    defaults: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    """Complete ``hybrid_mining`` params (see the module) for a binding whose configuration is
    ``config``; ``invalid_arguments`` when they do not hold together as a whole.
    """
    params = deepcopy(dict(_resolved_defaults(defaults)))
    if not has_prompts(config):
        params["exploration_fraction"] = 0.0
    try:
        return HybridMiningParams.check(params, f"params of {MINING}.{HYBRID}")
    except ValueError as error:
        fail(ErrorCode.INVALID_ARGUMENTS, str(error), path=[METHODS, MINING, HYBRID])


def configuration_schema(method: str, methods: Mapping[str, Any] | None) -> dict[str, Any]:
    """The mine configuration contract of ``method``: the described contract's schema when
    ``methods`` declares it (``capabilities.methods``), else this gear's neighbour configuration or
    ``HybridMiningParams``.
    """
    if method == KNN:
        return selector_schemas()[0]["properties"]["configuration"]
    contract = (methods or {}).get(f"{MINING}.{method}")
    if contract is not None:
        return deepcopy(contract["schema"])
    if method == HYBRID:
        return json_schema(HybridMiningParams)
    return json_schema(MiningDeterministicV2)


__all__ = [
    "DETERMINISTIC_V2",
    "HYBRID",
    "KNN",
    "METHODS",
    "METHOD_NAMES",
    "MINING",
    "PINNED",
    "configuration_schema",
    "has_prompts",
    "hybrid_params",
    "is_hybrid",
    "mining_method",
]
