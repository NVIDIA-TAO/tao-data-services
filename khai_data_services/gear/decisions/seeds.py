# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a ``hybrid_mining`` round starts from (component ``data.mine.seeds``), as a pure rule: the
proxy samples the gap report's failures name, and the pool samples the earlier rounds mined.

A model stack's ``score`` Job takes both as plain lists (``query_sample_ids``, ``exclude``), and a
build entry can only copy a value or follow a path into one, so the mine layout adds this rule
before the ``score`` entry. It answers no decision point and never asks.

Input (``DecisionCall.input``): ``{"schema_version", "report", "exclude"}`` - the gap report (its
``failures``, ranked, each with its ``sample_ids``) and the ids trained on so far, one list per
round (the engine's ``trained`` run state). Output (the ``decision``): ``{"schema_version",
"count", "query_sample_ids", "exclude"}`` - the failures' samples in rank order and the trained
ids in round order, each id once; ``count`` is the number of queries (0 stops the round).
"""

from collections.abc import Iterable, Mapping
from typing import Any

from khai.core.cv.api import SCHEMA_VERSION
from khai.core.cv.api import decided

COMPONENT = "data.mine.seeds"
_IDS = {"type": "array", "items": {"type": "string", "minLength": 1}}
INPUT_SCHEMA = {
    "type": "object",
    "required": ["schema_version", "report", "exclude"],
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "report": {
            "type": "object",
            "description": "The gap report; only its failures' sample ids are read.",
            "required": ["failures"],
            "properties": {
                "failures": {
                    "type": "array",
                    "items": {"type": "object", "required": ["sample_ids"], "properties": {"sample_ids": _IDS}},
                }
            },
        },
        "exclude": {
            "type": "array",
            "description": "The pool sample ids trained on so far, one list per round.",
            "items": _IDS,
        },
    },
}
OUTPUT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "count", "query_sample_ids", "exclude"],
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "count": {"type": "integer", "minimum": 0},
        "query_sample_ids": {**_IDS, "uniqueItems": True},
        "exclude": {**_IDS, "uniqueItems": True},
    },
}


def _each_once(groups: Iterable[Iterable[str]]) -> list[str]:
    """The ids of ``groups`` in order, each once."""
    return list(dict.fromkeys(sample_id for group in groups for sample_id in group))


def mining_seeds(request: Mapping[str, Any]) -> dict[str, Any]:
    """The seeds of one round (see the module): the failing proxy samples and the mined pool samples."""
    queries = _each_once(failure["sample_ids"] for failure in request["report"]["failures"])
    return {
        "schema_version": SCHEMA_VERSION,
        "count": len(queries),
        "query_sample_ids": queries,
        "exclude": _each_once(request["exclude"]),
    }


def decide_seeds(call: Any) -> dict[str, Any]:
    """``data.mine.seeds`` as a decision. The call's ``answer`` and ``ask`` play no part."""
    seeds = mining_seeds(call.input)
    return decided(seeds, f"{seeds['count']} failing proxy samples seed mining; {len(seeds['exclude'])} excluded")


__all__ = ["COMPONENT", "INPUT_SCHEMA", "OUTPUT_SCHEMA", "decide_seeds", "mining_seeds"]
