# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The layouts of the ``route`` and ``mine`` steps (components ``data.route.layout`` and
``data.mine.layout``), as pure rules: from the step's options and the plan state it reads, the
step's ``build`` list and the gear's updated run state. Neither rule asks or answers a decision
point.

A ``build`` template cannot say these two steps, so they are code:

* ``route`` adds two Jobs. The first settles the iteration's settings
  (``decide.iteration.settings``): its ``method`` and ``configuration`` come from the site's
  mining method (complete ``hybrid_mining`` params are computed here and checked as a whole),
  ``epochs`` is asked only for a model that takes an epoch count. The second routes the failures
  (``route.failures``): one rule per routed failure kind, the kinds read from the binding or from
  ``routed_kinds`` (``invalid_workflow`` for a kind the task does not report).
* ``mine`` lays out the Jobs of the site's mining method, its ``configuration`` by whether a
  ``route`` step settled the iteration's settings, and writes one held-out dataset per
  ``heldout`` role. ``knn_embedding`` is one Job: the neighbour selector on the report and its
  routing. ``hybrid_mining`` is three, since the model's half and the selection run in two images
  and exchange files: the round's seeds (``data.mine.seeds``: the failing proxy samples and the
  pool samples mined before, as lists), the bound model's ``score`` on the accepted checkpoint
  (``{$operation: score}``, in the model's image; its result's ``scores`` are the three score
  files, which the slot ``mining_scores`` then holds) and this stack's selection from this
  round's files (``select.annotated.mining-scores``). Either way the selecting Job is the step's
  own: it gives ``selection`` and records its new sample ids in the engine's ``trained`` list,
  which the next round's pool check and mining exclude; a last Job (``select.accumulated``) joins
  the mined selection with the earlier iterations'.

What the layout sends the bound model's ``score`` (``SCORE_REQUEST_SCHEMA``; the model stack's
``score`` flow reads the same names): ``checkpoint``, ``dataset`` (the query role's snapshot),
``pool`` and ``options``: ``query_sample_ids``, ``policy`` (the iteration's complete
``hybrid_mining`` params) and ``exclude`` (pool sample ids, one flat list). Its result holds
``scores``: ``{document, candidates, queries}``, the references ``select`` reads.

A ``knn_embedding`` site needs every proxy and pool row to carry an embedding in the policy's
space. No build entry can ask for that check (an entry's ``prepare`` names a component and adds a
step to every round of the run), so the ``mine`` layout asks for it beside the list: its
``prepare`` is one ``check_embeddings`` dataset-service Job on the snapshots of the ``query`` and
``pool`` roles, in the policy's ``embedding_space``. The engine runs it when the graph is built,
before it lays out the entries, once per build for the same payload. ``hybrid_mining`` needs no
embeddings: its layout has no ``prepare`` key.

The layout never chooses a space. tao-khai pins an ``embedding_space`` a policy leaves out in the
run's settings when the plan is compiled (``runner/staging``: the one space the staged embedding
roles carry), so ``options.policy`` arrives with it. A policy that still has none - the key left
out or null: one staging does not pin, as a policy that is no workflow setting - is refused by the
input schema: the decide Job fails ``schema_violation``, nothing is laid out and no check is
asked for. A role ``query`` or ``pool`` names that the run does not stage is ``missing_datasets``.

Input (``DecisionCall.input``): ``{"schema_version", "step_id", "options", "state"}``; each rule
requires only what it reads (``ROUTE_INPUT_SCHEMA``, ``MINE_INPUT_SCHEMA``) and allows the rest:

====================================  ===========================================================
``step_id``                           the step's id (a helper Job is ``<step id>_<suffix>``)
``options.routed_kinds``              ``route``: the kinds routed without a decision, or null
``options.only_kinds``                ``route``: the only kinds routed at all, or null
``options.heldout``                   ``mine``: the held-out dataset roles
``options.policy``                    ``hybrid_mining``: the workflow's selection policy; ``mine``
                                      with any other method: its ``embedding_space``
``options.query``, ``options.pool``   ``mine``, but for ``hybrid_mining``: the roles it checks
``state.datasets``                    ``mine``, but for ``hybrid_mining``: role -> its snapshot
``state.binding.failure_kinds``       ``route``: the failure kinds the task reports
``state.binding.supports_epochs``     ``route``: whether the bound model takes an epoch count
``state.binding.config``              ``hybrid_mining`` only: a prompt bank lets it explore
``state.defaults.methods.mining``     the site's mining method and params (the contract below)
``state.iteration_settings``          ``mine``: this gear's state, null until a ``route`` step ran
====================================  ===========================================================

The contract of ``state.defaults.methods.mining``, which the engine fills:
``{"default": <method>, "<method>": <resolved default params>}`` - the method every mine Job of
the site runs and, under each method's name, its default params resolved (the described
contract's defaults with the site's values on top). ``gear/mining`` reads it.

Output (the ``decision``): ``{"schema_version", "build", "state"}`` and, from ``mine`` but for
``hybrid_mining``, ``prepare``: ``[{"operation": "check_embeddings", "options": {"datasets":
[<query snapshot>, <pool snapshot>], "space": <embedding space>}}]``, the options of the Job
tao-khai's ``prepare_mine`` sends. ``state`` carries names ``gear.yaml`` declares; each holds
where a later step finds a value, ``{"slot", "step"}`` (the slot that holds the reference and the
id of the step that gives it):

* ``route``: ``iteration_settings``, the slot its settings Job gives. ``mine`` reads its
  ``configuration`` and a train step its ``epochs``.
* ``mine``: ``selection_source``, the slot its accumulate Job gives: every sample mined so far. A
  train step that trains on mined samples trains on this slot; it neither joins nor records.

Everything else the entries need is a reference the engine resolves: ``$slot``, ``$dataset``,
``$option``, ``$setting``, ``$state`` (the engine's ``round``, ``rounds``, ``kept``, ``trained``),
``$step`` and ``$operation``. Whether a decision Job may ask is the engine's (the Job's ``ask``),
so no request carries it.
"""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from khai.core.cv.api import SCHEMA_VERSION
from khai.core.cv.api import fail
from khai.core.cv.api import decided
from khai.core.cv.api import MiningScoreRequest
from khai.core.cv.api import json_schema
from khai.core.cv.api import COMPONENT_VERSION, ErrorCode, Operation, Slot

from khai_data_services.contracts import RoutingStatus
from khai_data_services.gear.decisions import iteration, routing, seeds
from khai_data_services.gear.mining import (
    DETERMINISTIC_V2,
    HYBRID,
    KNN,
    METHODS,
    MINING,
    hybrid_params,
    is_hybrid,
    mining_method,
)
from khai_data_services.gear.names import (
    EMBED_CAPABILITY,
    MINE,
    SCORE_CAPABILITY,
    StopCause,
)

ROUTE_COMPONENT = "data.route.layout"
MINE_COMPONENT = "data.mine.layout"
ACCUMULATE_COMPONENT = "select.accumulated"  # this stack's Job component (``ops/selections``)
SCORED_SELECTOR = "select.annotated.mining-scores"
DET_V2_SELECTOR = "select.annotated.deterministic-v2"  # this stack's Job component (``ops/mining``)
# the gear's run state (gear.yaml ``state``) and the slots its pointers name
SETTINGS_STATE = "iteration_settings"
SELECTION_SOURCE_STATE = "selection_source"
SETTINGS_SLOT = "iteration_settings"
EMBEDDINGS_SLOT = "proxy_embeddings"  # the evaluation the round analyzes gave them (tao-khai's slot)
ACCUMULATED_SLOT = "accumulated_selection"
SETTINGS_ENTRY = "settings"  # the id suffix of the settings Job, and its ``{$step: ...}`` name
ACCUMULATE_ENTRY = "accumulate"  # the id suffix of the accumulate Job
SEEDS_ENTRY = "seeds"  # the id suffix of the seeds Job, and its ``{$step: ...}`` name
SCORE_ENTRY = "score"  # the id suffix of the bound model's score Job
SCORES_SLOT = "mining_scores"  # the score files a ``hybrid_mining`` round's score Job saved
QUERY_SAMPLE_IDS = "query_sample_ids"  # a score Job's option: the failing proxy sample ids
TRAINED = "trained"  # the engine's run-state list of the sample ids trained on, one list per round

Layout = Mapping[str, Any]  # a layout decision's input

# What the settings decision sees of the run; a slot no step gave yet is left out.
EVIDENCE = {
    "report": {"$slot": "report"},
    "evaluation": {"$slot": Slot.EVALUATION.value, "optional": True},
    "accepted": {"$slot": Slot.ACCEPTED.value, "optional": True},
    "kept": {"$state": "kept"},
    "selected": {"$slot": "selection", "optional": True, "path": ["count"]},
}
ROUTE_STOPS = [
    {
        "path": ["status"],
        "equals": RoutingStatus.NEEDS_REVIEW.value,
        "cause": StopCause.ROUTING_REQUIRES_REVIEW,
    },
    {
        "path": ["status"],
        "equals": RoutingStatus.NO_ACTION.value,
        "cause": StopCause.NO_PROXY_FAILURES,
    },
]
MINE_STOPS = [{"path": ["count"], "equals": 0, "cause": StopCause.NO_UNUSED_TRAINING_CANDIDATES}]
SEEDS_STOPS = [{"path": ["count"], "equals": 0, "cause": StopCause.NO_PROXY_FAILURES}]

POINTER = {
    "type": "object",
    "description": "Where a later step finds a value: the slot that holds its reference and the "
    "id of the step that gives the slot.",
    "additionalProperties": False,
    "required": ["slot", "step"],
    "properties": {
        "slot": {"type": "string", "minLength": 1},
        "step": {"type": "string", "minLength": 1},
    },
}
MINING_DEFAULTS = {
    "type": "object",
    "description": '{"default": <method>, "<method>": <resolved default params>}: the site\'s '
    "mining method and, under each method's name, its resolved default params.",
    "required": ["default"],
    "properties": {"default": {"enum": [KNN, HYBRID, DETERMINISTIC_V2]}},
    "additionalProperties": {"type": "object"},
}
DEFAULTS = {
    "type": "object",
    "required": [METHODS],
    "properties": {
        METHODS: {"type": "object", "required": [MINING], "properties": {MINING: MINING_DEFAULTS}}
    },
}
BINDING = {
    "type": "object",
    "properties": {
        "failure_kinds": {"type": "array", "items": {"type": "string", "minLength": 1}},
        "supports_epochs": {"type": "boolean"},
        "config": {"type": "object"},
    },
}
# Hybrid mining reads the binding's prompt-bank context, never a second set of method parameters.
HYBRID_READS = {
    "if": {
        "properties": {
            "state": {
                "properties": {
                    "defaults": {
                        "properties": {
                            METHODS: {
                                "properties": {MINING: {"properties": {"default": {"const": HYBRID}}}}
                            }
                        }
                    }
                }
            }
        }
    },
    "then": {
        "properties": {
            "state": {"required": ["binding"], "properties": {"binding": {"required": ["config"]}}},
        }
    },
}
_ROLE = {"type": "string", "minLength": 1}
DATASET_READS = {
    "properties": {
        "state": {
            "required": ["datasets"],
            "properties": {
                "datasets": {
                    "type": "object",
                    "description": "Dataset role -> its snapshot reference.",
                    "additionalProperties": {"type": "object"},
                }
            },
        },
    }
}
EMBEDDING_READS = deepcopy(DATASET_READS)
EMBEDDING_READS["properties"]["state"]["required"] = ["datasets", "snapshots"]
_DET_V2_READS = deepcopy(HYBRID_READS)
for _part in _DET_V2_READS["if"]["properties"]["state"]["properties"]["defaults"]["properties"].values():
    _part["properties"]["default"] = {"const": DETERMINISTIC_V2}
MINE_READS = {**HYBRID_READS, "else": {"if": _DET_V2_READS["if"], "then": DATASET_READS,
                                      "else": EMBEDDING_READS}}
# What the mine layout asks the engine to run before it lays out the entries.
EMBEDDINGS_CHECK = {
    "type": "object",
    "description": "One check_embeddings dataset-service Job: every row of the query and the "
    "pool snapshot carries a vector in the policy's embedding space.",
    "additionalProperties": False,
    "required": ["operation", "options"],
    "properties": {
        "operation": {"const": Operation.CHECK_EMBEDDINGS.value},
        "options": {
            "type": "object",
            "additionalProperties": False,
            "required": ["datasets", "space"],
            "properties": {
                "datasets": {
                    "type": "array",
                    "description": "The query role's snapshot reference, then the pool role's.",
                    "minItems": 2,
                    "maxItems": 2,
                    "items": {"type": "object"},
                },
                "snapshots": {"type": "object", "additionalProperties": {"type": "object"}},
                "space": {"type": "string", "minLength": 1},
            },
        },
    },
}
PREPARE = {
    "type": "array",
    "description": "The dataset-service Jobs the engine runs when the graph is built, before it "
    "lays out the entries. Left out for hybrid_mining, which needs no embeddings.",
    "minItems": 1,
    "maxItems": 1,
    "items": EMBEDDINGS_CHECK,
}
# What the mine layout sends the bound model's ``score`` (the request of ``score.<model>``).
SCORE_REQUEST_SCHEMA = json_schema(MiningScoreRequest)
ENTRY = {
    "type": "object",
    "description": "One build entry, in tao-khai's build grammar (one Job the step adds).",
    "additionalProperties": False,
    "required": ["request"],
    "anyOf": [{"required": ["component"]}, {"required": ["capability", "of"]}],
    "properties": {
        "id": {"type": "string", "minLength": 1},
        "component": {"anyOf": [{"type": "string", "minLength": 1}, {"type": "object"}]},
        "capability": {"type": "string", "minLength": 1},
        "of": {"const": "bound_model"},
        "request": {"type": "object"},
        "when": {},
        "stop_if": {"type": "array", "items": {"type": "object"}},
        "give": {"type": "object", "additionalProperties": {"type": "array"}},
        "record": {"type": "object", "additionalProperties": {"type": "array"}},
        "prepare": {"type": "object"},
    },
}


def _input_schema(
    options: Mapping[str, Any], state: Mapping[str, Any], reads: Mapping[str, Any]
) -> dict[str, Any]:
    """A layout's input schema: the envelope around what the rule reads of ``options`` and of
    ``state`` (each a JSON Schema), and what it reads besides by the site's mining method
    (``reads``); everything else is allowed.
    """
    return {
        "type": "object",
        "required": ["schema_version", "step_id", "options", "state"],
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "step_id": {"type": "string", "minLength": 1},
            "options": deepcopy(dict(options)),
            "state": deepcopy(dict(state)),
        },
        "allOf": [deepcopy(dict(reads))],
    }


def _output_schema(name: str, besides: Mapping[str, Any]) -> dict[str, Any]:
    """A layout's decision schema: the build list, the one state name it sets (``name``) and the
    optional parts it may return ``besides`` (each a JSON Schema, by key).
    """
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["schema_version", "build", "state"],
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            **deepcopy(dict(besides)),
            "build": {"type": "array", "minItems": 1, "items": deepcopy(ENTRY)},
            "state": {
                "type": "object",
                "description": "The gear's run state this step sets (gear.yaml state).",
                "additionalProperties": False,
                "required": [name],
                "properties": {name: deepcopy(POINTER)},
            },
        },
    }


ROUTE_INPUT_SCHEMA = _input_schema(
    {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "routed_kinds": {
                "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]
            },
            "only_kinds": {
                "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]
            },
        },
    },
    {
        "type": "object",
        "required": ["binding", "defaults"],
        "properties": {
            "binding": {**deepcopy(BINDING), "required": ["failure_kinds", "supports_epochs"]},
            "defaults": deepcopy(DEFAULTS),
        },
    },
    {
        **HYBRID_READS,
        "else": {"properties": {"state": {
            "required": ["snapshots"], "properties": {"snapshots": {"type": "object"}}
        }}},
    },
)
ROUTE_OUTPUT_SCHEMA = _output_schema(SETTINGS_STATE, {})
MINE_INPUT_SCHEMA = _input_schema(
    {
        "type": "object",
        "additionalProperties": False,
        "required": ["heldout", "query", "pool"],
        "properties": {
            "heldout": {"type": "array", "items": {"type": "string", "minLength": 1}},
            "query": _ROLE,
            "pool": _ROLE,
        },
    },
    {
        "type": "object",
        "required": ["defaults"],
        "properties": {
            "binding": deepcopy(BINDING),
            "defaults": deepcopy(DEFAULTS),
            SETTINGS_STATE: {"anyOf": [deepcopy(POINTER), {"type": "null"}]},
        },
    },
    MINE_READS,
)
MINE_OUTPUT_SCHEMA = _output_schema(SELECTION_SOURCE_STATE, {"prepare": PREPARE})


def routed_kinds(request: Layout) -> tuple[str, ...]:
    """The failure kinds the route step routes without a decision: ``routed_kinds``, or every kind
    the task reports. ``invalid_workflow`` when ``routed_kinds`` names a kind it does not report.
    """
    known = request["state"]["binding"]["failure_kinds"]
    chosen = request["options"].get("routed_kinds")
    if chosen is None:
        return tuple(known)
    unknown = sorted(set(chosen) - set(known))
    if unknown:
        fail(
            ErrorCode.INVALID_WORKFLOW,
            f"routed_kinds names failure kinds the task does not report: {unknown}",
            remediation=f"Choose from {sorted(known)}",
        )
    return tuple(chosen)


def only_kinds(request: Layout) -> tuple[str, ...] | None:
    """The failure kinds the route step routes at all (``only_kinds``), or None for every reported
    kind; failures of the other kinds are left out of the routing, neither routed nor reviewed.
    ``invalid_workflow`` when ``only_kinds`` names a kind the task does not report.
    """
    chosen = request["options"].get("only_kinds")
    if chosen is None:
        return None
    known = request["state"]["binding"]["failure_kinds"]
    unknown = sorted(set(chosen) - set(known))
    if unknown:
        fail(
            ErrorCode.INVALID_WORKFLOW,
            f"only_kinds names failure kinds the task does not report: {unknown}",
            remediation=f"Choose from {sorted(known)}",
        )
    return tuple(chosen)


def _miner(request: Layout) -> str:
    """This stack's selecting component of the site's method: the selection from the mining
    scores for ``hybrid_mining``, else the neighbour selector.
    """
    method = mining_method(request["state"]["defaults"])
    if method == HYBRID:
        return SCORED_SELECTOR
    if method == DETERMINISTIC_V2:
        return DET_V2_SELECTOR
    return "select.annotated.embedding-neighbors"


def _space(request: Layout) -> str:
    """The explicit artifact space, or the unique common space of every role mining compares."""
    state = request["state"]
    roles = {
        options[key]
        for step in state.get("steps", ())
        if step["step"] == "mine"
        for options in [step["options"]]
        for key in ("query", "pool")
    }
    if not roles:
        options = request["options"]
        roles = (
            {options["query"], options["pool"]}
            if "query" in options and "pool" in options
            else set(state["defaults"].get("embedding_roles", ()))
        )
    profiles = state.get("snapshots") or {}
    missing = sorted(roles - profiles.keys())
    if missing:
        fail(ErrorCode.MISSING_DATASETS, f"No staged embedding profiles for roles {missing}")
    spaces = [set(profiles[role].get("embedding_spaces", ())) for role in roles]
    common = set.intersection(*spaces) if spaces else set()
    given = state.get("settings", {}).get("embedding_space")
    if given:
        if given not in common:
            fail(ErrorCode.INVALID_ARGUMENTS, f"Embedding space {given!r} is not carried by roles {sorted(roles)}")
        return given
    if len(common) != 1:
        fail(
            ErrorCode.INVALID_ARGUMENTS,
            "Embedding mining requires one shared artifact space; give the workflow's "
            f"embedding_space explicitly (shared spaces: {sorted(common)})",
        )
    return next(iter(common))


def _configuration_defaults(request: Layout) -> dict[str, Any]:
    """The run's complete method parameters, plus immutable artifact context when needed."""
    state = request["state"]
    if is_hybrid(state["defaults"]):
        return hybrid_params(state["defaults"], state["binding"]["config"])
    method = mining_method(state["defaults"])
    params = state["defaults"][METHODS][MINING].get(method)
    if params is None:
        fail(ErrorCode.UNKNOWN_METHOD, f"No resolved parameters for mining.{method}")
    if method == DETERMINISTIC_V2:
        return dict(deepcopy(params))
    return {**deepcopy(params), "embedding_space": _space(request)}


def _pointer(request: Layout, entry: str, slot: str) -> dict[str, str]:
    """Where a later step finds what the helper Job ``entry`` of this step gives ``slot``."""
    return {"slot": slot, "step": f"{request['step_id']}_{entry}"}


def _settings_entry(request: Layout) -> dict[str, Any]:
    """The Job that settles this iteration's mining params and epochs (``<step id>_settings``);
    ``previous`` is the earlier iteration's, left out in the first.
    """
    state = request["state"]
    epochs = {"epochs": {"$setting": "epochs"}} if state["binding"]["supports_epochs"] else {}
    settings = {
        "schema_version": SCHEMA_VERSION,
        "round": {"$state": "round"},
        "rounds": {"$state": "rounds"},
        "method": mining_method(state["defaults"]),
        "configuration": _configuration_defaults(request),
        **epochs,
        "previous": {"$slot": SETTINGS_SLOT, "optional": True},
        "evidence": deepcopy(EVIDENCE),
    }
    return {
        "id": SETTINGS_ENTRY,
        "component": iteration.COMPONENT,
        "request": settings,
        "give": {SETTINGS_SLOT: []},
    }


def _route_entry(request: Layout) -> dict[str, Any]:
    """The Job that routes the failures: each routed kind to the mining path's fix, whose
    ``configuration`` is the iteration's settled one. ``enhancers`` names the one enhancer the
    rules and paths configure.
    """
    mining = {
        "component_id": _miner(request),
        "version": COMPONENT_VERSION,
        "configuration": {"$step": SETTINGS_ENTRY, "path": ["configuration"]},
    }
    route = {
        "report": {"$slot": "report"},
        "rules": {kind: deepcopy(mining) for kind in routed_kinds(request)},
        "paths": {MINE: deepcopy(mining)},
        "enhancers": [{"id": _miner(request), "version": COMPONENT_VERSION}],
        **({"only_kinds": list(only)} if (only := only_kinds(request)) is not None else {}),
    }
    return {
        "component": routing.COMPONENT,
        "request": route,
        "stop_if": deepcopy(ROUTE_STOPS),
        "give": {"routing": []},
    }


def layout_route(request: Layout) -> dict[str, Any]:
    """One ``route`` step: the settings Job, then the routing Job, and where the iteration's
    settings are (``iteration_settings``). ``invalid_workflow`` for an unknown routed kind;
    ``invalid_arguments`` / ``unknown_method`` when the site's hybrid params cannot be completed.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "build": [_settings_entry(request), _route_entry(request)],
        "state": {SETTINGS_STATE: _pointer(request, SETTINGS_ENTRY, SETTINGS_SLOT)},
    }


def _configuration(request: Layout) -> Any:
    """The iteration's settings when a route step settled them, else the workflow's."""
    if request["state"].get(SETTINGS_STATE):
        return {"$slot": SETTINGS_SLOT, "path": ["configuration"]}
    return _configuration_defaults(request)


def _heldout(request: Layout) -> list[dict[str, Any]]:
    """One held-out dataset per ``heldout`` role the run staged (an optional role it skipped
    holds nothing out); a layout state that carries no ``datasets`` keeps them all."""
    staged = request["state"].get("datasets")
    return [
        {"$dataset": role}
        for role in request["options"]["heldout"]
        if staged is None or role in staged
    ]


def _selecting_entry(request: Layout, selection: Mapping[str, Any]) -> dict[str, Any]:
    """The step's own Job: this stack's selecting component on the ``selection`` request, stopping
    when nothing unused is left. It records the ids it selects as trained: the round's new samples
    only, one list per round, so the next round excludes exactly what the earlier rounds mined.
    """
    return {
        "component": _miner(request),
        "request": {"schema_version": SCHEMA_VERSION, **selection},
        "stop_if": deepcopy(MINE_STOPS),
        "give": {"selection": []},
        "record": {TRAINED: ["sample_ids"]},
    }


def _neighbor_entry(request: Layout) -> dict[str, Any]:
    """``knn_embedding``: the neighbour selector on the gap report and its routing."""
    selection = {
        "report": {"$slot": "report"},
        "routing": {"$slot": "routing"},
        "proxy": {"$dataset": {"$option": "query"}},
        "pool": {"$dataset": {"$option": "pool"}},
        "heldout": _heldout(request),
        "configuration": _configuration(request),
        "exclude": {"$state": TRAINED},
    }
    return _selecting_entry(request, selection)


def _seeds_entry() -> dict[str, Any]:
    """``hybrid_mining``: the Job that lists the round's seeds (``<step id>_seeds``), stopping
    when the report names no failing sample.
    """
    seeds_request = {
        "schema_version": SCHEMA_VERSION,
        "report": {"$slot": "report"},
        "exclude": {"$state": TRAINED},
    }
    return {
        "id": SEEDS_ENTRY,
        "component": seeds.COMPONENT,
        "request": seeds_request,
        "stop_if": deepcopy(SEEDS_STOPS),
    }


def _score_entry(request: Layout) -> dict[str, Any]:
    """``hybrid_mining``: the bound model's ``score`` Job on the accepted checkpoint
    (``<step id>_score``, in the model's image); the slot ``mining_scores`` reads the score files
    it saved.
    """
    options = {
        QUERY_SAMPLE_IDS: {"$step": SEEDS_ENTRY, "path": ["query_sample_ids"]},
        "policy": _configuration(request),
        "exclude": {"$step": SEEDS_ENTRY, "path": ["exclude"]},
    }
    score = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": {"$slot": Slot.CHECKPOINT.value},
        "dataset": {"$dataset": {"$option": "query"}},
        "pool": {"$dataset": {"$option": "pool"}},
        "options": options,
    }
    return {
        "id": SCORE_ENTRY,
        "capability": SCORE_CAPABILITY,
        "of": "bound_model",
        "request": score,
        "give": {SCORES_SLOT: ["scores"]},
    }


def _scored_entry(request: Layout) -> dict[str, Any]:
    """``hybrid_mining``: this stack's selection from the score files this round's score Job
    saved, checked against the report they were computed for and the ids trained on.
    """
    selection = {
        "report": {"$slot": "report"},
        "pool": {"$dataset": {"$option": "pool"}},
        "heldout": _heldout(request),
        "policy": _configuration(request),
        "exclude": {"$state": TRAINED},
        "scores": {"$step": SCORE_ENTRY, "path": ["scores"]},
    }
    return _selecting_entry(request, selection)


def _mining_entries(request: Layout) -> list[dict[str, Any]]:
    """The Jobs that mine with the site's method; the selecting Job is the step's own."""
    defaults = request["state"]["defaults"]
    if is_hybrid(defaults):
        return [_seeds_entry(), _score_entry(request), _scored_entry(request)]
    if mining_method(defaults) == DETERMINISTIC_V2:
        return [_embed_entry(request), _deterministic_v2_entry(request)]
    return [_neighbor_entry(request)]


EMBED_ENTRY = "embed"  # ``deterministic_v2``: the pool captions' embedding Job (``<step id>_embed``)


def _embed_entry(request: Layout) -> dict[str, Any]:
    """``deterministic_v2``: the bound model's ``embed`` Job on the pool with the round's kept checkpoint,
    each row's ``caption`` embedded as a text query (``<step id>_embed``, in the model's image).
    """
    embed = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": {"$slot": "checkpoint"},
        "dataset": {"$dataset": {"$option": "pool"}},
        "options": {"text_field": "caption"},
    }
    return {
        "id": EMBED_ENTRY,
        "capability": EMBED_CAPABILITY,
        "of": "bound_model",
        "request": embed,
    }


def _deterministic_v2_entry(request: Layout) -> dict[str, Any]:
    """``deterministic_v2``: this stack's selector on the round's analysis — the saved gap report
    (``report.provenance.report``), the routed seeds (``routing``) and the analyzed evaluation's proxy
    embeddings — and the pool captions' embeddings of the ``embed`` entry.
    """
    selection = {
        "report": {"$slot": "report"},
        "routing": {"$slot": "routing"},
        "proxy": {"$dataset": {"$option": "query"}},
        "pool": {"$dataset": {"$option": "pool"}},
        "heldout": _heldout(request),
        "configuration": _configuration(request),
        "exclude": {"$state": TRAINED},
        "model": {"$binding": "model"},
        "embeddings": {"$slot": EMBEDDINGS_SLOT, "optional": True},
        "pool_embeddings": {"$step": EMBED_ENTRY, "path": ["embeddings"]},
        "pool_sample_ids": {"$step": EMBED_ENTRY, "path": ["sample_ids"]},
    }
    return _selecting_entry(request, selection)


def _accumulate_entry() -> dict[str, Any]:
    """The Job that joins this iteration's selection with the earlier ones
    (``<step id>_accumulate``); ``previous`` is left out in the first iteration.
    """
    accumulate = {
        "schema_version": SCHEMA_VERSION,
        "previous": {"$slot": ACCUMULATED_SLOT, "optional": True},
        "selection": {"$slot": "selection"},
    }
    return {
        "id": ACCUMULATE_ENTRY,
        "component": ACCUMULATE_COMPONENT,
        "request": accumulate,
        "give": {ACCUMULATED_SLOT: []},
    }


def _snapshot(request: Layout, option: str) -> dict[str, Any]:
    """The snapshot reference of the dataset role the step's ``option`` names;
    ``missing_datasets`` when the run stages no such role.
    """
    role, datasets = request["options"][option], request["state"]["datasets"]
    if role not in datasets:
        fail(
            ErrorCode.MISSING_DATASETS,
            f"mine checks the embeddings of its {option} role {role!r}, which the run does not stage",
            remediation=f"Stage it, or choose from {sorted(datasets)}",
        )
    return deepcopy(dict(datasets[role]))


def _prepare(request: Layout) -> dict[str, list]:
    """The layout's ``prepare`` part: the embeddings check of the query and the pool snapshot in
    the policy's space, as the one Job tao-khai's ``prepare_mine`` sends; no key for
    ``hybrid_mining``.
    """
    if is_hybrid(request["state"]["defaults"]) or mining_method(request["state"]["defaults"]) == DETERMINISTIC_V2:
        return {}
    options = {
        "datasets": [_snapshot(request, "query"), _snapshot(request, "pool")],
        "space": _space(request),
    }
    return {"prepare": [{"operation": Operation.CHECK_EMBEDDINGS.value, "options": options}]}


def layout_mine(request: Layout) -> dict[str, Any]:
    """One ``mine`` step: the embeddings check the engine runs first (``prepare``; none for
    ``hybrid_mining``), the mining Jobs of the site's method (the selecting one records what it
    mined as trained), then the Job that joins its selection with the earlier iterations', and
    where a train step finds the joined selection (``selection_source``). ``missing_datasets``
    when the check's ``query`` or ``pool`` role is not staged.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        **_prepare(request),
        "build": [*_mining_entries(request), _accumulate_entry()],
        "state": {SELECTION_SOURCE_STATE: _pointer(request, ACCUMULATE_ENTRY, ACCUMULATED_SLOT)},
    }


def decide_route_layout(call: Any) -> dict[str, Any]:
    """``data.route.layout`` as a decision. The call's ``answer`` and ``ask`` play no part."""
    layout = layout_route(call.input)
    kinds = len(layout["build"][1]["request"]["rules"])
    return decided(layout, f"a settings Job, then {kinds} failure kinds routed to mining")


def decide_mine_layout(call: Any) -> dict[str, Any]:
    """``data.mine.layout`` as a decision. The call's ``answer`` and ``ask`` play no part."""
    method, layout = mining_method(call.input["state"]["defaults"]), layout_mine(call.input)
    jobs = len(layout["build"]) - 1
    return decided(layout, f"{jobs} {method} mining Job(s), then the accumulated selection")


__all__ = [
    "ACCUMULATED_SLOT",
    "ACCUMULATE_COMPONENT",
    "MINE_COMPONENT",
    "MINE_INPUT_SCHEMA",
    "MINE_OUTPUT_SCHEMA",
    "ROUTE_COMPONENT",
    "ROUTE_INPUT_SCHEMA",
    "ROUTE_OUTPUT_SCHEMA",
    "SCORED_SELECTOR",
    "SCORES_SLOT",
    "SCORE_REQUEST_SCHEMA",
    "SELECTION_SOURCE_STATE",
    "SETTINGS_SLOT",
    "SETTINGS_STATE",
    "decide_mine_layout",
    "decide_route_layout",
    "layout_mine",
    "layout_route",
    "only_kinds",
    "routed_kinds",
]
