# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the layout tests share: a layout decision's input as the engine builds it from a plan, the
returned ``build`` list resolved by tao-khai's generic builder, and what tao-khai's Python builders
recorded rewritten into what the layouts must record (``Expected``: every allowed difference, by
name).

tao-khai no longer carries those builders: what they recorded for the suites' cases is kept in
``fixtures/coded_layouts.json`` (``coded_layouts``), recorded once by
``fixtures/make_coded_layouts.py`` from the last tao-khai commit that carried them. One named
difference is not a rewrite: the ids trained on are recorded by the ``mine`` step, not by the
``train`` step, so the record adds what tao-khai's ``train`` builder recorded to its ``mine``
step.

``toy_plan`` is the plan the comparisons and the ``hybrid_mining`` Jobs are laid out on.
"""

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from khai.core.cv.defaults import load
from khai.core.cv.resolved import method_choice, methods_table
from khai.core.cv.vocab import COMPONENT_VERSION, Role
from khai.core.cv.workflows.declarations import BUILD_RECORDS
from khai.harness.cv.runner.engine import output_of
from khai.harness.cv.runner.steps import StepPlan
from khai.harness.cv.runner.steps.build import Scope, build_step
from khai.op.decisions import DecisionCall
from khai_data_services.gear.decisions.layouts import (
    ACCUMULATED_SLOT,
    SELECTION_SOURCE_STATE,
    SETTINGS_SLOT,
    SETTINGS_STATE,
    decide_mine_layout,
    decide_route_layout,
)

MINING, HYBRID = "mining", "hybrid_mining"
HYBRID_CONTRACT = Path(__file__).parents[1] / "ops" / "fixtures" / "methods" / "mining.hybrid_mining.json"
LAYOUTS = {"route": decide_route_layout, "mine": decide_mine_layout}
GEAR_STATE = (SETTINGS_STATE, SELECTION_SOURCE_STATE)
RECORDED = ("steps", "slots", "sources", "trained", "kept")
CODED_LAYOUTS = Path(__file__).parent / "fixtures" / "coded_layouts.json"


def coded_layouts() -> dict[str, Any]:
    """What tao-khai's Python builders recorded for the suites' cases (read when a test runs:
    the recorder imports this module)."""
    return json.loads(CODED_LAYOUTS.read_text())


def case_id(case: Mapping[str, Any]) -> str:
    """The name of a comparison case, as the record files it."""
    return "-".join(str(getattr(value, "value", value)) for value in case.values())


def described_methods() -> dict[str, Any]:
    """The data image's described ``mining.hybrid_mining`` contract (``capabilities.methods``)."""
    return {
        f"{MINING}.{name}": {"operation": "mine", **json.loads(path.read_text())}
        for name, path in (
            (HYBRID, HYBRID_CONTRACT),
            ("knn_embedding", HYBRID_CONTRACT.with_name("mining.knn_embedding.json")),
        )
    }


def toy_binding(epochs: bool) -> SimpleNamespace:
    """A bound toy model that reports two failure kinds and has a prompt bank; ``epochs``: whether
    it takes an epoch count.
    """
    spec = SimpleNamespace(failure_kinds=("miss", "false_alarm"), supports_epochs=epochs, analyzer="analyze.toy")
    config = {"scoring": {"prompts": ["a"]}}
    return SimpleNamespace(model="toy-model", pack="packs/toy", config=config, options={}, spec=spec)


def toy_plan(case: Mapping[str, Any]) -> StepPlan:
    """A plan of three rounds before its first, in ``case``: the mining ``method``, whether the
    model takes ``epochs`` and the run's ``answerer``.
    """
    plan = StepPlan(
        None,
        toy_binding(case["epochs"]),
        checkpoint={"uri": "file:///start.pth"},
        datasets={role: {"uri": f"file:///{role}"} for role in Role.values()},
        kpi=None,
        scoring=None,
        snapshots={role: {"embedding_spaces": ["space.v1"]} for role in ("proxy", "mining_pool")},
        answerer=case["answerer"],
        defaults=load({"methods": {"mining": {
            "default": case["method"],
            "knn_embedding": {"top_k": 5, "max_samples": 100, "similarity_threshold": 0.0},
            HYBRID: {"max_samples": 100, "neighbors_per_query": 5},
        }}}),
        methods=described_methods(),
        provides={
            # the capabilities the bound model's image publishes (capabilities.provides):
            # {capability: name, of: bound_model} entries resolve to <operation>.<model>
            "score": {"operation": "score", "bound": "model",
                      "request": "khai/mining-score-request@1", "gives": "khai/mining-scores@1"},
            "embed": {"operation": "embed", "bound": "model",
                      "request": "khai/embed-request@1", "gives": "khai/embeddings@1"},
        },
        settings={"epochs": 3},
    )
    plan.part, plan.rounds = "round", 3
    return plan


def layout_defaults(plan: Any) -> dict[str, Any]:
    """``state.defaults`` of a layout input, as the contract of ``decisions/layouts`` says the
    engine fills it: the site's mining method and, under each described mining method's name, its
    resolved default params (the contract's defaults with the site's values on top).
    """
    mining = {"default": methods_table(plan.defaults)[MINING]["default"]}
    for described in plan.methods:
        module, _, name = described.partition(".")
        if module == MINING:
            chosen = method_choice(plan.defaults, MINING, {"method": {"name": name}}, methods=plan.methods)
            mining[name] = chosen["params"]
    return {"embedding_roles": ["proxy", "mining_pool"], "methods": {MINING: mining}}


def layout_input(plan: Any, step: Mapping[str, Any], gear_state: Mapping[str, Any]) -> dict[str, Any]:
    """The input of the layout decision of ``step`` (``{"type", "id", "options"}``) on ``plan``, as JSON:
    the envelope, the plan state the contract names and the gear's own state (``gear_state``).
    """
    binding = plan.binding
    state = {
        "model": binding.model,
        "binding": {
            "model": binding.model,
            "config": binding.config,
            "failure_kinds": list(binding.spec.failure_kinds),
            "supports_epochs": binding.spec.supports_epochs,
        },
        "round": plan.round,
        "rounds": plan.rounds,
        "part": plan.part,
        "answerer": plan.answerer,
        "settings": plan.settings,
        "slots": plan.slots,
        "sources": plan.sources,
        "datasets": plan.datasets,
        "snapshots": plan.snapshots,
        "defaults": layout_defaults(plan),
        "trained": plan.trained,
        "kept": plan.kept,
        **{name: gear_state.get(name) for name in GEAR_STATE},
    }
    document = {"schema_version": 1, "step_id": step["id"], "options": step["options"], "state": state}
    return json.loads(json.dumps(document))


def entry_ids(step_id: str, entries: list) -> list[str]:
    """The step id each entry of a build list gets (``steps/build.py`` ``build_step``): the first
    entry without ``id`` is the step's own, the others are ``<step id>_<id or position>``.
    """
    ids, own_taken = [], False
    for index, entry in enumerate(entries):
        name = entry.get("id")
        if name is None and not own_taken:
            ids.append(step_id)
            own_taken = True
        else:
            ids.append(f"{step_id}_{name or index}")
    return ids


def refused_records(entries: list) -> list[tuple[int, str]]:
    """The ``record`` lists of ``entries`` the installed tao-khai build grammar does not take
    (``BUILD_RECORDS``), as ``(entry position, list)``.
    """
    return [
        (index, name)
        for index, entry in enumerate(entries)
        for name in entry.get("record") or {}
        if name not in BUILD_RECORDS
    ]


def resolve(entries: list, plan: Any, step: Mapping[str, Any]) -> None:
    """Lay ``entries`` out on ``plan`` with tao-khai's generic builder. A ``record`` the installed
    builder refuses (``refused_records``: ``trained``, until tao-khai takes it) is left out of
    what the builder gets and appended as the build grammar defines a record: a link to that path
    of the entry's result.
    """
    given, ids, later = deepcopy(entries), entry_ids(step["id"], entries), []
    for index, name in refused_records(entries):
        later.append((name, output_of(ids[index], *given[index]["record"].pop(name))))
    scope = Scope(f"{step['type']} ({step['id']})", dict(step["options"]), plan, {})
    build_step(given, step["id"], scope)
    for name, link in later:
        getattr(plan, name).append(link)


def lay_out(plan: Any, step: Mapping[str, Any], gear_state: dict[str, Any]) -> dict[str, Any]:
    """Run the layout decision of ``step`` (``{"type", "id", "options"}``) and resolve its
    ``build`` list on ``plan`` (``resolve``); ``gear_state`` takes the decision's state. The
    decision.
    """
    call = DecisionCall(layout_input(plan, step, gear_state), None, ask=False)
    decision = LAYOUTS[step["type"]](call)["decision"]
    gear_state.update(decision["state"])
    resolve(decision["build"], plan, step)
    return decision


def excluded(plan: Any, step_id: str) -> list:
    """The ``exclude`` the mine step ``step_id`` of ``plan`` sends: one link per earlier round."""
    return next(step["input"]["exclude"] for step in plan.steps if step["id"] == step_id)


def recorded(plan: Any) -> dict[str, Any]:
    """Everything a builder records on ``plan``, as JSON data (key order kept)."""
    return json.loads(json.dumps({name: getattr(plan, name) for name in RECORDED}))


@dataclass
class Expected:
    """What the layouts must record, made from what tao-khai's Python builders recorded
    (``from_coded``). ``links`` holds the two helper slots as ``plan.give`` keeps them: the link to
    the latest giving step, falling back to the one before.
    """

    links: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    steps: list = field(default_factory=list)  # the steps rewritten so far

    def _given(self, slot: str, step_id: str) -> None:
        """``plan.give(slot, step_id)``: the slot's link with its fallback, and its source."""
        self.links[slot] = output_of(step_id, fallback=self.links.get(slot))
        self.sources[slot] = step_id

    def _settings(self, step: dict[str, Any]) -> None:
        """The settings Job: ``ask`` is the Job's own flag, a null ``previous`` is left out and a
        later one is the slot's link.
        """
        request = step["input"]
        request["configuration"]["chunk_size"] = 512
        del request["ask"]
        if SETTINGS_SLOT in self.links:
            request["previous"] = deepcopy(self.links[SETTINGS_SLOT])
        else:
            assert request.pop("previous") is None
        self._given(SETTINGS_SLOT, step["id"])

    def _routing(self, step: dict[str, Any]) -> None:
        """The routing Job: ``ask`` is the Job's own flag; ``enhancers`` names the path's enhancer."""
        request = step["input"]
        del request["ask"]
        miner = request["paths"]["mine"]["component_id"]
        request["enhancers"] = [{"id": miner, "version": COMPONENT_VERSION}]

    def _accumulate(self, step: dict[str, Any]) -> None:
        """The accumulate Job: a null ``previous`` is left out and a later one is the slot's link."""
        request = step["input"]
        if ACCUMULATED_SLOT in self.links:
            request["previous"] = deepcopy(self.links[ACCUMULATED_SLOT])
        else:
            assert request.pop("previous") is None
        self._given(ACCUMULATED_SLOT, step["id"])

    def from_coded(self, coded: Mapping[str, Any], known: int) -> dict[str, Any]:
        """``coded`` (what the Python builders recorded, ``recorded``) as the layouts record it;
        ``known`` steps were rewritten by an earlier call.
        """
        expected = deepcopy(dict(coded))
        for step in expected["steps"][known:]:
            if step["component"] == "decide.iteration.settings":
                self._settings(step)
            elif step["component"] == "route.failures":
                self._routing(step)
            elif step["component"] == "select.accumulated":
                self._accumulate(step)
            elif step["component"] == "select.annotated.embedding-neighbors":
                configuration = step["input"]["configuration"]
                if "top_k" in configuration:
                    # The old graph omitted this already-resolved method parameter.
                    configuration["chunk_size"] = 512
        expected["steps"][:known] = self.steps
        self.steps = deepcopy(expected["steps"])
        expected["slots"].update(deepcopy(self.links))
        expected["sources"].update(self.sources)
        return expected
