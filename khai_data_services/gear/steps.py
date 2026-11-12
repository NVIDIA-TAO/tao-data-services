# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Data-gear step builders (khai ``cv/workflows/steps/data_gear.yaml``): each turns one
configured step into a component call, reading and giving named slots. They build requests; the work is
khai.op's.

* ``analyze``                           the task's gap analyzer on saved predictions
* ``check_pool``, ``mine``              pool check and mining with the site's method (Jobs; the
                                        work is khai.op's)
* ``route``, ``check``                  runner decisions (``gears/data_gear/decisions/routing``,
                                        ``gears/common/decisions/checker``: the KPI & Config checker
                                        picks the next branch); ``route`` first settles the
                                        iteration's settings
* ``augment``, ``generate``,            the other routing paths and the enrichment of each path's
  ``auto_label``, ``verify``            output: not built yet, so building a workflow that uses them
                                        fails (``not_implemented``)
"""

from copy import deepcopy

from khai.core.cv.vocab import (
    COMPONENT_VERSION,
    Answerer,
    ComponentId,
    ErrorCode,
    Operation,
    RoutingStatus,
    Slot,
    StopCause,
    operation_component,
)

from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.errors import fail
from khai.harness.cv.runner.engine import output_of, stop_when
from khai.harness.cv.runner.gears.common.base import SETTINGS_SLOT, not_built
from khai.harness.cv.runner.gears.common.decisions.checker import CHECKER, branch_stops
from khai_data_services.gear.decisions.iteration import SETTINGS_COMPONENT
from khai_data_services.gear.selections import ACCUMULATE_COMPONENT
from khai.harness.cv.runner.mining import has_prompts, hybrid_params, is_hybrid, mining_method

ACCUMULATED_SLOT = "accumulated_selection"  # every sample mined so far (the harness's own slot)


def accumulated(plan, train_step_id):
    """Add the step that joins the earlier iterations' selections with this one's
    (``gears/data_gear/selections``); the reference to the joined selection.
    """
    step_id = f"{train_step_id}_accumulate"
    request = {
        "schema_version": SCHEMA_VERSION,
        "previous": plan.slots.get(ACCUMULATED_SLOT),
        "selection": plan.slots[Slot.SELECTION],
    }
    plan.add(step_id, (ACCUMULATE_COMPONENT, request))
    plan.slots[ACCUMULATED_SLOT] = output_of(step_id)
    return output_of(step_id)


def analyze(plan, step_id, options):
    """Run the task's gap analyzer on the saved predictions."""
    plan.add(step_id, (plan.binding.spec.analyzer, plan.slots[Slot.ANALYSIS_REQUEST]))
    plan.give(Slot.REPORT, step_id)


def check_pool(plan, step_id, options):
    """Check the mining pool, excluding what was already trained on."""
    plan.add(
        step_id,
        (
            ComponentId.POOL_CHECKER,
            {
                "schema_version": SCHEMA_VERSION,
                "pool": plan.dataset(options["pool"]),
                "exclude": list(plan.trained),
            },
        ),
        [stop_when(["count"], 0, StopCause.ANNOTATED_POOL_EXHAUSTED)],
    )


def routed_kinds(plan, options):
    """The failure kinds the route step routes without a decision: ``routed_kinds``, or every kind the
    task reports.
    """
    known = plan.binding.spec.failure_kinds
    chosen = options.get("routed_kinds")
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




def iteration_settings(plan, step_id, options):
    """Add the step that settles this iteration's mining params and epochs
    (``gears/data_gear/decisions/iteration``); the reference to its mine ``configuration``.
    """
    previous = plan.slots.get(SETTINGS_SLOT)
    selection = plan.slots.get(Slot.SELECTION)
    evidence = {
        "report": plan.slots[Slot.REPORT],
        "evaluation": plan.slots.get(Slot.EVALUATION),
        "accepted": plan.slots.get(Slot.ACCEPTED),
        "kept": list(plan.kept),
        "selected": output_of(selection["$from"], *selection["path"], "count") if selection else None,
    }
    epochs = plan.settings.get("epochs") if plan.binding.spec.supports_epochs else None
    request = {
        "schema_version": SCHEMA_VERSION,
        "round": plan.round,
        "rounds": plan.rounds,
        "method": mining_method(plan.defaults),
        "configuration": _policy(plan, options),
        **({"epochs": epochs} if epochs is not None else {}),
        "previous": previous,
        "evidence": {key: value for key, value in evidence.items() if value is not None},
        "ask": plan.answerer != Answerer.POLICY,
    }
    plan.add(step_id, (SETTINGS_COMPONENT, request))
    plan.slots[SETTINGS_SLOT] = output_of(step_id)
    return output_of(step_id, "configuration")


def route(plan, step_id, options):
    """Route each failure kind: ``routed_kinds`` (every kind by default) to the mining path's fix; any
    other kind parks a ``routing`` decision (``ask``) or stops the loop. ``paths``: the fix each
    configured path applies (only mining is built). The mining fix uses the iteration's settings.
    """
    mining = {
        "component_id": _miner(plan),
        "version": COMPONENT_VERSION,
        "configuration": iteration_settings(plan, f"{step_id}_settings", options),
    }
    rules = {kind: deepcopy(mining) for kind in routed_kinds(plan, options)}
    component = ComponentId.FAILURE_ROUTER
    request = {
        "report": plan.slots[Slot.REPORT],
        "rules": rules,
        "paths": {Operation.MINE.value: mining},
        "ask": plan.answerer != Answerer.POLICY,
    }
    stops = [
        stop_when(["status"], RoutingStatus.NEEDS_REVIEW, StopCause.ROUTING_REQUIRES_REVIEW),
        stop_when(["status"], RoutingStatus.NO_ACTION, StopCause.NO_PROXY_FAILURES),
    ]
    plan.add(step_id, (component, request), stops)
    plan.give(Slot.ROUTING, step_id)


def prepare_mine(plan, options):
    """For the neighbour selector, every query and pool sample has an embedding in the policy's
    space, all of one dimension, before any job (checked by a ``check_embeddings`` Job, which reads
    the embeddings). ``hybrid_mining`` needs none.
    """
    if is_hybrid(plan.defaults):
        return
    plan.runner.operations.datasets().check_embeddings(
        (plan.dataset(options["query"]), plan.dataset(options["pool"])),
        options["policy"]["embedding_space"],
    )


def mine(plan, step_id, options):
    """Mine the pool near the routed failures with the site's mining method (``runner/mining``):
    the neighbour selector, or the bound model's ``mine`` from the accepted checkpoint; stop when
    nothing unused is left.
    """
    if is_hybrid(plan.defaults):
        seeds = {"checkpoint": plan.slots[Slot.CHECKPOINT]}
    else:
        seeds = {"report": plan.slots[Slot.REPORT], "routing": plan.slots[Slot.ROUTING]}
    plan.add(
        step_id,
        (
            _miner(plan),
            {
                "schema_version": SCHEMA_VERSION,
                **seeds,
                "proxy": plan.dataset(options["query"]),
                "pool": plan.dataset(options["pool"]),
                "heldout": [plan.dataset(role) for role in options["heldout"]],
                "configuration": _configuration(plan, options),
                "exclude": list(plan.trained),
            },
        ),
        [stop_when(["count"], 0, StopCause.NO_UNUSED_TRAINING_CANDIDATES)],
    )
    plan.give(Slot.SELECTION, step_id)
    plan.selection_source = accumulated


def _miner(plan):
    """The bound model's ``mine`` for ``hybrid_mining``, else the neighbour selector."""
    if is_hybrid(plan.defaults):
        return operation_component(Operation.MINE, plan.binding.model)
    return ComponentId.NEIGHBOR_SELECTOR


def _policy(plan, options):
    """The workflow's ``selection_policy``, or complete ``hybrid_mining`` params."""
    if is_hybrid(plan.defaults):
        return hybrid_params(plan.defaults, options["policy"], has_prompts(plan.binding.config))
    return options["policy"]


def _configuration(plan, options):
    """The iteration's settings when a route step settled them, else the workflow's."""
    settings = plan.slots.get(SETTINGS_SLOT)
    return output_of(settings["$from"], "configuration") if settings else _policy(plan, options)


def check(plan, step_id, options):
    """The KPI & Config checker on the latest evaluation: a verdict with a cause ends the run's
    loop (its branch is the run's outcome); ``data_gear`` without a cause lets the next round run.
    """
    progress = {
        "round": plan.round,
        "rounds": plan.rounds,
        "kept": list(plan.kept),
        "patience": plan.patience,
    }
    if Slot.SELECTION in plan.slots:
        selection = plan.slots[Slot.SELECTION]  # the round's latest selection (a step in the same round)
        progress["selected"] = output_of(selection["$from"], *selection["path"], "count")
    plan.add(
        step_id,
        (
            CHECKER,
            {
                "schema_version": SCHEMA_VERSION,
                "evaluation": plan.slots[Slot.EVALUATION],
                "kpi": plan.kpi,
                "progress": progress,
                "ask": plan.answerer != Answerer.POLICY,
                **(
                    {"deployment": options["deployment"]}
                    if options.get("deployment") is not None
                    else {}
                ),
            },
        ),
        branch_stops(),
    )


augment = not_built(
    "augment", "the mining & augmentation path needs augment.guided_augment and its component"
)
generate = not_built("generate", "the data generation path needs a qualified synthetic-data component")
auto_label = not_built("auto_label", "labelling each path's output needs a labeler component")
verify = not_built("verify", "VLM verification needs verify.vlm_verify and its component")
