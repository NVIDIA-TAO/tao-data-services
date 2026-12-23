# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The data stack's plug-in: every operation is model-free. ``analyze``, ``mine``, ``select`` and
``pseudo_label`` read what a model stack saved (measurements, embeddings, mining scores, predictions);
the dataset services are probe, profile, snapshot, check_disjoint and check_embeddings; the Job
components of a packless ``mine`` (the neighbour and deterministic_v2 selectors and the
accumulated selection) and of a ``select`` (the selection from mining scores); and the data gear's
decisions (``gear/decisions``:
routing, iteration settings, failure modes, the ``route`` / ``mine`` layouts, the mining seeds and
the stage result) run as ``decide`` Jobs."""

from pathlib import Path

from khai.core.cv.api import Operation, load
from khai.op.api import Registries, StackPlugin, register_gear_decisions

from khai_data_services.contracts import ANALYZE, MINE, PROFILE, PSEUDO_LABEL
from khai_data_services.gear.decisions import DECISIONS

_ROOT = Path(__file__).resolve().parent


SELECT = "select"  # this stack's own operation: the selection read from the mining scores a model saved


def _components(job):
    """The data operation's components for the Job: the neighbour and deterministic_v2 selectors and
    the accumulated selection for a packless ``mine``, the selection from mining scores for
    ``select``, ``ReuseGate`` for ``profile``."""
    selector = load("khai_data_services.ops.mining:AnnotatedNeighborSelector")
    det_v2 = load("khai_data_services.ops.mining:DeterministicV2Selector")
    scored = load("khai_data_services.ops.select:ScoredSelector")
    accumulated = load("khai_data_services.ops.selections:AccumulatedSelection")
    reuse_gate = load("khai_data_services.ops.pool:ReuseGate")

    operation = str(job["operation"])
    if operation == MINE:
        profiles = tuple((job.get("options") or {}).get("task_profiles", ()))
        return [selector(profiles), det_v2(profiles), accumulated()]
    if operation == SELECT:
        return [scored()]
    if operation == PROFILE:
        return [reuse_gate()]
    return []


def _register(tables: Registries) -> None:
    """Add the data stack's services, components, task analyzers and decisions, and import its
    method packages."""
    analyzers = load("khai_data_services.ops.analyzers")
    flows = load("khai_data_services.ops.flows")
    select = load("khai_data_services.ops.select")
    services = load("khai_data_services.ops.services")
    load("khai_data_services.ops.methods")  # registers the data-gear methods

    tables.services.update(services.SERVICES)
    tables.services.update({ANALYZE: flows.analyze, MINE: flows.mine,
                            SELECT: select.select_service, PSEUDO_LABEL: flows.pseudo_label})
    tables.components.append(_components)
    tables.components.append(analyzers.analyzer_components)
    tables.analyzers.update(analyzers.TASK_ANALYZERS)
    tables.labelers.update(load("khai_data_services.ops.labeling:LABELERS"))
    register_gear_decisions(tables, DECISIONS)


PLUGIN = StackPlugin(
    name="data",
    operations=frozenset({ANALYZE, MINE, SELECT, PSEUDO_LABEL, PROFILE,
                          Operation.PROBE, Operation.SNAPSHOT, Operation.CHECK_DISJOINT,
                          Operation.CHECK_EMBEDDINGS, Operation.DECIDE}),
    packs_root=None,
    gear_root=_ROOT.parent / "gear",
    register=_register,
    khai_api={"op": 1, "core": 1},
)
