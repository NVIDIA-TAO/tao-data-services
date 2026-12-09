# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The data stack's plug-in: analyze/embed/mine/pseudo_label flows and the dataset services
(probe, profile, snapshot, check_disjoint, check_embeddings)."""

from pathlib import Path

from khai.core.cv.loading import load
from khai.core.cv.vocab import Operation
from khai.op.jobs import bind
from khai.op.plugins import Registries, StackPlugin

_ROOT = Path(__file__).resolve().parent


def _components(job):
    """The data operation's component for the Job: ``MineOp`` on a bound pack, the neighbour selector
    for a packless ``mine``, ``ReuseGate`` for ``profile``."""
    mine_op = load("khai_data_services.ops.mine:MineOp")
    selector = load("khai_data_services.ops.mining:AnnotatedNeighborSelector")
    reuse_gate = load("khai_data_services.ops.pool:ReuseGate")

    operation = Operation(job["operation"])
    if operation == Operation.MINE:
        if job.get("pack"):
            return [mine_op(bind(job))]
        profiles = tuple((job.get("options") or {}).get("task_profiles", ()))
        return [selector(profiles)]
    if operation == Operation.PROFILE:
        return [reuse_gate()]
    return []


def _register(tables: Registries) -> None:
    """Add the data stack's flows, services, components and task analyzers, and import its method packages."""
    analyzers = load("khai_data_services.ops.analyzers")
    flows = load("khai_data_services.ops.flows")
    services = load("khai_data_services.ops.services")
    load("khai_data_services.ops.methods")  # registers the data-gear methods

    tables.flows.update({Operation.ANALYZE: flows.analyze, Operation.EMBED: flows.embed, Operation.MINE: flows.mine,
                         Operation.PSEUDO_LABEL: flows.pseudo_label})
    tables.services.update(services.SERVICES)
    tables.components.append(_components)
    tables.components.append(analyzers.analyzer_components)
    tables.analyzers.update(analyzers.TASK_ANALYZERS)


PLUGIN = StackPlugin(
    name="data",
    operations=frozenset({Operation.ANALYZE, Operation.EMBED, Operation.MINE, Operation.PSEUDO_LABEL,
                          Operation.PROBE, Operation.PROFILE, Operation.SNAPSHOT,
                          Operation.CHECK_DISJOINT, Operation.CHECK_EMBEDDINGS}),
    packs_root=None,
    register=_register,
    shared_sources=(
        _ROOT / "components", _ROOT / "flows.py", _ROOT / "mine.py", _ROOT / "mining.py",
        _ROOT / "pool.py", _ROOT / "services.py", _ROOT / "methods" / "mining",
        _ROOT / "tasks" / "embedding" / "retrieval" / "pas", _ROOT / "tmm"),
)
