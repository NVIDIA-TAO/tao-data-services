# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Data gear: pool/mining/enrichment steps and the failure-routing and iteration decisions."""

from khai.core.cv.vocab import DecisionPoint, Gear

from khai_data_services.gear.decisions.failure_modes import failure_modes
from khai_data_services.gear.decisions.iteration import (
    ITERATION_SETTINGS,
    IterationSettings,
    keep_previous,
)
from khai_data_services.gear.decisions.routing import (
    FailureRouter,
    default_routes,
)
from khai_data_services.gear.selections import AccumulatedSelection
from khai_data_services.gear.steps import (
    analyze,
    augment,
    auto_label,
    check,
    check_pool,
    generate,
    mine,
    prepare_mine,
    route,
    verify,
)

GEAR = Gear.DATA_GEAR
STEPS = {
    "analyze": analyze,
    "check_pool": check_pool,
    "route": route,
    "mine": mine,
    "check": check,
    "augment": augment,
    "generate": generate,
    "auto_label": auto_label,
    "verify": verify,
}
PREPARE = {"mine": prepare_mine}
DEFAULTS = {
    DecisionPoint.FAILURE_MODES: failure_modes,
    DecisionPoint.ROUTING: default_routes,
    ITERATION_SETTINGS: keep_previous,  # the harness's own point (not a khai DecisionPoint)
}


def register(registry) -> None:
    """Register the data gear's in-process decision components."""
    registry.register(FailureRouter(registry), FailureRouter.schemas)
    registry.register(IterationSettings(), IterationSettings.schemas)
    registry.register(AccumulatedSelection(), AccumulatedSelection.schemas)


__all__ = ["DEFAULTS", "GEAR", "PREPARE", "STEPS", "register"]
