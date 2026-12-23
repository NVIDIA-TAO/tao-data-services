# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Data-gear decisions, as pure rules (JSON in, JSON out): the failure modes read from the gap
report (``failure_modes``), which path and fix each failure kind gets, within what the plan allows
(``routing``), each iteration's mining params and epochs (``iteration``), the layouts of the
``route`` and ``mine`` steps (``layouts``), what a ``hybrid_mining`` round starts from
(``seeds``) and the gear's part of a stage result (``result``).

``DECISIONS`` is what the data plug-in registers (``ops/plugin.py``): component name -> the
decision point it answers (``None`` for a rule that never asks), the JSON Schemas of its input
and of its decision, and the rule. A rule takes the call (``input``, the submitted ``answer`` or
``None``, ``ask``) and returns ``{"decision", "reason"}`` or, when it asks, ``{"pending": {...}}``
(``khai.core.cv.schema.decisions``). The rules import the standard library, ``khai.core`` and
this package only.
"""

from khai_data_services.gear.decisions import (
    failure_modes,
    iteration,
    layouts,
    result,
    routing,
    seeds,
)


def _entry(point: str | None, schemas: tuple, decide) -> dict:
    """One ``DECISIONS`` value: the point, the ``(input, output)`` schemas and the rule."""
    return {"point": point, "input_schema": schemas[0], "output_schema": schemas[1], "decide": decide}


DECISIONS = {
    routing.COMPONENT: _entry(
        routing.POINT, (routing.INPUT_SCHEMA, routing.OUTPUT_SCHEMA), routing.decide_routing
    ),
    iteration.COMPONENT: _entry(
        iteration.POINT, (iteration.INPUT_SCHEMA, iteration.OUTPUT_SCHEMA), iteration.decide_settings
    ),
    failure_modes.COMPONENT: _entry(
        failure_modes.POINT,
        (failure_modes.INPUT_SCHEMA, failure_modes.OUTPUT_SCHEMA),
        failure_modes.decide_failure_modes,
    ),
    layouts.ROUTE_COMPONENT: _entry(
        None, (layouts.ROUTE_INPUT_SCHEMA, layouts.ROUTE_OUTPUT_SCHEMA), layouts.decide_route_layout
    ),
    layouts.MINE_COMPONENT: _entry(
        None, (layouts.MINE_INPUT_SCHEMA, layouts.MINE_OUTPUT_SCHEMA), layouts.decide_mine_layout
    ),
    seeds.COMPONENT: _entry(None, (seeds.INPUT_SCHEMA, seeds.OUTPUT_SCHEMA), seeds.decide_seeds),
    result.COMPONENT: _entry(None, (result.INPUT_SCHEMA, result.OUTPUT_SCHEMA), result.decide_result),
}

__all__ = ["DECISIONS"]
