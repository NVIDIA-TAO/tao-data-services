# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai_data_services.contracts``: the request and result classes of the data gear's own
components (routing, the pool selection). tao-khai holds none of them; the rules and the ops both
read them here, so the module imports ``khai.core`` and pydantic only."""

import ast
import sys
from pathlib import Path

import yaml
from khai.core.cv.schema.components import Selection
from khai.core.cv.validation import json_schema
from khai_data_services import contracts
from khai_data_services.contracts import Disposition, RoutingReason, RoutingStatus

SOURCE = Path(contracts.__file__)
STEPS = yaml.safe_load((SOURCE.parent / "gear" / "steps.yaml").read_text())


def test_routing_carries_its_paths_and_the_route_step_its_routed_kinds():
    request, result = contracts.routing_schemas()
    assert "paths" in request["properties"] and "paths" not in request.get("required", [])
    assert result["properties"]["status"]["enum"] == list(RoutingStatus.values())
    routed_kinds = STEPS["route"]["options"]["routed_kinds"]
    assert routed_kinds["type"] == "texts" and routed_kinds["nullable"]


def test_the_routing_names_are_the_gears_own_text():
    assert RoutingStatus.values() == ("proposed", "needs_review", "no_action")
    assert Disposition.values() == ("propose", "review")
    assert RoutingReason.values() == ("MATCHED_EXPLICIT_RULE", "NO_ROUTING_RULE")
    assert contracts.ENHANCER == "enhancer"


def test_the_selector_takes_the_routing_and_returns_tao_khais_selection():
    """The selection is a file a train Job reads: its contract stays tao-khai's."""
    request, result = contracts.selector_schemas()
    assert {"report", "routing", "proxy", "pool", "heldout", "configuration", "exclude"} <= set(
        request["required"]
    )
    assert request["properties"]["routing"] == contracts.routing_schemas()[1]
    assert result == json_schema(Selection)
    request["properties"].clear()
    assert contracts.selector_schemas()[0]["properties"]  # a fresh copy each time


def test_the_contracts_import_khai_core_and_pydantic_only():
    """The rules (no ops) and the ops (no rules) both import this module."""
    allowed = ("khai.core", "pydantic")
    imported = []
    for node in ast.walk(ast.parse(SOURCE.read_text())):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    outside = [
        name for name in imported
        if not any(name == prefix or name.startswith(prefix + ".") for prefix in allowed)
        and name.split(".")[0] not in sys.stdlib_module_names
    ]
    assert outside == []
