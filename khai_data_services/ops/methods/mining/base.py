# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Registered mining methods and dispatch for the Job's resolved method choice."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from khai.op.api import registry
from khai.op.api import Method
from khai.op.api import MethodChoice
from khai_data_services.ops.methods.mining.utils import embedding
from khai_data_services.ops.modules import Module
from khai.op.api import unit

__all__ = ["MiningMethod", "embedding", "neighbors", "unit"]


class MiningMethod(Method):
    """(failure queries, annotated / unlabeled pool, budget) → selection of pool samples."""

    module = Module.MINING
    operations = ("mine", "select", "index", "search")  # home first; the others reuse its methods

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Return mining results for the request and its operation context."""
        raise NotImplementedError


def neighbors(
    choice: MethodChoice, queries: Mapping[str, np.ndarray], candidates: Mapping[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Dispatch the resolved method over query/pool mappings of sample IDs to unit vectors."""
    method = registry.get(Module.MINING, choice.name)(choice.params)
    return method.run({"queries": queries, "candidates": candidates}, None)["matches"]
