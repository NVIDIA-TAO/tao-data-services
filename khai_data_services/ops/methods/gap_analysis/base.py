# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gap_analysis interface every gap_analysis method implements."""
from collections.abc import Mapping
from typing import Any

from khai.op.api import Method

from khai_data_services.ops.modules import Module


class GapAnalysisMethod(Method):
    """(saved predictions, labels, task profile) → failure report: failure kinds, slices, ranked failure groups."""

    module = Module.GAP_ANALYSIS
    operations = ("analyze",)

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The failure report for ``request``; every gap_analysis method implements it."""
        raise NotImplementedError
