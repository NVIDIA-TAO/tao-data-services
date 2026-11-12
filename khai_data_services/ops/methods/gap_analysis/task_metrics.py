# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Failure kinds and slices from the task's own metrics and gap analyzer.

Skeleton: registered, not implemented yet. Today's code: ops/analysis.py + ops/tasks/<task>/gap_analyzer.py.
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode, Method
from khai.core.errors import CapabilityError
from khai.op.registry import register
from khai_data_services.ops.methods.gap_analysis.base import GapAnalysisMethod


@register(Method.TASK_METRICS)
class TaskMetrics(GapAnalysisMethod):
    """Failure kinds and slices from the task's own metrics and gap analyzer."""

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """A skeleton: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "gap_analysis.task_metrics is a skeleton (today: ops/analysis.py + ops/tasks/<task>/gap_analyzer.py)")
