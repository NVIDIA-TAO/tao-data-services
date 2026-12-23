# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analyzer for depth.relative.v1: the metric-depth failures after scale/shift alignment."""
from typing import ClassVar

from khai_data_services.ops.tasks.depth.metric.gap_analyzer import DepthErrorGapAnalyzer
from khai_data_services.ops.tasks.settings import analyzer_settings

GAP = analyzer_settings(__file__)


class RelativeDepthGapAnalyzer(DepthErrorGapAnalyzer):
    """``depth.*`` failures on the per-image inverse-depth scale/shift-aligned prediction. A prediction that cannot be
    aligned scores AbsRel 1 and delta1 0. ``depth_range`` uses the target's own (possibly unitless) median depth.
    """

    version = GAP.version
    failure_kinds = tuple(GAP.failure_kinds)
    default_options: ClassVar[dict[str, object]] = dict(GAP.options)
    keys = ("aligned_abs_rel", "aligned_delta1")


ANALYZER = RelativeDepthGapAnalyzer   # the task's gap analyzer (``Task.gap_analyzer``)
