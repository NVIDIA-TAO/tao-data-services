# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analyzer for segmentation.instance.v1: the object-matching failures, measured with masks."""
from typing import ClassVar

from khai_data_services.ops.tasks.detection.boxes.gap_analyzer import (
    ObjectMatchingGapAnalyzer,
)
from khai_data_services.ops.tasks.settings import analyzer_settings

GAP = analyzer_settings(__file__)


class InstanceMaskGapAnalyzer(ObjectMatchingGapAnalyzer):
    """Missed instances, background false positives, class confusions and loose masks (see ``ObjectMatchingGapAnalyzer``)."""

    prefix = "instance"
    version = GAP.version
    failure_kinds = tuple(GAP.failure_kinds)
    default_options: ClassVar[dict[str, object]] = dict(GAP.options)


ANALYZER = InstanceMaskGapAnalyzer   # the task's gap analyzer (``Task.gap_analyzer``)
