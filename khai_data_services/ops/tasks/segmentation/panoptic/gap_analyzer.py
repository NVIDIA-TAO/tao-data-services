# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analyzer for segmentation.panoptic.v1: low panoptic quality, missed and spurious segments."""
from typing import Any, ClassVar

from khai.op.api import Record

from khai_data_services.ops.components.gap_analyzer import GapAnalyzer, Sample
from khai_data_services.ops.tasks.common import fraction
from khai_data_services.ops.tasks.settings import analyzer_settings

GAP = analyzer_settings(__file__)


class PanopticQualityGapAnalyzer(GapAnalyzer):
    """Per image:

    - ``panoptic.low_pq``: PQ below ``minimum_pq`` (severity 1 - PQ).
    - ``panoptic.missed_segment``: target segments without a match (severity: share of target segments).
    - ``panoptic.false_segment``: predicted segments without a match outside void and crowd (severity: share of predictions).

    Slices: ``class`` (target classes) and ``segment_type`` (``thing`` / ``stuff`` present in the target).
    """

    version = GAP.version
    failure_kinds = tuple(GAP.failure_kinds)
    default_options: ClassVar[dict[str, object]] = dict(GAP.options)

    def observations(self, sample: Sample, options: Record) -> list[tuple[str, float, dict[str, Any]]]:
        """``panoptic.low_pq``, ``panoptic.missed_segment`` and ``panoptic.false_segment`` of one image."""
        measurement = sample.measurement
        tp, fp, fn = (sum(c[key] for c in measurement["per_class"].values()) for key in ("tp", "fp", "fn"))
        evidence = {"pq": measurement["pq"], "true_positives": tp, "false_positives": fp, "missed": fn}
        return [("panoptic.low_pq", 1 - measurement["pq"] if measurement["pq"] < options["minimum_pq"] else 0.0, evidence),
                ("panoptic.missed_segment", fraction(fn, tp + fn), evidence),
                ("panoptic.false_segment", fraction(fp, tp + fp), evidence)]

    def slices(self, sample: Sample) -> dict[str, Any]:
        """``class`` and, when the target has segments, ``segment_type``."""
        measurement = sample.measurement
        slices = {"class": sorted(measurement["target_classes"])}
        return {**slices, "segment_type": measurement["target_types"]} if measurement.get("target_types") else slices


ANALYZER = PanopticQualityGapAnalyzer   # the task's gap analyzer (``Task.gap_analyzer``)
