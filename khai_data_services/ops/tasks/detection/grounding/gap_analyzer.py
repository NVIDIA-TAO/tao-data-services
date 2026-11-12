# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analyzer for detection.grounding.v1: wrong presence decisions and wrong top boxes."""
from typing import Any

from khai_data_services.ops.components.gap_analyzer import GapAnalyzer, Sample
from khai.op.tasks.base import task_profile_of
from khai.op.tasks.common import Record
from khai_data_services.ops.tasks.segmentation.referring.gap_analyzer import expression_length

GAP = task_profile_of(__name__).gap_analysis   # khai catalog: failure kinds, options, slices, version


class GroundingGapAnalyzer(GapAnalyzer):
    """Per expression:

    - ``grounding.false_presence``: a box predicted for an expression with no target (severity 1).
    - ``grounding.false_absence``: "no target" predicted although the expression has one (severity 1).
    - ``grounding.wrong_box``: the top box misses every referred region at ``minimum_iou`` (severity 1 - IoU).

    Slices: ``target_presence`` and ``expression_length`` (short <= 3 words, medium <= 8, long).
    """

    version = GAP.version
    failure_kinds = tuple(GAP.failure_kinds)
    default_options = dict(GAP.options)

    def observations(self, sample: Sample, options: Record) -> list[tuple[str, float, dict[str, Any]]]:
        """``grounding.false_presence`` of an expression without a target, else ``grounding.false_absence`` and
        ``grounding.wrong_box``.
        """
        measurement = sample.measurement
        evidence = {k: measurement[k] for k in ("gt_nt", "pred_nt", "top1_iou")}
        if measurement["gt_nt"]:
            return [("grounding.false_presence", float(not measurement["pred_nt"]), evidence)]
        missed_box = not measurement["pred_nt"] and measurement["top1_iou"] < options["minimum_iou"]
        return [("grounding.false_absence", float(measurement["pred_nt"]), evidence),
                ("grounding.wrong_box", 1 - measurement["top1_iou"] if missed_box else 0.0, evidence)]

    def slices(self, sample: Sample) -> dict[str, Any]:
        """``target_presence`` and ``expression_length`` of one expression."""
        row, measurement = sample.row, sample.measurement
        return {"target_presence": not measurement["gt_nt"],
                "expression_length": expression_length(row.get("grounding", {}).get("expression", ""))}


ANALYZER = GroundingGapAnalyzer   # the task's gap analyzer (``Task.gap_analyzer``)
