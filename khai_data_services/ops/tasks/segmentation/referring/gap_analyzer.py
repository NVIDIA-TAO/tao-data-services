# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analyzer for segmentation.referring.v1: wrong target-presence decisions and poor masks."""
from typing import Any

from khai_data_services.ops.components.gap_analyzer import GapAnalyzer, Sample
from khai.op.tasks.base import task_profile_of
from khai.op.tasks.common import Record

GAP = task_profile_of(__name__).gap_analysis   # khai catalog: failure kinds, options, slices, version

SHORT_EXPRESSION_WORDS = GAP.slices["short_expression_words"]   # expressions of at most this many words are "short"
MEDIUM_EXPRESSION_WORDS = GAP.slices["medium_expression_words"]   # and of at most this many "medium"; longer ones are "long"


def expression_length(expression: str) -> str:
    """The ``expression_length`` slice of a referring expression."""
    words = len(expression.split())
    if words <= SHORT_EXPRESSION_WORDS:
        return "short"
    return "medium" if words <= MEDIUM_EXPRESSION_WORDS else "long"


class ReferringGapAnalyzer(GapAnalyzer):
    """Per expression:

    - ``referring.false_presence``: a mask predicted for an expression with no target (severity 1).
    - ``referring.false_absence``: "no target" predicted although the expression has one (severity 1).
    - ``referring.low_mask_iou``: a predicted mask with IoU below ``minimum_iou`` (severity 1 - IoU).

    Slices: ``target_presence`` and ``expression_length`` (short <= 3 words, medium <= 8, long).
    """

    version = GAP.version
    failure_kinds = tuple(GAP.failure_kinds)
    default_options = dict(GAP.options)

    def observations(self, sample: Sample, options: Record) -> list[tuple[str, float, dict[str, Any]]]:
        """``referring.false_presence`` of an expression without a target, else ``referring.false_absence`` and
        ``referring.low_mask_iou``.
        """
        measurement = sample.measurement
        evidence = {k: measurement[k] for k in ("gt_nt", "pred_nt", "I", "U", "cIoU")}
        if measurement["gt_nt"]:
            return [("referring.false_presence", float(not measurement["pred_nt"]), evidence)]
        poor_mask = not measurement["pred_nt"] and measurement["cIoU"] < options["minimum_iou"]
        return [("referring.false_absence", float(measurement["pred_nt"]), evidence),
                ("referring.low_mask_iou", 1 - measurement["cIoU"] if poor_mask else 0.0, evidence)]

    def slices(self, sample: Sample) -> dict[str, Any]:
        """``target_presence`` and ``expression_length`` of one expression."""
        row = sample.row
        grounding = row.get("grounding", {})
        return {"target_presence": bool(grounding.get("regions")),
                "expression_length": expression_length(grounding.get("expression", ""))}


ANALYZER = ReferringGapAnalyzer   # the task's gap analyzer (``Task.gap_analyzer``)
