# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analyzer for depth.metric.v1: large relative errors, few accurate pixels and unusable predictions."""
from typing import Any

from khai_data_services.ops.components.gap_analyzer import GapAnalyzer, Sample
from khai.op.tasks.base import task_profile_of
from khai.op.tasks.common import Record

GAP = task_profile_of(__name__).gap_analysis   # khai catalog: failure kinds, options, slices, version

NEAR_DEPTH_M = GAP.slices["near_depth_m"]   # median target depth below this is "near"
FAR_DEPTH_M = GAP.slices["far_depth_m"]   # and above this is "far"


def depth_range(depth: float) -> str:
    """The ``depth_range`` slice of a median target depth in meters."""
    if depth < NEAR_DEPTH_M:
        return f"near (<{NEAR_DEPTH_M} m)"
    return f"mid ({NEAR_DEPTH_M}-{FAR_DEPTH_M} m)" if depth <= FAR_DEPTH_M else f"far (>{FAR_DEPTH_M} m)"


class DepthErrorGapAnalyzer(GapAnalyzer):
    """Per image (``keys`` names the measured AbsRel and delta1):

    - ``depth.high_abs_rel``: AbsRel above ``max_abs_rel`` (severity AbsRel, capped at 1).
    - ``depth.low_delta1``: delta1 below ``minimum_delta1`` (severity 1 - delta1).
    - ``depth.invalid_prediction``: non-finite or non-positive predicted depths (severity: their share of valid pixels).

    Slices: ``scene`` (when annotated) and ``depth_range`` (median target depth: near < 5 m, mid <= 20 m, far).
    """

    version = GAP.version
    failure_kinds = tuple(GAP.failure_kinds)
    default_options = dict(GAP.options)
    keys = ("abs_rel", "delta1")

    def observations(self, sample: Sample, options: Record) -> list[tuple[str, float, dict[str, Any]]]:
        """``depth.high_abs_rel``, ``depth.low_delta1`` and ``depth.invalid_prediction`` of one image."""
        measurement = sample.measurement
        abs_rel, delta1 = (measurement[k] for k in self.keys)
        evidence = {k: measurement[k] for k in (*self.keys, "invalid_fraction")}
        return [("depth.high_abs_rel", min(1.0, abs_rel) if abs_rel > options["max_abs_rel"] else 0.0, evidence),
                ("depth.low_delta1", 1 - delta1 if delta1 < options["minimum_delta1"] else 0.0, evidence),
                ("depth.invalid_prediction", measurement["invalid_fraction"], evidence)]

    def slices(self, sample: Sample) -> dict[str, Any]:
        """``scene`` (when annotated) and ``depth_range`` (when the median depth was measured)."""
        row, measurement = sample.row, sample.measurement
        slices = {"scene": row["scene"]} if "scene" in row else {}
        if "median_depth" in measurement:
            slices["depth_range"] = depth_range(measurement["median_depth"])
        return slices


ANALYZER = DepthErrorGapAnalyzer   # the task's gap analyzer (``Task.gap_analyzer``)
