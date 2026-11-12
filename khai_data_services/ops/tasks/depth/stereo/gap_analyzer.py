# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analyzer for depth.stereo.v1: large disparity errors, outlier pixels and unusable disparities."""
from typing import Any

from khai_data_services.ops.components.gap_analyzer import GapAnalyzer, Sample
from khai.op.tasks.base import task_profile_of
from khai.op.tasks.common import Record

GAP = task_profile_of(__name__).gap_analysis   # khai catalog: failure kinds, options, slices, version

FAR_DISPARITY_PX = GAP.slices["far_disparity_px"]   # median target disparity below this is "far" (small disparities are distant surfaces)
NEAR_DISPARITY_PX = GAP.slices["near_disparity_px"]   # and above this is "near"


def disparity_range(disparity: float) -> str:
    """The ``disparity_range`` slice of a median ground-truth disparity in pixels."""
    if disparity < FAR_DISPARITY_PX:
        return f"far (<{FAR_DISPARITY_PX} px)"
    return f"mid ({FAR_DISPARITY_PX}-{NEAR_DISPARITY_PX} px)" if disparity <= NEAR_DISPARITY_PX else f"near (>{NEAR_DISPARITY_PX} px)"


class StereoDisparityGapAnalyzer(GapAnalyzer):
    """Per image pair:

    - ``stereo.high_epe``: end-point error above ``max_epe`` pixels (severity 1 - max_epe / EPE).
    - ``stereo.outliers``: D1 outlier share above ``max_d1`` (severity D1).
    - ``stereo.invalid_prediction``: non-finite or non-positive disparities (severity: their share of valid pixels).

    Slices: ``scene`` (when annotated) and ``disparity_range`` (median target disparity: far < 16 px, mid <= 64, near).
    """

    version = GAP.version
    failure_kinds = tuple(GAP.failure_kinds)
    default_options = dict(GAP.options)

    def observations(self, sample: Sample, options: Record) -> list[tuple[str, float, dict[str, Any]]]:
        """``stereo.high_epe``, ``stereo.outliers`` and ``stereo.invalid_prediction`` of one image pair."""
        measurement = sample.measurement
        pixels = measurement["valid_pixels"]
        epe, d1, invalid = measurement["epe_sum"] / pixels, measurement["d1_count"] / pixels, measurement["invalid_count"] / pixels
        evidence = {"epe": epe, "d1": d1, "invalid_fraction": invalid}
        return [("stereo.high_epe", 1 - options["max_epe"] / epe if epe > options["max_epe"] else 0.0, evidence),
                ("stereo.outliers", d1 if d1 > options["max_d1"] else 0.0, evidence),
                ("stereo.invalid_prediction", invalid, evidence)]

    def slices(self, sample: Sample) -> dict[str, Any]:
        """``scene`` (when annotated) and ``disparity_range`` (when the median disparity was measured)."""
        row, measurement = sample.row, sample.measurement
        slices = {"scene": row["scene"]} if "scene" in row else {}
        if "median_disparity" in measurement:
            slices["disparity_range"] = disparity_range(measurement["median_disparity"])
        return slices


ANALYZER = StereoDisparityGapAnalyzer   # the task's gap analyzer (``Task.gap_analyzer``)
