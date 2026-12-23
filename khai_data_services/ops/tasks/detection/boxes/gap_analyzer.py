# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analyzer for detection.boxes.v1 (and, through ``ObjectMatchingGapAnalyzer``, instance masks)."""
from typing import Any, ClassVar

from khai.op.api import Record

from khai_data_services.ops.components.gap_analyzer import GapAnalyzer, Sample
from khai_data_services.ops.tasks.common import errors_at, fraction, mean
from khai_data_services.ops.tasks.settings import analyzer_settings

GAP = analyzer_settings(__file__)


class ObjectMatchingGapAnalyzer(GapAnalyzer):
    """Per image, for predictions above ``score_threshold`` matched to targets at the match IoU (the first COCO
    threshold of the Job that measured them; 0.5 in COCO):

    - ``<prefix>.missed``: targets left unmatched (severity: share of targets).
    - ``<prefix>.false_positive``: predictions on background (severity: share of confident predictions).
    - ``<prefix>.class_confusion``: unmatched predictions that overlap a target of another class at the match IoU
      (severity: share of confident predictions); these are not counted as background false positives.
    - ``<prefix>.poor_localization``: matches with IoU below ``localization_iou`` (severity: share of matches).

    Slices: ``class`` (target classes), ``target_presence`` and ``object_size`` (the protocol's size bins, e.g. COCO
    small / medium / large).
    Shared by the matching-based tasks; ``prefix`` names the kinds.
    """

    prefix = "detection"
    version = GAP.version
    failure_kinds = tuple(GAP.failure_kinds)
    default_options: ClassVar[dict[str, object]] = dict(GAP.options)

    def observations(self, sample: Sample, options: Record) -> list[tuple[str, float, dict[str, Any]]]:
        """The four ``<prefix>.*`` matching failures of one image at ``score_threshold``."""
        measurement = sample.measurement
        errors = errors_at(measurement, options["score_threshold"])
        confused = sum(p.get("class_confused", False) for p in errors["unmatched"])
        background = errors["false_positives"] - confused
        loose = [iou for iou in errors["matched_ious"] if iou < options["localization_iou"]]
        evidence = {"matched": errors["matched"], "false_positives": background, "class_confusions": confused,
                    "missed": errors["missed"], "matched_mean_iou": mean(errors["matched_ious"])}
        confident = errors["matched"] + errors["false_positives"]
        return [(f"{self.prefix}.missed", fraction(errors["missed"], measurement["num_targets"]), evidence),
                (f"{self.prefix}.false_positive", fraction(background, confident), evidence),
                (f"{self.prefix}.class_confusion", fraction(confused, confident), evidence),
                (f"{self.prefix}.poor_localization", fraction(len(loose), errors["matched"]), evidence)]

    def slices(self, sample: Sample) -> dict[str, Any]:
        """``class`` and ``target_presence``, and ``object_size`` when the image has targets of a measured size."""
        measurement = sample.measurement
        slices = {"class": sorted(measurement["targets_per_class"]), "target_presence": measurement["num_targets"] > 0}
        sizes = sorted(size for size, count in measurement.get("targets_per_size", {}).items() if count)
        return {**slices, "object_size": sizes} if sizes else slices


class BoxDetectionGapAnalyzer(ObjectMatchingGapAnalyzer):
    """``detection.*`` failures for class-labelled boxes."""


ANALYZER = BoxDetectionGapAnalyzer   # the task's gap analyzer (``Task.gap_analyzer``)
