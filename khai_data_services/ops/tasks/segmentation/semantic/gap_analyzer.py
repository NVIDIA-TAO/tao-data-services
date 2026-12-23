# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analyzer for segmentation.semantic.v1: which pixels and classes the model gets wrong, and how."""
from typing import Any, ClassVar

from khai.op.api import Record

from khai_data_services.ops.components.gap_analyzer import GapAnalyzer, Sample
from khai_data_services.ops.tasks.common import fraction
from khai_data_services.ops.tasks.settings import analyzer_settings

GAP = analyzer_settings(__file__)


class SemanticIoUGapAnalyzer(GapAnalyzer):
    """Per image:

    - ``semantic.low_iou``: mean IoU over the classes in play is below ``minimum_iou`` (severity 1 - IoU).
    - ``semantic.missed_class``: target classes with no correctly predicted pixel (severity: their share of target classes).
    - ``semantic.class_confusion``: a target class whose pixels mostly go to one other class (severity: that share, when
      at least ``minimum_confusion``).
    - ``semantic.spurious_class``: pixels predicted as classes absent from the target (severity: their share of valid
      pixels, when above ``max_spurious_fraction``). A confusion into an absent class is also spurious.

    Slices: ``class`` (target classes) and ``confusion`` (``"<target>-><predicted>"`` pairs above ``minimum_confusion``).
    """

    version = GAP.version
    failure_kinds = tuple(GAP.failure_kinds)
    default_options: ClassVar[dict[str, object]] = dict(GAP.options)

    def confusions(self, measurement: Record, options: Record) -> dict[str, float]:
        """``{"<target>-><predicted>": share of the target class's pixels}`` for shares at least ``minimum_confusion``."""
        counts = measurement["class_counts"]
        pairs = {}
        for label, confusion in measurement.get("confusions", {}).items():
            share = confusion["pixels"] / counts[label]["target"]
            if share >= options["minimum_confusion"]:
                pairs[f"{label}->{confusion['class']}"] = share
        return pairs

    def observations(self, sample: Sample, options: Record) -> list[tuple[str, float, dict[str, Any]]]:
        """The four ``semantic.*`` failures of one image."""
        measurement = sample.measurement
        counts = measurement["class_counts"]
        present = {label: c for label, c in counts.items() if c["target"]}
        missed = sorted(label for label, c in present.items() if c["intersection"] == 0)
        # A class absent from the target has a union of exactly its predicted pixels.
        spurious = {label: c["union"] for label, c in counts.items() if not c["target"]}
        spurious_share = sum(spurious.values()) / measurement["valid_pixels"]
        confusions = self.confusions(measurement, options)
        iou = measurement["mean_iou"]
        evidence = {"mean_iou": iou, "pixel_accuracy": measurement["pixel_accuracy"], "missed_classes": missed,
                    "confusions": confusions, "spurious_classes": sorted(spurious), "spurious_fraction": spurious_share}
        return [("semantic.low_iou", 1 - iou if iou < options["minimum_iou"] else 0.0, evidence),
                ("semantic.missed_class", fraction(len(missed), len(present)), evidence),
                ("semantic.class_confusion", max(confusions.values(), default=0.0), evidence),
                ("semantic.spurious_class", spurious_share if spurious_share > options["max_spurious_fraction"] else 0.0, evidence)]

    def slices(self, sample: Sample) -> dict[str, Any]:
        """``class`` (target classes) and, when any, ``confusion`` pairs (at ``minimum_confusion``)."""
        measurement = sample.measurement
        slices = {"class": sorted(int(label) for label, c in measurement["class_counts"].items() if c["target"])}
        confusions = sorted(self.confusions(measurement, self.current_options or self.options()))
        return {**slices, "confusion": confusions} if confusions else slices


ANALYZER = SemanticIoUGapAnalyzer   # the task's gap analyzer (``Task.gap_analyzer``)
