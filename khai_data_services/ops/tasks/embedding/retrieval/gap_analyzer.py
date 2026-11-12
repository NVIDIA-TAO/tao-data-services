# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analyzer for embedding.retrieval.v1: queries the embedding retrieves badly, and what it confuses them with."""
from typing import Any

from khai_data_services.ops.components.gap_analyzer import GapAnalyzer, Sample
from khai.op.tasks.base import task_profile_of
from khai.op.tasks.common import Record

GAP = task_profile_of(__name__).gap_analysis   # khai catalog: failure kinds, options, slices, version


class RetrievalGapAnalyzer(GapAnalyzer):
    """Per evaluable query (gallery-only rows and queries without relevant items carry no evidence):

    - ``retrieval.miss_at_1``: the nearest gallery item has another identity (severity 1).
    - ``retrieval.low_ap``: average precision below ``minimum_ap`` (severity 1 - AP).

    Slices: ``identity`` and, for misses, ``confused_with`` (the identity of the wrong nearest neighbour).
    """

    version = GAP.version
    failure_kinds = tuple(GAP.failure_kinds)
    default_options = dict(GAP.options)

    def observations(self, sample: Sample, options: Record) -> list[tuple[str, float, dict[str, Any]]]:
        """``retrieval.miss_at_1`` and ``retrieval.low_ap`` of an evaluable query; none for any other row."""
        measurement = sample.measurement
        if not measurement.get("evaluable"):
            return []
        evidence = {k: measurement.get(k) for k in ("average_precision", "recall_at_1", "recall_at_5", "margin", "nearest_identity")}
        ap = measurement["average_precision"]
        return [("retrieval.miss_at_1", float(not measurement["recall_at_1"]), evidence),
                ("retrieval.low_ap", 1 - ap if ap < options["minimum_ap"] else 0.0, evidence)]

    def slices(self, sample: Sample) -> dict[str, Any]:
        """``identity`` and, for a miss at 1, ``confused_with``."""
        row, measurement = sample.row, sample.measurement
        slices = {"identity": str(row["identity"])}
        missed = measurement.get("evaluable") and not measurement["recall_at_1"]
        if missed and measurement.get("nearest_identity") is not None:
            slices["confused_with"] = measurement["nearest_identity"]
        return slices


ANALYZER = RetrievalGapAnalyzer   # the task's gap analyzer (``Task.gap_analyzer``)
