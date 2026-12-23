# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Analyzer helpers: what this stack's gap analyzers read from a task's measurements.

Not scoring — the per-image matching records the model stack's scorers write, read back for error
counting, and the small aggregations the failure rules apply.
"""
from collections.abc import Iterable
from typing import Any

import numpy as np
from khai.op.api import Record


def errors_at(measurement: Record, score_threshold: float) -> dict[str, Any]:
    """Matched / false-positive / missed counts at the match IoU (the measurement's first COCO threshold) for
    predictions scoring at least ``score_threshold`` (ignored crowd matches left out), with the ``unmatched``
    predictions and the ``matched_ious``.
    """
    kept = [p for p in measurement["predictions"] if p["score"] >= score_threshold and p["outcomes"][0] >= 0]
    matched = [p for p in kept if p["outcomes"][0] == 1]
    return {"matched": len(matched), "false_positives": len(kept) - len(matched), "unmatched": [p for p in kept if p["outcomes"][0] == 0],
            "missed": measurement["num_targets"] - len(matched), "matched_ious": [p["iou"] for p in matched]}


def fraction(part: float, whole: float) -> float:
    """``part / whole``, or 0 when ``whole`` is 0."""
    return part / whole if whole else 0.0


def mean(values: Iterable[float]) -> float:
    """Mean of ``values``, or 0 when there are none."""
    values = list(values)
    return float(np.mean(values)) if values else 0.0
