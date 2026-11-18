# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gap_analysis: (saved predictions, labels, task profile) → failure report: failure kinds, slices, ranked failure groups.

Methods (one file each, registered by name):

* ``task_metrics``  Failure kinds and slices from the task's own metrics and gap analyzer.  (skeleton)
* ``astra_attribute``  Attribute-group failures ranked by impact and verified by a VLM (Astra).

Planned, add one file each when needed:

* ``embedding_clusters`` (cluster failures in embedding space)
* ``vlm_captions`` (describe failure groups with a VLM)
"""
from khai_data_services.ops.methods.gap_analysis.astra.astra_attribute import AstraAttribute
from khai_data_services.ops.methods.gap_analysis.base import GapAnalysisMethod
from khai_data_services.ops.methods.gap_analysis.deterministic.task_metrics import TaskMetrics

__all__ = ["AstraAttribute", "GapAnalysisMethod", "TaskMetrics"]
