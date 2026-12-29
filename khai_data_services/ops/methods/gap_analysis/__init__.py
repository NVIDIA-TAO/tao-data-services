# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gap_analysis: (saved predictions, labels, task profile) → failure report: failure kinds, slices, ranked failure groups.

Methods (one file each, registered by name):

* ``task_metrics``  Failure kinds and slices from the task's own metrics and gap analyzer.  (skeleton)
* ``astra_attribute``  Attribute-group failures ranked by impact and verified by a VLM (Astra).
* ``astra_discover``  Failure types a VLM (Astra) defines from a described sample of the failing queries.
* ``deterministic_v2``  Lowest-AP queries and their attribute confusions, scored with the model (the task's package).

Planned, add one file each when needed:

* ``embedding_clusters`` (cluster failures in embedding space)
* ``vlm_captions`` (describe failure groups with a VLM)
"""
from khai_data_services.ops.methods.gap_analysis.astra.astra_attribute import AstraAttribute
from khai_data_services.ops.methods.gap_analysis.astra.astra_discover import AstraDiscover
from khai_data_services.ops.methods.gap_analysis.base import GapAnalysisMethod
from khai_data_services.ops.methods.gap_analysis.deterministic.task_metrics import TaskMetrics
from khai_data_services.ops.methods.gap_analysis.deterministic_v2 import DeterministicV2

__all__ = ["AstraAttribute", "AstraDiscover", "DeterministicV2", "GapAnalysisMethod", "TaskMetrics"]
