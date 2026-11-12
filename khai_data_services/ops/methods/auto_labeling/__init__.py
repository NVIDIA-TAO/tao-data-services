# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""auto_labeling: (selected unlabeled samples) → labels with confidence.

Methods (one file each, registered by name):

* ``model_pseudo_label``  Pseudo-labels from the current teacher, kept above a confidence threshold.  (skeleton)

Planned, add one file each when needed:

* ``vlm_label`` (open-vocabulary / VLM labeler)
* ``ensemble_vote`` (agreement of several models)
"""
from khai_data_services.ops.methods.auto_labeling.base import AutoLabelingMethod
from khai_data_services.ops.methods.auto_labeling.model_pseudo_label import ModelPseudoLabel

__all__ = ["AutoLabelingMethod", "ModelPseudoLabel"]
