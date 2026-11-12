# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pseudo-labels from the current teacher, kept above a confidence threshold.

Skeleton: registered, not implemented yet. Today's code: flows.py (pseudo_label) + _data/components/data_enhancer.py.
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode, Hook, Method
from khai.core.errors import CapabilityError
from khai.op.registry import register
from khai_data_services.ops.methods.auto_labeling.base import AutoLabelingMethod


@register(Method.MODEL_PSEUDO_LABEL)
class ModelPseudoLabel(AutoLabelingMethod):
    """Pseudo-labels from the current teacher, kept above a confidence threshold."""

    requires = (Hook.PREDICT,)

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """A skeleton: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "auto_labeling.model_pseudo_label is a skeleton (today: flows.py (pseudo_label) + _data/components/data_enhancer.py)")
