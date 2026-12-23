# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pseudo-labels from the current teacher, kept above a confidence threshold.

The DEFT ``auto_label`` step runs it as the ``pseudo_label`` operation's Job: the method declares
the Job's ``auto_labeling`` choice (its ``min_confidence`` param) and ``flows.pseudo_label`` does
the work; ``run`` is the same service for a component Job that binds the module.
"""
from collections.abc import Mapping
from typing import Any, ClassVar

from khai.core.cv.api import ErrorCode, Hook, ValidationError
from khai.op.api import register

from khai_data_services.ops.methods.auto_labeling import params
from khai_data_services.ops.methods.auto_labeling.base import AutoLabelingMethod
from khai_data_services.ops.modules import Module


@register("model_pseudo_label")
class ModelPseudoLabel(AutoLabelingMethod):
    """Pseudo-labels from the current teacher, kept above a confidence threshold."""

    params_model = params.ModelPseudoLabel
    defaults: ClassVar[dict] = {"min_confidence": 0.5}
    requires = (Hook.PREDICT,)

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``pseudo_label`` operation's service under this method's params: ``request`` is the
        Job's options (``dataset``, ``predictions``, ``task_profiles``) and ``context`` the Job's
        (its artifacts); the ``auto_labeling`` choice is this method (``self.params``).
        """
        if context is None:
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                "auto_labeling.model_pseudo_label runs inside a Job: it reads the dataset and "
                "predictions there")
        from khai_data_services.ops import flows  # noqa: PLC0415  # local: flows reads ops.analysis mid-import

        methods = {**dict(request.get("methods") or {}),
                   Module.AUTO_LABELING: {"name": self.name, "params": dict(self.params)}}
        return flows.pseudo_label({**request, "methods": methods}, context.artifacts)
