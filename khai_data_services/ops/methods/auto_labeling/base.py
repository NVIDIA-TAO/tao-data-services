# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The auto_labeling interface every auto_labeling method implements."""
from collections.abc import Mapping
from typing import Any

from khai.op.api import Method

from khai_data_services.ops.modules import Module


class AutoLabelingMethod(Method):
    """(selected unlabeled samples) → labels with confidence."""

    module = Module.AUTO_LABELING
    operations = ("pseudo_label",)

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Labels with confidence for ``request``'s samples; every auto_labeling method implements it."""
        raise NotImplementedError
