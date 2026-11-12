# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The auto_labeling interface every auto_labeling method implements."""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import Module
from khai.op.registry import Method


class AutoLabelingMethod(Method):
    """(selected unlabeled samples) → labels with confidence."""

    module = Module.AUTO_LABELING

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Labels with confidence for ``request``'s samples; every auto_labeling method implements it."""
        raise NotImplementedError
