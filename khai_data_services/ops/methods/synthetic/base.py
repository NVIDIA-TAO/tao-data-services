# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The synthetic interface every synthetic method implements."""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import Module
from khai.op.registry import Method


class SyntheticMethod(Method):
    """(failure groups, task generation spec) → new labeled samples."""

    module = Module.SYNTHETIC

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The new labeled samples for ``request``; every synthetic method implements it."""
        raise NotImplementedError
