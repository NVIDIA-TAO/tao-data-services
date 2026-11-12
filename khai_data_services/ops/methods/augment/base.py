# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The augment interface every augment method implements."""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import Module
from khai.op.registry import Method


class AugmentMethod(Method):
    """(mined pool samples, validated root-cause findings) → augmented samples for the round's selection."""

    module = Module.AUGMENT

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The augmented samples for ``request``; every augment method implements it."""
        raise NotImplementedError
