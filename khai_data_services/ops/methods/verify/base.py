# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The verify interface every verify method implements."""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import Module
from khai.op.registry import Method


class VerifyMethod(Method):
    """(labelled or generated samples, task criteria) → accepted samples and the rejected count (rejects go back to routing)."""

    module = Module.VERIFY

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The accepted samples and the rejected count for ``request``; every verify method implements it."""
        raise NotImplementedError
