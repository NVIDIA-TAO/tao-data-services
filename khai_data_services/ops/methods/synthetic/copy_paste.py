# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paste object instances from the training set onto new backgrounds.

Skeleton: registered, not implemented yet. Today's code: none yet (op ``generate`` is contracted, pending).
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode, Method
from khai.core.errors import CapabilityError
from khai.op.registry import register
from khai_data_services.ops.methods.synthetic.base import SyntheticMethod


@register(Method.COPY_PASTE)
class CopyPaste(SyntheticMethod):
    """Paste object instances from the training set onto new backgrounds."""

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """A skeleton: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "synthetic.copy_paste is a skeleton (today: none yet (op `generate` is contracted, pending))")
