# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""VLM verification: accept labelled or generated samples under the task criteria; rejects go back to routing.

Skeleton: registered, not built yet. Until it is, the host refuses a workflow with a verify step (``not_implemented``)
before any Job runs.
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode, Method
from khai.core.errors import CapabilityError
from khai.op.registry import register
from khai_data_services.ops.methods.verify.base import VerifyMethod


@register(Method.VLM_VERIFY)
class VlmVerify(VerifyMethod):
    """VLM verification: accept labelled or generated samples under the task criteria; rejects go back to routing."""

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Not built yet: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "verify.vlm_verify is designed, not built yet")
