# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mining & augmentation: generative augmentations of mined pool samples, chosen from validated root-cause findings.

Skeleton: registered, not built yet. Until it is, the host refuses a workflow with an augment step (``not_implemented``)
before any Job runs.
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode, Method
from khai.core.errors import CapabilityError
from khai.op.registry import register
from khai_data_services.ops.methods.augment.base import AugmentMethod


@register(Method.GUIDED_AUGMENT)
class GuidedAugment(AugmentMethod):
    """Mining & augmentation: generative augmentations of mined pool samples, chosen from validated root-cause findings."""

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Not built yet: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "augment.guided_augment is designed, not built yet")
