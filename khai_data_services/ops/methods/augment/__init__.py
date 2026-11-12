# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""augment: (mined pool samples, validated root-cause findings) → augmented samples (the mining & augmentation path).

Methods (one file each, registered by name):

* ``guided_augment``  Generative augmentations chosen from the root-cause findings.  (skeleton)
"""
from khai_data_services.ops.methods.augment.base import AugmentMethod
from khai_data_services.ops.methods.augment.guided_augment import GuidedAugment

__all__ = ["AugmentMethod", "GuidedAugment"]
