# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The names of the data stack's modules, listed nowhere in tao-khai. A module is declared
by the base class of its methods (``ops/methods/<module>/base.py``) and described under
``capabilities.methods`` as ``<module>.<method>``.
"""

from khai.core.cv.api import Name


class Module(Name):
    """A module this stack's methods declare."""

    GAP_ANALYSIS = "gap_analysis"  # failures, slices and ranked failure groups from saved predictions
    MINING = "mining"              # pick pool samples near the failures
    AUTO_LABELING = "auto_labeling"  # label the picked samples
    AUGMENT = "augment"            # generative augmentations chosen from root-cause findings
