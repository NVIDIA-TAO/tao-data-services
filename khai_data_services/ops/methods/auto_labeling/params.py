# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``auto_labeling`` method params: how the mined samples are labelled (shapes only; values: the method's
declared ``defaults``).
"""

from khai.core.cv.api import Document, Fraction


class ModelPseudoLabel(Document):
    """Pseudo-labels from the current teacher's predictions, kept above a confidence."""

    min_confidence: Fraction  # labels below this confidence are dropped
