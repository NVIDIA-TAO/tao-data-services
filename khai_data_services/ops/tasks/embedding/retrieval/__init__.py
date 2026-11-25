# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Embedding retrieval task support, including its gap analyzer and PAS mining."""
from importlib import import_module

__all__ = ["RetrievalGapAnalyzer"]


def __getattr__(name):
    # Archive replay only needs NumPy. Load the Khai analyzer when requested.
    if name == "RetrievalGapAnalyzer":
        return import_module(".gap_analyzer", __name__).RetrievalGapAnalyzer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
