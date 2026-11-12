# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""khai-data-services: the KHAI data gear — its rules (steps and decisions for the host's workflow runner) and
its ops (the `data` stack plug-in: gap analysis, mining, augmentation, generation, auto-labeling,
verification and the dataset services)."""
from importlib.metadata import version

__version__ = version("khai-data-services")
