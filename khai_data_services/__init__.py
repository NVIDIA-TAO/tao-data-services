# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""khai-data-services: the KHAI data gear's ops (the `data` stack plug-in: gap analysis, mining,
augmentation, generation, auto-labeling, verification and the dataset services). The gear's rules
(its steps and decisions on the host) are khai's: khai/skills/data-gear and khai.harness.cv.deft."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("khai-data-services")
except PackageNotFoundError:  # Allow imports from an uninstalled source checkout.
    __version__ = "0+uninstalled"
