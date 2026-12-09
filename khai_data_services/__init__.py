# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""khai-data-services: the KHAI data gear's ops (the `data` stack plug-in: gap analysis, mining,
augmentation, generation, auto-labeling, verification and the dataset services). The gear's rules
(steps and decisions for the host's workflow runner) are khai's, khai.harness.cv.runner.gears.data_gear."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("khai-data-services")
except PackageNotFoundError:  # Allow imports from an uninstalled source checkout.
    __version__ = "0+uninstalled"
