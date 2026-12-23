# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task profiles (``<category>/<name>.yaml``) the data gear's test run declares through
``ConfigSpec.tasks`` when no installed plug-in declares a ``tasks`` package: copies of the model
stack's ``khai_pytorch.config.tasks`` documents, so the suites see the real task ids, categories
and contracts without depending on the model gear. Regenerate by copying that package's yaml
files here when a profile changes.
"""
