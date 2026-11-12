# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task gap analyzers this stack provides: one ``<category>/<name>/gap_analyzer.py`` per task profile.

The task's scoring stays in ``khai.op.tasks``; its analyzer lives here, registered for
``Task.gap_analyzer`` and offered as the ``analyze`` Job's components (``khai_data_services.ops.analyzers``).
"""
