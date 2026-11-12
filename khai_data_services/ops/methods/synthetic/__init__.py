# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""synthetic: (failure groups, task generation spec) → new labeled samples.

Methods (one file each, registered by name):

* ``copy_paste``  Paste object instances from the training set onto new backgrounds.  (skeleton)

Planned, add one file each when needed:

* ``diffusion`` (text / image-conditioned generation)
* ``simulation`` (rendered scenes)
"""
from khai_data_services.ops.methods.synthetic.base import SyntheticMethod
from khai_data_services.ops.methods.synthetic.copy_paste import CopyPaste

__all__ = ["SyntheticMethod", "CopyPaste"]
