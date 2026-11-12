# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""verify: (labelled or generated samples, task criteria) → accepted samples; rejects go back to routing.

Methods (one file each, registered by name):

* ``vlm_verify``  VLM verification under the task criteria.  (skeleton)
"""
from khai_data_services.ops.methods.verify.base import VerifyMethod
from khai_data_services.ops.methods.verify.vlm_verify import VlmVerify

__all__ = ["VerifyMethod", "VlmVerify"]
