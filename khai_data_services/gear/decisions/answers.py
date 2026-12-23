# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What an answer to each of the data gear's decision points may say: the models ``gear.yaml``'s
``answer`` schemas are generated from (``scripts/make_declarations.py``) and the rules
check a submitted answer against. tao-khai holds only what every answer carries (``Answer``).
"""

from khai.core.cv.api import Object, non_empty
from khai.core.cv.api import Answer


class FailureModesDecision(Answer):
    """The ``failure_modes`` answer: the failure modes and root causes from the gap report."""

    failure_modes: non_empty(Object)  # {mode, root_cause, samples} per failure group


class RoutingDecision(Answer):
    """The ``routing`` answer: an allowed fix per failure kind."""

    routes: dict[str, str]  # failure kind -> fix
