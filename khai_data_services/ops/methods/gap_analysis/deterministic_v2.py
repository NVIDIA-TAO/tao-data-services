# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``gap_analysis.deterministic_v2``: the lowest-AP validation queries of each dataset and difficulty, scored with the
model's own encoders, grouped by the attribute confusion their ranking shows. The task's package does the work
(``ops/tasks``' ``DETERMINISTIC_V2``, picked by the identity's task profile and the rows).

Request (``run``): ``rows`` (the validation rows), their ``images`` folder, ``encode`` (the pack's ``embed``), ``vocab_dir``
(optional) and ``identity`` (``model``, ``task_profile``, ``protocol`` of the report).
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import COMPONENT_VERSION, Method
from khai.op.registry import register

from khai_data_services.ops.methods.gap_analysis.base import GapAnalysisMethod
from khai_data_services.ops.tasks import deterministic_v2


@register(Method.DETERMINISTIC_V2)
class DeterministicV2(GapAnalysisMethod):
    """Lowest-AP gaps and their attribute confusions, from the model's own scores."""

    version = COMPONENT_VERSION

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The gap report of ``request`` (see the module docstring); ValueError when no task package applies."""
        task = deterministic_v2(request["identity"]["task_profile"], request["rows"])
        return task.gap_report(request, self.params)
