# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``gap_analysis.deterministic_v2``: the lowest-AP validation queries of each dataset and difficulty, scored with
the analyzed evaluation's own vectors, grouped by the attribute confusion their ranking shows. The task's package
does the work (``ops/tasks``' ``DETERMINISTIC_V2``, picked by the identity's task profile and the rows).

Request (``run``): ``rows`` (the validation rows), their ``images`` folder (None when vectors are given), ``encode``
(``known_vectors`` of the evaluation's embeddings), ``vocab_dir`` (optional) and ``identity`` (``model``,
``task_profile``, ``protocol`` of the report).
"""
from collections.abc import Mapping
from typing import Any, ClassVar

from khai.core.cv.api import COMPONENT_VERSION
from khai.op.api import register

from khai_data_services.ops.methods.gap_analysis import params
from khai_data_services.ops.methods.gap_analysis.base import GapAnalysisMethod
from khai_data_services.ops.tasks import deterministic_v2


@register("deterministic_v2")
class DeterministicV2(GapAnalysisMethod):
    """Lowest-AP gaps and their attribute confusions, from the evaluation's own scores."""

    version = COMPONENT_VERSION
    params_model = params.DeterministicV2
    defaults: ClassVar[dict] = {"gap_fraction": 0.25, "max_gap_queries": 10000, "evidence_depth": 20}

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The gap report of ``request`` (see the module docstring); ValueError when no task package applies."""
        task = deterministic_v2(request["identity"]["task_profile"], request["rows"])
        return task.gap_report(request, self.params)
