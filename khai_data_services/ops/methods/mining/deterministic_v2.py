# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``mining.deterministic_v2``: for each ``gap_analysis.deterministic_v2`` gap's confusion, positive pool pairs (the
asked value) and contrast ones (the confused value), the query's other attributes unchanged, nearest by caption.
The task's package does the work (``ops/tasks``' ``DETERMINISTIC_V2``, picked by the identity's task profile and
the proxy rows).

Request (``run``): ``proxy`` and ``pool`` rows, their ``proxy_images`` / ``pool_images`` folders (None when vectors
are given), ``encode`` (``known_vectors`` of the vectors the Job read), ``exclude`` (pool ids mined before),
``gap_params`` (the gap analysis' params), ``gap_report`` (optional: the round's saved report, whose gaps are
mined), ``proxy_vectors`` (optional: the analyzed evaluation's proxy vectors by sample id, so the gap captions are
not encoded again), ``vocab_dir`` (optional) and ``identity``.
"""
from collections.abc import Mapping
from typing import Any, ClassVar

from khai.op.api import register

from khai_data_services.ops.methods.mining import params
from khai_data_services.ops.methods.mining.base import MiningMethod
from khai_data_services.ops.tasks import deterministic_v2


@register("deterministic_v2")
class DeterministicV2Mining(MiningMethod):
    """Positive and contrast pool pairs for the gaps' attribute confusions."""

    params_model = params.MiningDeterministicV2
    defaults: ClassVar[dict] = {"neighbors_per_query": 25, "max_samples": None}

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """``{"report", "selection"}`` of ``request`` (see the module docstring); ValueError when no task package
        applies."""
        task = deterministic_v2(request["identity"]["task_profile"], request["proxy"])
        report, selection = task.select(request, self.params)
        return {"report": report, "selection": selection}
