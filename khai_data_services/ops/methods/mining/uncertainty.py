# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Uncertainty exploration's ranking: the next sample by prediction uncertainty and novelty.

The uncertainty itself is the model stack's evidence (``PredictionEvidence.uncertainty``, read
from the mining scores); it is not a calibrated probability of model error.
"""

from collections.abc import Callable, Iterable, Mapping

from khai_data_services.contracts import Match, MatchReason


def select_uncertain(
    sample_ids: Iterable[str], uncertainty: Mapping[str, float],
    novelty: Callable[[str], float], diversity_weight: float,
    check_cancelled: Callable[[], None],
) -> Match | None:
    """Rank eligible samples using current novelty; sample ID breaks score ties."""
    best = None
    for sample_id in sorted(sample_ids):
        check_cancelled()
        distance = novelty(sample_id)
        score = (1 - diversity_weight) * uncertainty[sample_id] + diversity_weight * distance
        if best is None or score > best.acquisition_score:
            best = Match(
                sample_id=sample_id, reason=MatchReason.UNCERTAINTY_EXPLORATION,
                acquisition_score=score, uncertainty=uncertainty[sample_id], novelty=distance,
            )
    return best
