# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The data gear's own names: tao-khai lists none of them. They reach the host as text in this
gear's declarations (``gear.yaml``, ``steps.yaml``, ``components.yaml``) and in what its decisions
return.
"""

from khai.core.cv.api import Name

from khai_data_services.contracts import (
    ANALYZE,
    EMBED_CAPABILITY,  # noqa: F401  (re-exported: the capability names this gear's layouts use)
    MINE,
    PROFILE,
    PSEUDO_LABEL,
    SCORE_CAPABILITY,  # noqa: F401
)

class StopCause(Name):
    """What a step of this gear ends a run with (a ``stop_if`` item's ``cause``); ``gear.yaml``
    ``stops`` gives each one's contract reason.
    """

    ROUTING_REQUIRES_REVIEW = "routing_requires_review"  # a failure no routing rule covers
    NO_PROXY_FAILURES = "no_proxy_failures"              # nothing left to fix on the proxy set
    NO_UNUSED_TRAINING_CANDIDATES = "no_unused_training_candidates"  # mining selected no sample


STOP_CAUSES = StopCause.values()


# ---- operations of the gear's own: valid because the data image offers them in its describe
# document, not because tao-khai lists them (``khai.core.cv.vocab.Operation`` keeps only its own).
# ``contracts.py`` holds the rest — the ops may import contracts but never this package.
class GearOperation(Name):
    """An operation the data image offers that this gear's rules name."""

    SELECT = "select"      # the selection read from the mining scores a model's ``score`` Job saved
    AUGMENT = "augment"
    GENERATE = "generate"
    VERIFY = "verify"


OPERATIONS = (*GearOperation.values(), MINE, ANALYZE, PSEUDO_LABEL, PROFILE)


# ---- the root causes a failure mode may name (the ``decide.failure-modes`` decision's answer)
class RootCause(Name):
    """The likely causes of an unmet KPI a root-cause report names (``Cause.cause``)."""

    DATA_COVERAGE = "data_coverage"
    LABEL_NOISE = "label_noise"
    CAPACITY = "capacity"
    EMBEDDER_MISMATCH = "embedder_mismatch"
    DISTRIBUTION_SHIFT = "distribution_shift"
    UNMAPPED_FAILURE = "unmapped_failure"
    BUDGET = "budget"
