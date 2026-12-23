# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``mining`` method params: how pool samples near the failures are picked (shapes only; values: the
method's declared ``defaults``). ``HybridMiningParams`` is a shared contract — this gear writes it
into the ``score`` request and the model's mining script reads it — and stays in
``khai.core.cv.schema.mining``.
"""

from khai.core.cv.api import HybridMiningParams  # noqa: F401  (shared contract; re-export)

from khai_data_services.contracts import (  # noqa: F401  (shared with this gear's rules)
    KnnEmbedding,
    MiningDeterministicV2,
)
