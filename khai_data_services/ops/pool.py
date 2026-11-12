# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pool status: how many annotated pool samples have not been trained on yet (reads the pool's label file).

The runner's ``check_pool`` step stops the data gear when the count is zero (``annotated_pool_exhausted``). The identity
policy it reports is the Job's (``options.pool.identity_policy``, resolved by the host).
"""
from khai.op.documents import SCHEMA_VERSION
from khai.core.cv.schema import ComponentDescriptor
from khai.core.cv.vocab import COMPONENT_VERSION, ComponentId, ComponentKind, Role
from khai.op.datasets import dataset_rows


class ReuseGate:
    """The pool checker component (reused data checker): it counts the pool samples not yet trained on, before proxy
    diagnosis, so an exhausted pool stops early.
    """

    descriptor = ComponentDescriptor(id=ComponentId.POOL_CHECKER, version=COMPONENT_VERSION, kind=ComponentKind.CHECKER,
                                     description="Count unused annotated sample identities before proxy diagnosis.")

    def invoke_with_context(self, request, context):
        """The count of pool samples not yet trained on and the Job's identity policy (read before any data).

        ``request``: the ``pool`` snapshot and ``exclude``, the sample ids of earlier rounds (one list per round); an
        excluded id the pool lacks raises ValueError.
        """
        policy = context.resolved.identity_policy()     # the Job's; fails before any data is read when it is missing
        _, rows, _ = dataset_rows(context.artifacts, request["pool"], Role.MINING_POOL)
        excluded = {key for group in request["exclude"] for key in group}
        if excluded - rows.keys():
            raise ValueError("Previously trained identities are not in this pool")
        return {"schema_version": SCHEMA_VERSION, "count": len(rows.keys() - excluded),
                "identity_policy": policy}
