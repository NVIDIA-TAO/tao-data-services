# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``MiningResult`` (``khai_data_services.contracts``): the selection evidence a mining method returns."""
import json

import pytest
from khai_data_services.contracts import MiningResult


def test_a_mining_result_roundtrips_and_rejects_another_version_and_foreign_evidence():
    evidence = dict(
        uncertainty=0.8, model_id="weights:v1", context_id="prompts:v1", diagnostics={"entropy": 0.8}
    )
    record = dict(
        schema_version=1,
        matches=[
            dict(
                sample_id="a",
                reason="uncertainty_exploration",
                acquisition_score=0.8,
                uncertainty=0.8,
                novelty=0.5,
            )
        ],
        summary={"selected": 1},
        evidence={"a": evidence},
    )
    assert json.loads(MiningResult.parse(record).model_dump_json())["evidence"]["a"] == evidence
    with pytest.raises(ValueError):
        MiningResult.parse(record | {"schema_version": 2})
    with pytest.raises(ValueError, match="selected"):
        MiningResult.parse(record | {"evidence": {"other": evidence}})
