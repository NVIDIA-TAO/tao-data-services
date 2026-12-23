# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plug-in's Job components: a ``mine`` Job offers both selectors plus the accumulated
selection; ``select`` and ``profile`` offer theirs."""

from khai_data_services.ops.plugin import _components


def _ids(operation, options=None):
    return {component.descriptor.id
            for component in _components({"operation": operation, "options": options or {}})}


def test_mine_components_include_the_deterministic_v2_selector():
    ids = _ids("mine", {"task_profiles": ["embedding.retrieval.v1"]})
    assert "select.annotated.deterministic-v2" in ids
    assert "select.annotated.embedding-neighbors" in ids
    assert "select.accumulated" in ids


def test_select_component_is_the_mining_scores_selector():
    assert "select.annotated.mining-scores" in _ids("select")


def test_profile_component_is_the_reuse_gate():
    assert _ids("profile") == {"inspect.pool.remaining"}
