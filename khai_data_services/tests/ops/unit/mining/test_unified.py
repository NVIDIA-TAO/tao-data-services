# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Observable selection, leakage screening, provenance and cancellation behavior."""

import math
from dataclasses import replace

import numpy as np
import pytest
from khai.core.cv.schema.methods.mining import HybridMiningParams
from khai.core.cv.schema.mining import (
    Exclusions,
    MiningResult,
    PredictionEvidence,
    SampleIdentity,
)
from khai.core.cv.vocab import Method, Module

from khai.op import registry
from khai_data_services.ops.methods.mining.base import MiningBatch, MiningSample
from khai_data_services.ops.methods.mining.hybrid import HybridMining, HybridSelection
from khai_data_services.ops.methods.mining.utils import embedding, unit_rows
from khai.op.vectors import unit


def policy(**changes):
    values = dict(
        max_samples=2,
        neighbors_per_query=2,
        candidate_multiplier=4,
        min_similarity=0.8,
        hard_min_similarity=0.6,
        similarity_step=0.1,
        duplicate_similarity=0.9999,
        exploration_fraction=0.5,
        diversity_weight=0.0,
        chunk_size=2,
    )
    return HybridMiningParams(**(values | changes))


def sample(key, vector, uncertainty=0.5):
    return MiningSample(
        SampleIdentity(sample_id=key), vector, "space", PredictionEvidence(uncertainty=uncertainty, model_id="model", context_id="context")
    )


def batch(candidates, queries=()):
    return MiningBatch(candidates, queries, "space", "model", "context")


def test_exploration_finds_uncertainty_outside_known_failure_neighborhoods():
    candidates = [
        sample("near", [0.9, 0.4], 0.1),
        sample("hidden", [0, 1], 0.95),
        sample("duplicate", [1, 0], 1),
    ]
    result = mine(batch(candidates, [sample("failure", [1, 0])]), policy())
    assert [match.sample_id for match in result.matches] == ["near", "hidden"]
    assert [match.reason for match in result.matches] == [
        "failure_neighbor",
        "uncertainty_exploration",
    ]
    assert result.matches[1].query_sample_id is None
    assert result.evidence["hidden"].uncertainty == 0.95
    assert result.summary["prediction_model_id"] == "model"


def test_round_robin_queries_share_unique_candidates_deterministically():
    candidates = [sample("shared", [1, 1]), sample("north", [0.2, 1]), sample("east", [1, 0.2])]
    queries = [sample("q1", [1, 0]), sample("q2", [0, 1])]
    result = mine(batch(candidates, queries), policy(exploration_fraction=0))
    assert [(m.sample_id, m.query_sample_id) for m in result.matches] == [
        ("east", "q1"),
        ("north", "q2"),
    ]
    reversed_result = mine(
        batch(candidates[::-1], queries[::-1]), policy(exploration_fraction=0, chunk_size=1)
    )
    assert result.matches == reversed_result.matches


def test_overlap_ownership_scans_to_next_candidate():
    queries = [sample("q1", [1, 0]), sample("q2", [0.9, 0.1])]
    candidates = [sample("shared", [0.9, 0.3]), sample("next", [0.8, 0.6])]
    result = mine(batch(candidates, queries), policy(exploration_fraction=0, neighbors_per_query=1))
    assert [m.query_sample_id for m in result.matches] == ["q1", "q2"]
    assert {m.sample_id for m in result.matches} == {"shared", "next"}


def test_adaptive_radius_stops_at_floor_and_reports_underfill():
    candidates = [sample("relaxed", [0.75, math.sqrt(1 - 0.75**2)]), sample("below", [0.5, 0.866])]
    result = mine(
        batch(candidates, [sample("q", [1, 0])]), policy(exploration_fraction=0, min_similarity=0.9)
    )
    assert [m.sample_id for m in result.matches] == ["relaxed"]
    assert result.matches[0].accepted_at_similarity == pytest.approx(0.7)
    assert min(result.summary["radii_attempted"]) >= 0.6
    assert result.summary["underfilled"]


def test_bounded_candidates_report_truncation_instead_of_claiming_exhaustion():
    candidates = [sample("duplicate", [1, 0]), sample("valid", [0.9, 0.3])]
    result = mine(
        batch(candidates, [sample("q", [1, 0])]),
        policy(exploration_fraction=0, neighbors_per_query=1, candidate_multiplier=1),
    )
    assert not result.matches
    assert result.summary["candidate_truncated"] == {"q": True}


def test_without_a_cap_retrieval_takes_each_querys_neighbors_and_exploration_needs_one():
    queries = [sample("q", [1, 0])]
    candidates = [sample(f"c{n}", [1, 0.05 * n]) for n in range(1, 5)]
    result = mine(batch(candidates, queries), policy(max_samples=None, exploration_fraction=0, neighbors_per_query=3))
    assert len(result.matches) == 3
    assert (result.summary["retrieval_budget"], result.summary["underfilled"]) == (None, False)
    with pytest.raises(ValueError, match="needs max_samples"):
        policy(max_samples=None, exploration_fraction=0.5)


def test_an_exploration_only_stage_builds_no_neighbor_lists():
    queries = [sample("q", [1, 0])]
    candidates = [sample("near", [1, 0.01]), sample("far", [0, 1], uncertainty=0.9)]
    for fraction, built in ((1, []), (0.5, ["near"])):
        selection = HybridSelection(batch(candidates, queries), policy(exploration_fraction=fraction), lambda: None)
        selection.find_candidates()
        assert [neighbor.sample_id for neighbor in selection.candidates["q"].neighbors] == built
        assert selection.max_query_similarity.max() > 0.99   # novelty still sees the seed


def test_exploration_absorbs_unused_retrieval_budget_and_deduplicates():
    candidates = [sample("a", [1, 0], 1), sample("a-copy", [1, 0], 0.99), sample("b", [0, 1], 0.8)]
    result = mine(batch(candidates), policy())
    assert [m.sample_id for m in result.matches] == ["a", "b"]
    assert result.summary["exploration_selected"] == 2
    assert not mine(batch(candidates), policy(exploration_fraction=0)).matches


def test_diversity_promotes_an_uncertain_but_distinct_source():
    candidates = [
        sample("first", [1, 0], 1),
        sample("near", [0.99, 0.1], 0.9),
        sample("far", [-1, 0], 0.8),
    ]
    result = mine(batch(candidates), policy(exploration_fraction=1, diversity_weight=0.5))
    assert [m.sample_id for m in result.matches] == ["first", "far"]


def test_acquisition_units_are_selected_once_and_query_sources_are_excluded():
    query = replace(sample("q", [1, 0]), identity=SampleIdentity(sample_id="q", acquisition_unit_id="query-video"))
    candidates = [
        replace(sample(key, vector), identity=SampleIdentity(sample_id=key, acquisition_unit_id=group))
        for key, vector, group in [
            ("source-copy", [0, -1], "query-video"),
            ("a", [0, 1], "video"),
            ("b", [-1, 0], "video"),
        ]
    ]
    result = mine(batch(candidates, [query]), policy(exploration_fraction=1))
    assert [m.sample_id for m in result.matches] == ["a"]
    assert result.summary["excluded"] == 1


def test_explicit_history_and_heldout_exclusions_and_missing_dimensions():
    candidates = [
        replace(sample("a", [1, 0]), identity=SampleIdentity(sample_id="a", acquisition_unit_id="heldout", content_sha256="a" * 64)),
        replace(sample("b", [0, 1]), identity=SampleIdentity(sample_id="b", acquisition_unit_id="pool", content_sha256="b" * 64)),
    ]
    data = replace(batch(candidates), exclusions=Exclusions(content_sha256s=frozenset(["a" * 64])))
    assert [m.sample_id for m in mine(data, policy()).matches] == ["b"]
    with pytest.raises(ValueError, match="content_sha256 is required"):
        mine(replace(data, candidates=[sample("missing", [1, 0])]), policy())
    data = replace(
        batch(candidates, [sample("q", [1, 1])]), exclusions=Exclusions(sample_ids=frozenset(["q"]))
    )
    with pytest.raises(ValueError, match="held-out"):
        mine(data, policy())


@pytest.mark.parametrize(
    "change, message",
    [
        ({"candidates": [sample("a", [1, 0]), sample("a", [0, 1])]}, "Duplicate"),
        ({"queries": [sample("a", [1, 0])]}, "overlap"),
        ({"embedding_space": "other"}, "embedding_space"),
        ({"queries": [sample("q", [1, 0, 0])]}, "dimensions"),
        ({"prediction_model_id": "other"}, "Prediction model"),
        ({"evidence_context_id": "other"}, "scoring context"),
        ({"candidates": [replace(sample("a", [1, 0]), evidence=None)]}, "prediction evidence"),
    ],
)
def test_invalid_batches_fail_before_selection(change, message):
    with pytest.raises(ValueError, match=message):
        mine(replace(batch([sample("a", [1, 0])]), **change), policy())


@pytest.mark.parametrize(
    "changes",
    [
        dict(max_samples=True),
        dict(chunk_size=0),
        dict(exploration_fraction=-1),
        dict(diversity_weight=2),
        dict(duplicate_similarity=0.7),
        dict(similarity_step=float("nan")),
        dict(hard_min_similarity=0.9),
    ],
)
def test_invalid_policies_rejected(changes):
    with pytest.raises(ValueError):
        policy(**changes)


def test_empty_pool_and_cooperative_cancellation():
    assert mine(batch([]), policy()).summary["underfilled"]
    calls = 0

    def cancelled():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError, match="cancelled"):
        mine(batch([sample("a", [1, 0]), sample("b", [0, 1])]), policy(), cancelled)


@pytest.mark.parametrize(
    "vector", [[0, 0], [], [[1, 2]], [float("inf"), 0], [float("nan")], {"path": "file"}]
)
def test_invalid_vectors(vector):
    with pytest.raises(ValueError):
        unit(vector)


def test_normalization_handles_extreme_finite_vectors_and_checks_space():
    np.testing.assert_allclose(unit([1e308, 1e308]), [2**-0.5, 2**-0.5])
    np.testing.assert_allclose(unit([1e-300, 0]), [1, 0])
    with pytest.raises(ValueError, match="embedding_space"):
        embedding({"embedding": [1, 0], "embedding_space": "a"}, "b")


def test_matrix_normalization_preserves_extremes_and_empty_batches():
    vectors = [[1e308, -1e308], [1e-300, 0], [3, 4]]
    np.testing.assert_allclose(unit_rows(vectors), [unit(row) for row in vectors])
    assert unit_rows(np.empty((0, 8))).shape == (0, 8)


@pytest.mark.parametrize("matrix", [[[0, 0]], [[1, np.inf]], [[np.nan, 1]], [[1j, 1]], [1, 2], [[]]])
def test_matrix_normalization_rejects_invalid_features(matrix):
    with pytest.raises(ValueError):
        unit_rows(matrix)


def test_exact_duplicates_at_cosine_one_and_tiny_radius_steps():
    copies = [sample("a", [1, 1]), sample("b", [1, 1])]
    result = mine(batch(copies), policy(exploration_fraction=1, duplicate_similarity=1))
    assert len(result.matches) == 1
    result = mine(
        batch([sample("a", [0.75, math.sqrt(1 - 0.75**2)])], [sample("q", [1, 0])]),
        policy(exploration_fraction=0, similarity_step=1e-12, min_similarity=0.9),
    )
    assert len(result.matches) == 1
    assert len(result.summary["radii_attempted"]) == 2


def test_complex_vectors_cannot_silently_discard_imaginary_components():
    with pytest.raises(ValueError):
        unit(np.array([1 + 2j, 1]))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_selection_and_audit_are_invariant_to_input_order_and_chunks(seed):
    rng = np.random.default_rng(seed)
    candidates = [
        sample(f"s{index}", rng.normal(size=5), float(rng.uniform())) for index in range(12)
    ]
    queries = [sample(f"q{index}", rng.normal(size=5)) for index in range(3)]
    settings = policy(
        max_samples=7,
        min_similarity=0.4,
        hard_min_similarity=-0.3,
        diversity_weight=0.3,
        chunk_size=1,
    )
    first = mine(batch(candidates, queries), settings)
    reordered = mine(batch(candidates[::-1], queries[::-1]), HybridMiningParams.parse({**settings.model_dump(mode="json"), "chunk_size": 7}))
    assert first.matches == reordered.matches
    assert first.evidence == reordered.evidence
    for field in ["candidate_truncated", "radii_attempted", "neighbors_by_query", "rejections"]:
        assert first.summary[field] == reordered.summary[field]


def test_inconsistent_query_dimensions_fail_even_with_an_empty_pool():
    with pytest.raises(ValueError, match="dimensions differ"):
        mine(batch([], [sample("q1", [1, 0]), sample("q2", [1, 0, 0])]), policy())


def mine(batch, policy, check_cancelled=None):
    """Exercise the registered strategy with fully resolved core parameters."""
    return HybridMining(policy.model_dump(mode="json")).select(batch, check_cancelled)


def test_registered_hybrid_method_returns_shared_versioned_result():
    """Registry execution uses the same selector and rejects a legacy KNN-only request."""
    strategy = registry.get(Module.MINING, Method.HYBRID_MINING)(policy().model_dump(mode="json"))
    inputs = batch([sample("a", [1, 0])])
    result = strategy.run({"batch": inputs}, None)
    MiningResult.check(result)
    assert result["schema_version"] == 1 and result["matches"][0]["sample_id"] == "a"
    with pytest.raises(ValueError, match="prepared MiningBatch"):
        strategy.run({"queries": {}, "candidates": {}}, None)
