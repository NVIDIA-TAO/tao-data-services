# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end standard and hybrid PAS rounds through the model pack's embedding contract."""
import pytest

from khai_data_services.ops.tasks.embedding.retrieval.pas.mining import mine_round


def run(pas_case, **kwargs):
    return mine_round(pas_case.proxy, pas_case.pool, proxy_images="/proxy", pool_images="/pool",
                      encode=pas_case.encode, vocab=pas_case.vocab, excluded=["prior"],
                      neighbors_per_query=2, max_samples=4, **kwargs)


def test_standard_and_zero_exploration_are_identical(pas_case):
    report, result = run(pas_case)
    assert result["rows"] == pas_case.pool[:2]
    assert result["query_sample_ids"] == ["p1"] and report["gaps"][0]["ap"] == .5
    assert [x["side"] for x in result["deft_links"]] == ["positive", "contrast"]
    assert (report, result) == run(pas_case, exploration_fraction=0, explore=lambda *_: pytest.fail("unexpected exploration"))


def test_hybrid_explores_after_deft_using_only_unused_eligible_rows(pas_case):
    def explore(available, seeds, selected, remaining):
        assert available == [pas_case.pool[2], pas_case.pool[3]]
        assert seeds == [pas_case.proxy[0]] and selected == pas_case.pool[:2] and remaining == 2
        return {"matches": [{"sample_id": "t4", "reason": "uncertainty_exploration"}]}
    _, result = run(pas_case, exploration_fraction=.5, explore=explore)
    assert result["rows"] == [pas_case.pool[0], pas_case.pool[1], pas_case.pool[3]]
    assert result["summary"]["retrieval_selected"] == 2
    assert result["summary"]["exploration_selected"] == 1
    assert result["deft_links"] == run(pas_case)[1]["deft_links"]


def test_overlap_and_bad_exploration_fail_closed(pas_case):
    _, selection = run(pas_case)
    assert all(match["sample_id"] not in {"prior", "conflict", "excluded"} for match in selection["matches"])
    with pytest.raises(ValueError, match="invalid or reused"):
        run(pas_case, exploration_fraction=.5, explore=lambda *_: {
            "matches": [{"reason": "uncertainty_exploration", "sample_id": "prior"}]})
    with pytest.raises(ValueError, match="overlap"):
        mine_round(pas_case.proxy, pas_case.proxy, proxy_images="p", pool_images="t", encode=pas_case.encode, vocab=pas_case.vocab,
                   neighbors_per_query=2, max_samples=3)


def test_reserved_slots_match_a_standard_run_at_reduced_budget(pas_case):
    kwargs = dict(proxy_images="/proxy", pool_images="/pool", encode=pas_case.encode, vocab=pas_case.vocab,
                  neighbors_per_query=2, excluded=["prior"])
    _, standard = mine_round(pas_case.proxy, pas_case.pool, max_samples=1, **kwargs)
    def explore(available, seeds, selected, remaining):
        assert selected == standard["rows"] and available[0] == pas_case.pool[1] and remaining == 1
        return {"matches": [{"sample_id": "t4", "reason": "uncertainty_exploration"}]}
    _, hybrid = mine_round(pas_case.proxy, pas_case.pool, max_samples=2, exploration_fraction=.5, explore=explore, **kwargs)
    assert hybrid["deft_links"] == standard["deft_links"]
    assert hybrid["rows"] == [pas_case.pool[0], pas_case.pool[3]]
