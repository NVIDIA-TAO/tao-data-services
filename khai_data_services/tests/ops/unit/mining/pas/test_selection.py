# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Behavioral contracts of the original metadata-evidenced PAS miner."""

import numpy as np
import pytest

from khai_data_services.ops.tasks.embedding.retrieval.pas.index import PasPoolIndex
from khai_data_services.ops.tasks.embedding.retrieval.pas.selection import (
    diagnose_query,
    query_id,
    select_gap_queries,
    select_pas_pairs,
)


VOCAB = {
    "attributes": ["top outer type", "bottom color"],
    "id_to_value": {
        "top outer type": ["unknown", "shirt", "hoodie"],
        "bottom color": ["not visible", "black", "blue", "grey", "camouflage"],
    },
}


def gap(caption, ap=0.25, dataset="A", kind="easy", num_gt=1):
    return {
        "caption": caption, "dataset": dataset, "query_type": kind, "source_split": "val",
        "ap": ap, "num_gt": num_gt,
    }


def image(key, color, accessories=(8,)):
    return {"image_key": key, "image_attr_values": [1, color], "image_accessory_ids": list(accessories)}


def test_only_visible_contradictions_strictly_above_the_weakest_positive_are_targets():
    gallery = [
        image("missing-before-normalization", 0), image("normalized-missing", -1),
        image("ambiguous-pattern", 4), image("blue", 2), image("accessory-only", 1, ()),
        image("tie", 3), image("true", 1), image("below", 3),
    ]
    scores = np.array([.99, .98, .97, .96, .95, .9, .9, .85], dtype=np.float32)
    result = diagnose_query(scores, [6], gallery, [((1, 1), (8,))], VOCAB)
    assert result["status"] == "known_scalar_confusion"
    assert result["counts"]["unknown_scalar_images"] == 2
    assert result["counts"]["pattern_hue_schema_ambiguity_images"] == 1
    assert result["counts"]["accessory_annotation_absence_images"] == 1
    assert [(item["expected"], item["observed"], item["first_rank"]) for item in result["confusions"]] == [
        ("black", "blue", 4),
    ]
    assert result["confusions"][0]["reciprocal_rank_weight"] == .25
    assert result["retrieved_negatives"][-1]["strictly_above_weakest_positive"] is False
    ambiguous = diagnose_query(scores, [6], gallery, [((1, 1), (8,)), ((1, -1), (8,))], VOCAB)
    assert ambiguous["status"] == "ambiguous_query_signatures"
    assert ambiguous["confusions"] == []


def test_bottom_fraction_is_stratified_and_round_robin_capped():
    rows = [gap(f"shirt {i}", ap) for i, ap in enumerate([.2, .3, .4, 1., 1.])]
    rows += [gap("hard one", .85, kind="hard"), gap("unmatched", 0, num_gt=0), gap("perfect", 1, dataset="B")]
    assert [r["caption"] for r in select_gap_queries(rows)] == ["shirt 0", "hard one", "shirt 1"]
    assert [r["caption"] for r in select_gap_queries(rows, max_queries=2)] == ["shirt 0", "hard one"]
    with pytest.raises(ValueError):
        select_gap_queries([dict(rows[0], source_split="test")])


def test_legacy_observed_minus_one_is_reported_as_unknown_in_exported_gaps():
    gallery = [dict(image("n", 1), image_attr_values=[-1, 1]), image("p", 1)]
    corrected = diagnose_query([.9, .5], [1], gallery, [((1, 1), ())], VOCAB)
    # The old decoder used -1 as a Python list index and named the last label.
    invalid = dict(attribute_index=0, attribute="top outer type", expected_id=1, expected="shirt",
                   observed_id=-1, observed="hoodie")
    negative = dict(corrected["retrieved_negatives"][0], contradictions=[invalid], unknown_attribute_indices=[])
    old = dict(corrected, status="known_scalar_confusion", retrieved_negatives=[negative],
               confusions=[dict(invalid, evidence_count=1, reciprocal_rank_weight=1., first_rank=1)])
    exported, = select_gap_queries([dict(gap("shirt and black pants"), root_cause=old)])
    assert exported["ap"] == .25
    assert exported["root_cause"] == dict(corrected, legacy_missing_observations_reclassified=1)
    assert old["retrieved_negatives"][0]["contradictions"] == [invalid]


def pair(idx, image_values, text_values, image_acc=(8,), text_acc=(), caption_id=None):
    return {
        "idx": idx, "caption_id": idx if caption_id is None else caption_id,
        "source_split": "train", "caption": f"training caption {idx if caption_id is None else caption_id}",
        "unique_name": f"train-{idx}", "image_path": f"train/{idx}.png", "dataset": "B", "query_type": "easy",
        "image_attr_values": image_values, "text_attr_values": text_values,
        "image_accessory_ids": list(image_acc), "text_accessory_ids": list(text_acc),
    }


def test_exact_metadata_filters_ties_history_and_unique_pair_budget():
    rows = [
        pair(0, [1, 1], [-1, 1]), pair(1, [1, 1], [-1, 1], caption_id=0),
        pair(2, [1, 2], [1, 2]), pair(3, [2, 1], [-1, 1]),
        pair(4, [1, 1], [-1, 1], image_acc=()), pair(5, [1, 2], [1, -1]),
        pair(6, [1, 1], [-1, 1], text_acc=(9,)), pair(7, [1, 2], [-1, 2]),
        pair(8, [1, 2], [2, 2]),
    ]
    index = PasPoolIndex(rows, VOCAB, excluded_ids=[7])
    # Every dot product equals one. Original pair ID must break ties, including
    # rows that share a caption vector. The held-out gap comes from dataset A.
    embeddings = np.tile(np.array([[1., 0.]], dtype="float32"), (len(rows), 1))
    evidence = diagnose_query([1., .5], [1], [image("n", 2), image("p", 1)], [((1, 1), (8,))], VOCAB)
    gaps = [dict(gap(caption), root_cause=evidence) for caption in ("black pants", "another black pants query")]
    vectors = {query_id(row): embeddings[0] for row in gaps}
    selection = select_pas_pairs(gaps, index, embeddings, vectors, neighbors_per_query=5, max_samples=100)
    assert selection["pair_ids"] == [0, 1, 2]
    assert [(m["training_idx"], m["side"]) for m in selection["matches"]] == [
        (0, "positive"), (0, "positive"), (1, "positive"), (1, "positive"), (2, "contrast"), (2, "contrast"),
    ]
    capped = select_pas_pairs(gaps, index, embeddings, vectors, neighbors_per_query=5, max_samples=1)
    assert capped["pair_ids"] == [0]
    assert [link["validation_query_id"] for link in capped["matches"]] == [query_id(row) for row in gaps]


def test_fall_back_only_if_both_candidate_sides_are_empty():
    rows = [pair(0, [1, 1], [-1, 1]), pair(1, [1, 2], [-1, 2])]
    # Only this row explicitly mentions the first focal attribute (shirt).
    first_positive = pair(2, [1, 1], [1, 1])
    gallery = [dict(image("hoodie", 1), image_attr_values=[2, 1]), image("blue", 2), image("gt", 1)]
    evidence = diagnose_query([1., .7, .5], [2], gallery, [((1, 1), ())], VOCAB)
    row = dict(gap("shirt and black pants"), root_cause=evidence)
    matrix = np.tile(np.array([[1., 0.]], dtype=np.float32), (3, 1))
    vectors = {query_id(row): matrix[0]}

    index = PasPoolIndex(rows + [dict(first_positive, seed=True)], VOCAB)
    fallback = select_pas_pairs([row], index, matrix, vectors, neighbors_per_query=4, max_samples=10)
    assert fallback["pair_ids"] == [0, 1]
    assert [m["confusion"]["attribute"] for m in fallback["matches"]] == ["bottom color", "bottom color"]

    index = PasPoolIndex(rows + [first_positive], VOCAB)
    one_side = select_pas_pairs([row], index, matrix, vectors, neighbors_per_query=4, max_samples=10)
    assert one_side["pair_ids"] == [2]
    assert [(m["side"], m["confusion"]["attribute"]) for m in one_side["matches"]] == [("positive", "top outer type")]


def test_archived_missing_id_replay_preserves_raw_diagnosis_and_expected_side():
    # Before the repair, decoding observed_id=-1 through a Python list
    # produced its last element, here "hoodie", instead of a missing value.
    gallery = [dict(image("bad", 1), image_attr_values=[2, 1]), image("gt", 1)]
    evidence = diagnose_query([1., .5], [1], gallery, [((1, 1), ())], VOCAB)
    evidence["confusions"][0]["observed_id"] = -1
    evidence["retrieved_negatives"][0]["contradictions"][0]["observed_id"] = -1
    row = dict(gap("shirt and black pants"), root_cause=evidence)
    # Even though row 1 has an unspecified caption type, it is not an
    # admissible contrast: the archived index never posted wildcard captions.
    index = PasPoolIndex([pair(0, [1, 1], [1, 1]), pair(1, [-1, 1], [-1, 1])], VOCAB)
    matrix = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
    vectors = {query_id(row): matrix[0]}
    for mode in (False, True):
        gaps = select_gap_queries([row], as_recorded=mode)
        result = select_pas_pairs(gaps, index, matrix, vectors, neighbors_per_query=2, max_samples=10,
                                  as_recorded=mode)
        assert result["pair_ids"] == ([0] if mode else [])
        assert [m["side"] for m in result["matches"]] == (["positive"] if mode else [])
        if mode:
            assert gaps[0]["root_cause"] == evidence
            assert result["summary"]["queries_mined_from_archived_missing_id_root"] == 1
        else:
            assert gaps[0]["root_cause"]["confusions"] == []
            assert result["summary"]["legacy_missing_observations_reclassified"] == 1
