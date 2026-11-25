# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Original PAS validation ranking and exact-caption grouping for mining."""

import numpy as np
import pytest

from khai_data_services.ops.tasks.embedding.retrieval.pas.selection import query_id
from khai_data_services.ops.tasks.embedding.retrieval.pas.validation import score_validation


VOCAB = {"attributes": ["top"], "id_to_value": {"top": ["red", "blue", "not visible"]},
         "accessory_id_to_value": ["__unknown__", "hat"]}


def _pair(sid, file_name, color, caption, wanted, *, acc=(), query_acc=(), dataset="D", kind="hard"):
    return dict(sample_id=sid, file_name=file_name, dataset=dataset, query_type=kind,
                caption=caption, image_attr_values=[color], image_accessory_ids=list(acc),
                text_attr_values=[wanted], text_accessory_ids=list(query_acc))


def _tie_embed(rows, root):
    assert root == "/proxy"
    assert all(set(row) == {"sample_id", "text"} for row in rows) or all(
        set(row) == {"sample_id", "file_name"} for row in rows)
    return {r["sample_id"]: [1, 0] for r in rows}


def test_query_order_controls_ties_and_dataset_scopes_gallery():
    red = _pair("r-query", "a.jpg", 0, "red", 0)
    blue = _pair("b-query", "b.jpg", 1, "blue", 1)
    other = _pair("e-query", "a.jpg", 1, "blue", 1, dataset="Other")
    rows = [dict(r, role="gallery", sample_id=r["sample_id"] + "-g") for r in [red, blue, other]]
    rows += [dict(r, role="query") for r in [blue, red, other]]
    records, vectors, sample_ids = score_validation(rows, VOCAB, _tie_embed, "/proxy")
    result = {(r["dataset"], r["caption"]): r for r in records}
    assert (result["D", "red"]["ap"], result["D", "red"]["first_pos"], result["D", "red"]["gallery_size"]) == (0.5, 2, 2)
    assert result["D", "red"]["root_cause"]["confusions"] == []  # an exact tie gives no root
    assert result["D", "red"]["root_cause"]["retrieved_negatives"][0]["image_key"] == "D\tb.jpg"
    assert result["Other", "blue"]["gallery_size"] == result["Other", "blue"]["ap"] == 1
    assert set(vectors) == {"red", "blue"} and all(v.dtype == np.float32 for v in vectors.values())
    assert sample_ids[query_id(result["D", "red"])] == ["r-query"]


def test_union_visibility_accessories_and_empty_ground_truth():
    rows = [
        _pair("a", "a.jpg", 0, "either", 0, acc=[1]),
        _pair("b", "b.jpg", 1, "either", 1),
        _pair("c", "c.jpg", 2, "no visible requirement", 2),
        _pair("d", "a.jpg", 0, "hat", -1, acc=[1], query_acc=[1]),
        _pair("e", "b.jpg", 1, "blue with impossible color", 0),
    ]
    records, _, ids = score_validation(rows, VOCAB, _tie_embed, "/proxy")
    result = {r["caption"]: r for r in records}
    either = result["either"]
    assert either["num_gt"] == 2 and either["ap"] == 1.0
    assert either["root_cause"]["status"] == "ambiguous_query_signatures"
    assert ids[query_id(either)] == ["a", "b"]
    assert result["no visible requirement"]["num_gt"] == 3
    assert result["hat"]["num_gt"] == 1
    # An original scalar mismatch on a pair is not a GT shortcut.
    assert result["blue with impossible color"]["first_pos"] == 1
    missing_gt = [_pair("x", "x.jpg", 1, "red", 0)]
    empty, _, _ = score_validation(missing_gt, VOCAB, _tie_embed, "/proxy")
    assert not empty


@pytest.mark.parametrize("update, message", [
    ({"text_attr_values": [9]}, "out-of-vocabulary"),
    ({"text_accessory_ids": [1], "image_accessory_ids": [1], "query_type": "easy"}, "easy/medium"),
    ({"text_accessory_ids": [1]}, "absent"),
    ({"image_accessory_ids": [2]}, "out-of-vocabulary"),
    ({"image_accessory_ids": [0]}, "unique positive"),
    ({"image_accessory_ids": [1, 1]}, "unique positive"),
    ({"source_split": "test"}, "proxy/validation"),
])
def test_malformed_proxy_is_rejected_before_embedding(update, message):
    with pytest.raises(ValueError, match=message):
        score_validation([dict(_pair("s", "s.jpg", 0, "red", 0), **update)], VOCAB, None, "/proxy")


def test_split_query_must_refer_to_complete_consistent_gallery():
    base = _pair("s", "s.jpg", 0, "red", 0)
    gallery, query = dict(base, role="gallery"), dict(base, role="query", sample_id="q")
    for update, message in [({"file_name": "other.jpg"}, "complete"), ({"image_attr_values": [1]}, "disagree")]:
        with pytest.raises(ValueError, match=message):
            score_validation([gallery, dict(query, **update)], VOCAB, None, "/proxy")


def test_original_pair_identity_and_prepared_embedding_file():
    first, second = [_pair(k, "", 0, "red", 0) for k in ("ignored1", "ignored2")]
    for i, row in enumerate([first, second]):
        row.update(idx=i, unique_name=f"prepared-{i}.jpg", image_path="images/source.jpg")
        del row["sample_id"], row["file_name"]
    inputs = []

    def embed(rows, root):
        inputs.extend(rows)
        return _tie_embed(rows, root)

    (r,), _, ids = score_validation([first, second], VOCAB, embed, "/proxy")
    assert r["num_gt"] == r["gallery_size"] == 1
    assert ids[query_id(r)] == ["val-0", "val-1"]
    assert inputs == [{"sample_id": "val-0", "text": "red"},
                      {"sample_id": "val-0", "file_name": "prepared-0.jpg"}]
