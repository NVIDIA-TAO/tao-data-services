# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Differential replay of a frozen first-round DEFT selection.

Set PAS_DEFT_REFERENCE_DIR to a DEFT run containing data/pool.sqlite, the
original FP32 caption embeddings and verified iteration-001 mining outputs.
The reference must use the corrected unknown-sentinel rule; the historical
verified_selection/ tree takes precedence when present. Run with pytest -s to
see the number of comparisons and largest score delta.
"""

import json
import os
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from khai_data_services.ops.tasks.embedding.retrieval.pas.index import PasPoolIndex
from khai_data_services.ops.tasks.embedding.retrieval.pas.selection import query_id, select_gap_queries, select_pas_pairs


def test_archive_cli_loads_without_native_runtime():
    # A clean interpreter prevents cached plug-in imports from hiding eager dependencies.
    command = (
        "import runpy, sys\n"
        "for module in ('khai', 'torch', 'cupy', 'cuml'):\n"
        "    sys.modules[module] = None\n"
        "sys.argv = ['replay', '--help']\n"
        "runpy.run_module('khai_data_services.ops.tasks.embedding.retrieval.pas.replay', run_name='__main__')"
    )
    completed = subprocess.run([sys.executable, "-c", command], check=True, capture_output=True, text=True)
    assert "--as-recorded" in completed.stdout


def read_json(path):
    with path.open() as stream:
        return json.load(stream)


def reference_rows(db):
    for raw, caption_id, seed in db.execute("SELECT raw, caption_id, seed FROM records ORDER BY id"):
        yield dict(json.loads(raw), caption_id=caption_id, seed=bool(seed))


@pytest.mark.integration
def test_reference_mining_round():
    location = os.environ.get("PAS_DEFT_REFERENCE_DIR")
    if not location:
        pytest.skip("set PAS_DEFT_REFERENCE_DIR to a frozen first-round DEFT run")
    run = Path(location).resolve()
    reference = run / "verified_selection" if (run / "verified_selection").is_dir() else run
    expected = reference / "iterations/iter_001/mining"
    vectors = run / "iterations/iter_001/mining_embeddings"
    manifest = read_json(run / "manifest.json")
    campaign = manifest["campaign"]
    with (reference / "baseline/evaluation/per_query.jsonl").open() as stream:
        queries = [json.loads(line) for line in stream if line.strip()]
    gaps = select_gap_queries(queries, lowest_fraction=campaign["gap_fraction"], max_queries=campaign["max_gap_queries"])
    assert [query_id(row) for row in gaps] == [row["query_id"] for row in read_json(expected / "gaps.json")["queries"]]

    captions = read_json(run / "data/val_captions.json")
    caption_index = {caption: i for i, caption in enumerate(captions)}
    assert len(captions) == len(caption_index)
    val = np.load(vectors / "val_text.npy", mmap_mode="r", allow_pickle=False)
    pool = np.load(vectors / "pool.npy", mmap_mode="r", allow_pickle=False)
    assert len(val) == len(captions)
    query_vectors = {query_id(row): val[caption_index[row["caption"]]] for row in gaps}
    data_root = run / "data/pas"
    if not data_root.is_dir():
        data_root = run / manifest["data"]["root"]
    vocab = read_json(data_root / "meta/attribute_vocab.json")
    with closing(sqlite3.connect((run / "data/pool.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        index = PasPoolIndex(reference_rows(db), vocab)
    actual = select_pas_pairs(gaps, index, pool, query_vectors, neighbors_per_query=campaign["neighbors_per_query"],
                              max_samples=campaign["max_new_pairs_per_iteration"])
    assert actual["pair_ids"] == read_json(expected / "new_pair_ids.json")
    links = read_json(expected / "matches.json")
    assert len(actual["matches"]) == len(links)
    # Check the original complete provenance record at its original position.
    # Extra fields in future versions need not invalidate historical records.
    for got, want in zip(actual["matches"], links):
        assert {key: got[key] for key in want if key != "caption_similarity"} == {
            key: value for key, value in want.items() if key != "caption_similarity"
        }
    actual_scores = np.array([row["caption_similarity"] for row in actual["matches"]])
    expected_scores = np.array([row["caption_similarity"] for row in links])
    np.testing.assert_allclose(actual_scores, expected_scores, rtol=0, atol=1e-6)
    print(json.dumps({
        "validation_queries": len(queries), "selected_gaps": len(gaps), "pairs": len(actual["pair_ids"]),
        "links": len(links), "by_side": dict(Counter(row["side"] for row in links)),
        "max_absolute_similarity_difference": float(np.max(np.abs(actual_scores - expected_scores), initial=0)),
    }))
