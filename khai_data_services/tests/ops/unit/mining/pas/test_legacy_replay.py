# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare a complete round-1 export to a trusted legacy DEFT archive.

First run `python -m khai_data_services.ops.tasks.embedding.retrieval.pas.replay --run RUN --iteration 1 --output OUT`.
Set PAS_DEFT_LEGACY_REFERENCE_DIR=RUN and PAS_DEFT_LEGACY_OUTPUT_DIR=OUT to run
this test. It imports the reference miner packaged in RUN/code/launcher.
"""

from collections import defaultdict
from contextlib import closing
import importlib.util
from itertools import zip_longest
import json
import os
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pytest

from khai_data_services.ops.tasks.embedding.retrieval.pas.index import PasPoolIndex
from khai_data_services.ops.tasks.embedding.retrieval.pas.selection import query_id, select_gap_queries, select_pas_pairs


def read(path):
    with path.open() as stream:
        return json.load(stream)


def compare_links(actual, reference):
    assert len(actual) == len(reference)
    differences = []
    for got, want in zip(actual, reference):
        differences.append(abs(got["caption_similarity"] - want["caption_similarity"]))
        assert {key: got[key] for key in want if key != "caption_similarity"} == {
            key: value for key, value in want.items() if key != "caption_similarity"
        }
    maximum = max(differences, default=0)
    assert maximum <= 1e-6
    return maximum


def archived_module(directory, name, monkeypatch):
    spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.integration
def test_complete_legacy_first_round_with_corrected_missing_observations(tmp_path, monkeypatch):
    location = os.getenv("PAS_DEFT_LEGACY_REFERENCE_DIR")
    export = os.getenv("PAS_DEFT_LEGACY_OUTPUT_DIR")
    if not (location and export):
        pytest.skip("set PAS_DEFT_LEGACY_REFERENCE_DIR and PAS_DEFT_LEGACY_OUTPUT_DIR for legacy differential replay")
    run, output = Path(location).resolve(), Path(export).resolve()
    iteration = run / "iterations/iter_001"
    original = iteration / "mining"
    summary = read(original / "summary.json")
    # With no active truncation, removing one invalid root cannot change the
    # neighbors for another query. Recompute only the affected groups.
    assert not summary["selection"].get("budget_links_excluded")
    groups = defaultdict(list)
    for link in read(original / "matches.json"):
        groups[link["validation_query_id"]].append(link)
    affected = {q for q, links in groups.items() if links[0]["confusion"]["observed_id"] < 0}
    gaps = read(original / "gaps.json")["queries"]
    order = [row["query_id"] for row in gaps]
    assert order == [row["query_id"] for row in read(output / "gaps.json")["queries"]]
    changed = [row for row in gaps if row["query_id"] in affected]
    del gaps
    for row in changed:
        evidence = row["root_cause"]
        evidence["confusions"] = [root for root in evidence["confusions"] if root["observed_id"] >= 0]
        groups[row["query_id"]] = []
    if changed:
        # All outputs and potential cache writes by the original code belong to
        # pytest's temporary directory. The frozen metadata cache is read only.
        cache = tmp_path / "metadata_index"
        cache.mkdir()
        for name in ("arrays.npz", ".complete.json"):
            (cache / name).symlink_to((run / "metadata_index" / name).resolve(strict=True))
        launcher = run / "code/launcher"
        for name in ("selection", "root_cause"):
            archived_module(launcher, name, monkeypatch)
        miner = archived_module(launcher, "mining", monkeypatch)
        captions = {c: i for i, c in enumerate(read(run / "data/val_captions.json"))}
        features = iteration / "mining_embeddings"
        pool = np.load(features / "pool.npy", mmap_mode="r", allow_pickle=False)
        val = np.load(features / "val_text.npy", mmap_mode="r", allow_pickle=False)
        vectors = val[[captions[row["caption"]] for row in changed]]
        manifest = read(run / "manifest.json")
        manifest["data"]["root"] = str((run / manifest["data"]["root"]).resolve())
        with closing(sqlite3.connect((run / "data/pool.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
            revised, _ = miner._root_cause_selection(tmp_path, db, manifest, {"queries": changed}, pool, vectors, [], "cpu")
        for link in revised["matches"]:
            groups[link["validation_query_id"]].append(link)

    expected = [link for rank in zip_longest(*(groups[q] for q in order)) for link in rank if link is not None]
    expected_ids = {link["training_idx"] for link in expected}
    assert len(expected_ids) <= summary["selection"]["pair_budget"]
    assert sorted(expected_ids) == read(output / "new_pair_ids.json")
    actual = read(output / "matches.json")
    maximum = compare_links(actual, expected)
    print(json.dumps(dict(gaps=len(order), corrected_groups=len(changed), links=len(expected),
                          pairs=len(expected_ids), max_absolute_similarity_difference=maximum)))


def historical_candidates(run, rows, groups):
    """All eligible rows for groups formerly targeted by the observed -1 sentinel."""
    identities = set()
    with np.load(run / "metadata_index/arrays.npz", allow_pickle=False) as arrays:
        image, text = arrays["image_attrs"], arrays["text_attrs"]
        valid = arrays["paired_valid"] & ~arrays["seed"]
        for row in rows:
            original = groups[row["query_id"]]
            root = original[0]["confusion"]
            focal, expected = root["attribute_index"], root["expected_id"]
            assert root["observed_id"] == -1 and all(link["side"] == "positive" for link in original)
            # The original index has no text posting for -1, so the contrast
            # side was empty. Reconstruct every eligible positive independently.
            mask = valid & (image[:, focal] == expected) & (text[:, focal] == expected)
            evidence = row["root_cause"]
            for col, value in enumerate(evidence["query_attr_values"]):
                if col != focal and value >= 0:
                    mask &= image[:, col] == value
            for accessory in evidence["query_accessory_ids"]:
                included = np.zeros(len(mask), dtype=bool)
                included[arrays[f"accessory_{accessory}"]] = True
                mask &= included
            offsets = np.flatnonzero(mask)
            assert len(offsets) == original[0]["eligible_pairs_on_side"]
            identities.update(map(int, offsets))
    ids = sorted(identities)
    with closing(sqlite3.connect((run / "data/pool.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        for start in range(0, len(ids), 800):
            block = ids[start:start+800]
            marks = ",".join("?" for _ in block)
            sql = f"SELECT raw,caption_id,seed FROM records WHERE id IN ({marks}) ORDER BY id"
            for raw, cid, seed in db.execute(sql, block):
                yield dict(json.loads(raw), caption_id=cid, seed=bool(seed))


@pytest.mark.integration
def test_as_recorded_legacy_selection():
    location, export = os.getenv("PAS_DEFT_LEGACY_REFERENCE_DIR"), os.getenv("PAS_DEFT_LEGACY_OUTPUT_DIR")
    if not (location and export):
        pytest.skip("set legacy reference and corrected output directories for as-recorded replay")
    run, output = Path(location).resolve(), Path(export).resolve()
    it = run / "iterations/iter_001"
    original = read(it / "mining/matches.json")
    by_query = defaultdict(list)
    for link in original:
        by_query[link["validation_query_id"]].append(link)
    affected = {q for q, group in by_query.items() if group[0]["confusion"]["observed_id"] < 0}
    gaps = read(it / "mining/gaps.json")["queries"]
    order = [g["query_id"] for g in gaps]
    targeted = [g for g in gaps if g["query_id"] in affected]
    del gaps
    assert targeted, "reference must contain legacy sentinel targets"
    archive_evidence = {query_id(g): g["root_cause"] for g in targeted}
    gaps = select_gap_queries(targeted, lowest_fraction=1., max_queries=len(targeted), as_recorded=True)
    assert {query_id(g): g["root_cause"] for g in gaps} == archive_evidence
    manifest = read(run / "manifest.json")
    vocab = read(run / manifest["data"]["root"] / "meta/attribute_vocab.json")
    index = PasPoolIndex(historical_candidates(run, gaps, by_query), vocab)
    caption_ids = {c: i for i, c in enumerate(read(run / "data/val_captions.json"))}
    features = it / "mining_embeddings"
    val = np.load(features / "val_text.npy", mmap_mode="r", allow_pickle=False)
    pool = np.load(features / "pool.npy", mmap_mode="r", allow_pickle=False)
    targeted_groups = select_pas_pairs(gaps, index, pool, {query_id(g): val[caption_ids[g["caption"]]] for g in gaps},
                                       neighbors_per_query=manifest["campaign"]["neighbors_per_query"],
                                       max_samples=manifest["campaign"]["max_new_pairs_per_iteration"], as_recorded=True)
    # Unaffected groups were computed using the same port over the full pool.
    groups = defaultdict(list)
    for link in read(output / "matches.json"):
        if link["validation_query_id"] not in affected:
            groups[link["validation_query_id"]].append(link)
    for link in targeted_groups["matches"]:
        groups[link["validation_query_id"]].append(link)
    actual = [link for rank in zip_longest(*(groups[q] for q in order)) for link in rank if link is not None]
    assert sorted({m["training_idx"] for m in actual}) == read(it / "mining/new_pair_ids.json")
    maximum = compare_links(actual, original)
    print(json.dumps(dict(as_recorded_groups=len(targeted), as_recorded_links=len(targeted_groups["matches"]),
                          full_links=len(actual), full_pairs=len({m['training_idx'] for m in actual}),
                          max_absolute_similarity_difference=maximum)))
