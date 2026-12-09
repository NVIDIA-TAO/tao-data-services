# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mine one PAS DEFT round from saved evaluation and FP32 caption embeddings."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import posixpath
import sqlite3
import tempfile

import numpy as np

from .index import PasPoolIndex
from .selection import query_id, select_gap_queries, select_pas_pairs


def _read(path):
    with path.open() as stream:
        return json.load(stream)


def _hash(path, expected=None):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return actual


def _write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def _pool_rows(db):
    for idx, caption_id, seed, raw in db.execute("SELECT id,caption_id,seed,raw FROM records ORDER BY id"):
        row = json.loads(raw)
        if row["idx"] != idx or row["source_split"] != "train" or seed not in (0, 1):
            raise ValueError(f"Invalid original training pair in SQLite row {idx}")
        yield dict(row, caption_id=caption_id, seed=bool(seed))


def _write_original_rows(path, ids, db, val_manifest):
    names, paths = set(), set()
    for row in _read(val_manifest):
        if row["source_split"] != "val":
            raise ValueError("Unexpected split in PAS validation manifest")
        names.add(row["unique_name"])
        paths.add(posixpath.normpath(row["image_path"].replace("\\", "/")))
    count = 0
    with path.open("x") as stream:
        for start in range(0, len(ids), 800):
            chunk = ids[start:start+800]
            marks = ",".join("?" for _ in chunk)
            for idx, raw in db.execute(f"SELECT id,raw FROM records WHERE id IN ({marks}) ORDER BY id", chunk):
                row = json.loads(raw)
                if row["idx"] != idx or row["source_split"] != "train":
                    raise ValueError("Selected row identity disagrees with original training manifest")
                if row["unique_name"] in names or posixpath.normpath(row["image_path"].replace("\\", "/")) in paths:
                    raise ValueError(f"Selected training pair {idx} overlaps the validation set")
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                count += 1
    if count != len(ids):
        raise ValueError("Failed to resolve every selected original pair")


def _campaign(run, manifest, digest, iteration):
    policy = dict(manifest["campaign"])
    round_dir = run / "iterations" / f"iter_{iteration:03}" / "mining"
    decision = round_dir / "policy_decision.json"
    if decision.is_file():
        row = _read(decision)
        receipt = round_dir / "policy_receipt.json"
        if receipt.is_file():
            _hash(decision, _read(receipt)["decision_sha256"])
        if row["base_manifest_sha256"] != digest or row["iteration"] != iteration:
            raise ValueError("Round policy decision is bound to different inputs")
        return row["effective_campaign"]
    # Future rounds may not have a decision yet. Apply only activated amendments.
    for path in sorted((run / "amendments").glob("*/activation.json")):
        activation = _read(path)
        if activation["base_manifest_sha256"] != digest:
            raise ValueError("Activated mining policy is bound to a different manifest")
        if iteration >= activation["first_iteration"]:
            plan = path.with_name("plan.json")
            _hash(plan, activation["plan_sha256"])
            for key, change in _read(plan)["changes"].items():
                if policy[key] != change["from"]:
                    raise ValueError(f"Conflicting mining policy change for {key}")
                policy[key] = change["to"]
    return policy


def mine_round(run, iteration, output, *, neighbors_per_query=None, max_samples=None, seen_query_ids=None,
               device="cpu", as_recorded=False):
    """Write a separate mining snapshot without modifying any source archive or data.

    Internal iteration 1 mines from the baseline evaluation, iteration N from
    iteration N-1. If present, the verified PAS-light evaluation supersedes the
    initial evaluation. Set as_recorded to reproduce the original archive's
    treatment of missing observations, including its recorded errors. DEFT's
    default allows recurring validation gaps each round.
    """
    run, output = Path(run).resolve(), Path(output).resolve()
    if output.is_relative_to(run) or output.exists():
        raise ValueError("Choose a new output directory outside the source run")
    manifest_path = run / "manifest.json"
    manifest, digest = _read(manifest_path), _hash(manifest_path)
    if not 1 <= iteration <= manifest["campaign"]["iterations"]:
        raise ValueError("Iteration is outside the source campaign (first mining round is 1)")
    campaign = _campaign(run, manifest, digest, iteration)
    if campaign["mining_strategy"] != "metadata_confusion_current_model_v1":
        raise ValueError("Archive does not contain the metadata-evidenced PAS DEFT strategy")
    previous = Path("baseline") if iteration == 1 else Path("iterations") / f"iter_{iteration-1:03}"
    evidence_root = run / "verified_selection"
    if as_recorded or not (evidence_root / previous / "evaluation").is_dir():
        evidence_root = run
    evaluation_dir = evidence_root / previous / "evaluation"
    metrics = _read(evaluation_dir / "metrics.json")
    evaluated = metrics["input_binding"]
    if (metrics["status"], metrics["source_split"], evaluated["manifest_sha256"]) != ("complete", "val", digest):
        raise ValueError("Evaluation is incomplete or is bound to other inputs")
    query_file = evaluation_dir / "per_query.jsonl"
    queries_hash = _hash(query_file, metrics["per_query_sha256"])
    previous_mining = run / previous / "mining"
    history = []
    history_hash = None
    if iteration > 1:
        history_path = previous_mining / "cumulative_pair_ids.json"
        prior = _read(previous_mining / "summary.json")
        if prior["status"] != "complete" or prior["input_binding"]["manifest_sha256"] != digest:
            raise ValueError("Previous round has no completed mining history for this campaign")
        history_hash = _hash(history_path, prior["output_sha256"][history_path.name])
        history = _read(history_path)

    embedding_dir = run / "iterations" / f"iter_{iteration:03}" / "mining_embeddings"
    marker = _read(embedding_dir / ".complete.json")
    binding = marker["input_binding"]
    database = run / "data/pool.sqlite"
    caption_list = run / "data/val_captions.json"
    input_hashes = manifest["input_sha256"]
    pool_hash = _hash(database, input_hashes["data/pool.sqlite"])
    caption_hash = _hash(caption_list, input_hashes["data/val_captions.json"])
    expected = dict(manifest_sha256=digest, pool_database_sha256=pool_hash, val_captions_sha256=caption_hash,
                    checkpoint_sha256=evaluated["checkpoint_sha256"], evaluator_config_sha256=evaluated["config_sha256"],
                    model_safetensors_sha256=manifest["foundation"]["sha256"], normalize="l2", precision="fp32", tf32=False)
    if marker["status"] != "complete" or any(k not in binding or binding[k] != v for k, v in expected.items()):
        raise ValueError("Mining embeddings and validation evidence must share the same checkpoint, configuration and dataset")
    hashes = {f: _hash(embedding_dir / f, marker["file_sha256"][f]) for f in ("pool.npy", "val_text.npy")}
    pool = np.load(embedding_dir / "pool.npy", mmap_mode="r", allow_pickle=False)
    val = np.load(embedding_dir / "val_text.npy", mmap_mode="r", allow_pickle=False)
    captions = _read(caption_list)
    caption_index = {name: i for i, name in enumerate(captions)}
    dimension = marker["dimension"]
    if (len(caption_index) != len(captions) or val.shape != (len(captions), dimension) or
            pool.shape != (marker["num_pool_captions"], dimension) or pool.dtype != np.float32 or val.dtype != np.float32):
        raise ValueError("Invalid caption embedding alignment or precision")
    seen = [] if seen_query_ids is None else _read(Path(seen_query_ids))
    if not isinstance(seen, list) or not all(isinstance(i, str) for i in seen):
        raise ValueError("--seen-query-ids requires a JSON array of validation query ID strings")
    with query_file.open() as stream:
        gaps = select_gap_queries((json.loads(line) for line in stream if line.strip()),
                                  lowest_fraction=campaign["gap_fraction"], max_queries=campaign["max_gap_queries"],
                                  seen_query_ids=seen, as_recorded=as_recorded)
    vectors = {query_id(row): val[caption_index[row["caption"]]] for row in gaps}
    data = run / "data/pas"
    if not data.is_dir():
        data = run / manifest["data"]["root"]
    vocab_path, val_path = data / "meta/attribute_vocab.json", data / "meta/val_pairs.json"
    for path in (vocab_path, val_path):
        _hash(path, manifest["data"]["files_sha256"]["meta/" + path.name])
    neighbors = campaign["neighbors_per_query"] if neighbors_per_query is None else neighbors_per_query
    budget = campaign["max_new_pairs_per_iteration"] if max_samples is None else max_samples
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        count, low, high = db.execute("SELECT COUNT(*),MIN(id),MAX(id) FROM captions").fetchone()
        if (count, low, high) != (len(pool), 0, len(pool)-1):
            raise ValueError("SQLite caption IDs are not contiguous caption embedding indices")
        index = PasPoolIndex(_pool_rows(db), _read(vocab_path), excluded_ids=history)
        result = select_pas_pairs(gaps, index, pool, vectors, neighbors_per_query=neighbors, max_samples=budget,
                                  device=device, as_recorded=as_recorded)
        ids = result["pair_ids"]
        seed = {row[0] for row in db.execute("SELECT id FROM records WHERE seed=1")}
        cumulative = sorted(seed.union(history, ids))
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".pas_mine_") as temp:
            stage = Path(temp) / "mining"
            stage.mkdir()
            for name, obj in (("gaps.json", {"queries": gaps}), ("matches.json", result["matches"]),
                              ("new_pair_ids.json", ids), ("cumulative_pair_ids.json", cumulative)):
                _write(stage / name, obj)
            _write_original_rows(stage / "mined_pairs.jsonl", ids, db, val_path)
            summary = dict(status="complete", iteration=iteration, source_run=str(run), evaluation=str(evaluation_dir),
                           source_split="val", new_pairs=len(ids), cumulative_pairs=len(cumulative), seed_pairs=len(seed),
                           history_pairs=len(history), selection=result["summary"], gap_fraction=campaign["gap_fraction"],
                           max_gap_queries=campaign["max_gap_queries"], seen_query_count=len(seen), device=device,
                           input_binding=dict(expected, queries_sha256=queries_hash, history_sha256=history_hash,
                                              embeddings_sha256=hashes, seen_query_ids_sha256=(
                                                  _hash(Path(seen_query_ids)) if seen_query_ids is not None else None)),
                           output_sha256={p.name: _hash(p) for p in stage.iterdir()})
            _write(stage / "summary.json", summary)
            stage.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="DEFT run containing manifest.json and saved caption embeddings")
    parser.add_argument("--iteration", required=True, type=int, help="Internal mining iteration, starting at 1")
    parser.add_argument("--output", required=True, type=Path, help="New output directory outside the source run")
    parser.add_argument("--neighbors-per-query", type=int, help="Override this round's positive + contrast slot count")
    parser.add_argument("--max-samples", type=int, help="Override this round's unique training-pair budget")
    parser.add_argument("--seen-query-ids", type=Path, help="Optional JSON list of previously targeted query IDs to deprioritize")
    parser.add_argument("--device", default="cpu", help="cpu for reference FP32 replay; cuda or cuda:N for cuML neighbors")
    parser.add_argument("--as-recorded", action="store_true",
                        help="Replay original evaluation and missing-ID diagnoses as saved, including legacy errors")
    args = parser.parse_args()
    summary = mine_round(**vars(args))
    print(json.dumps({k: summary[k] for k in ("status", "iteration", "new_pairs", "cumulative_pairs")}))


if __name__ == "__main__":
    main()
