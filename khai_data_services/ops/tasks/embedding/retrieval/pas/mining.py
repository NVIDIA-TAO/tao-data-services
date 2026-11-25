# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mine original PAS training pairs from the current checkpoint's validation failures."""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from khai_data_services.ops.tmm import search_device

from .index import PasPoolIndex, integer
from .selection import query_id, select_gap_queries, select_pas_pairs
from .validation import score_validation


def attribute_vocab(folder=None):
    """Use the released v3.1.1 scalar IDs, or the explicit dataset vocabulary."""
    path = Path(folder) / "attribute_vocab.json" if folder else Path(__file__).with_name("attribute_vocab.json")
    vocab = json.loads(path.read_text())
    if folder and (Path(folder) / "accessory_vocab.json").exists():
        vocab["accessory_id_to_value"] = json.loads((Path(folder) / "accessory_vocab.json").read_text())["id_to_value"]
    return vocab


def _validate_splits(proxy, pool):
    seen_ids, seen_people, seen_images = set(), set(), set()
    for rows, splits in ((proxy, {"proxy", "val"}), (pool, {"train", "mining_pool"})):
        ids, people, images = set(), set(), set()
        for row in rows:
            if any(row[key] not in splits for key in ("split", "source_split") if key in row):
                raise ValueError("Mixed or held-out split in PAS mining input")
            if row.get("source_role") in {"benchmark", "test"} or row.get("role") in {"benchmark", "test"}:
                raise ValueError("Held-out benchmark rows cannot be used for PAS mining")
            key = row["sample_id"]
            if not isinstance(key, str) or not key or key in ids:
                raise ValueError("Missing or duplicate PAS sample_id")
            ids.add(key)
            person = row.get("identity") or row.get("person_key")
            if person:
                people.add((row["dataset"], person))
            images.add((row["dataset"], row["file_name"]))
        if ids & seen_ids or people & seen_people or images & seen_images:
            raise ValueError("Validation and mining pool overlap in sample, person or image identity")
        seen_ids, seen_people, seen_images = ids, people, images


def _pool_captions(pool, captions):
    """Bind each source pair to a numeric tie-break ID and a deduplicated text embedding."""
    for offset, row in enumerate(pool):
        caption = row["caption"]
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError("PAS training captions must be nonempty text")
        yield {**row, "idx": row.get("idx", offset),
               "caption_id": captions.setdefault(caption, len(captions))}


def _encode_pool(captions, encode, root):
    """Encode each distinct training caption once without duplicating the entire matrix."""
    texts = list(captions)
    matrix = None
    for offset in range(0, len(texts), 512):
        rows = [{"sample_id": str(i), "text": texts[i]}
                for i in range(offset, min(offset + 512, len(texts)))]
        vectors = encode(rows, root)
        if set(vectors) != {row["sample_id"] for row in rows}:
            raise ValueError("Training caption encoder returned unexpected sample IDs")
        block = np.stack([vectors[row["sample_id"]] for row in rows]).astype(np.float32, copy=False)
        if block.ndim != 2 or not np.allclose(np.linalg.norm(block, axis=1), 1., atol=1e-4):
            raise ValueError("Expected finite unit vectors for training captions")
        if matrix is None:
            matrix = np.empty((len(texts), block.shape[1]), dtype=np.float32)
        matrix[offset:offset + len(block)] = block
    return matrix if matrix is not None else np.empty((0, 0), dtype=np.float32)


def find_gaps(proxy, vocab, encode, proxy_images, *, gap_fraction=.25, max_gap_queries=10000, evidence_depth=20,
              seen_query_ids=()):
    """Score the validation queries with the current checkpoint and select the lowest-AP gaps.

    Returns the gap report (per-query AP, the gaps and their confusion evidence), the gaps, the validation
    caption vectors and each query's proxy sample IDs.
    """
    records, text_vectors, query_samples = score_validation(proxy, vocab, encode, proxy_images, topk=evidence_depth)
    gaps = select_gap_queries(records, lowest_fraction=gap_fraction, max_queries=max_gap_queries,
                              seen_query_ids=seen_query_ids)
    gap_ids = {gap["query_id"] for gap in gaps}
    samples = []
    for record in records:
        identity = query_id(record)
        samples.extend({"sample_id": key, "query_id": identity, "ap": record["ap"],
                        "hardness": 1. - record["ap"], "bad": identity in gap_ids}
                       for key in query_samples[identity])
    report = {"ground_truth_mode": "scalar_plus_accessories", "validation_query_count": len(records),
              "sample_count": len(samples), "bad_sample_count": sum(sample["bad"] for sample in samples),
              "gap_query_count": len(gaps), "gaps": gaps, "samples": samples}
    return report, gaps, text_vectors, query_samples


def _reported_gaps(report, encode, proxy_images, proxy_vectors=None):
    """``find_gaps``' outputs from its saved ``report``: each gap caption's vector is its first query row's in
    ``proxy_vectors`` (the analyzed evaluation's, by sample id), else the caption is encoded once more."""
    gaps = report["gaps"]
    query_samples = defaultdict(list)
    for sample in report["samples"]:
        query_samples[sample["query_id"]].append(sample["sample_id"])
    if proxy_vectors is not None:
        missing = [gap["query_id"] for gap in gaps if query_samples[gap["query_id"]][0] not in proxy_vectors]
        if missing:
            raise ValueError(f"The proxy embeddings lack {len(missing)} gap queries, e.g. {missing[0]}")
        return report, gaps, {gap["caption"]: proxy_vectors[query_samples[gap["query_id"]][0]] for gap in gaps}, \
            query_samples
    captions = sorted({gap["caption"] for gap in gaps})
    vectors = encode([{"sample_id": str(i), "text": caption} for i, caption in enumerate(captions)], proxy_images)
    if set(vectors) != {str(i) for i in range(len(captions))}:
        raise ValueError("Validation caption encoder returned unexpected sample IDs")
    return report, gaps, {caption: vectors[str(i)] for i, caption in enumerate(captions)}, query_samples


def mine_round(proxy, pool, *, proxy_images, pool_images, encode, vocab, neighbors_per_query,
               max_samples, excluded=(), exploration_fraction=0., explore=None, gap_fraction=.25,
               max_gap_queries=10000, evidence_depth=20, seen_query_ids=(), device="auto", gap_report=None,
               proxy_vectors=None):
    """Shared standard and hybrid PAS retrieval. The optional callback supplies pool exploration. ``gap_report``: the
    checkpoint's ``find_gaps`` report already made, so the proxy is not rescored; its gap captions' vectors are their
    rows' in ``proxy_vectors`` (by sample id) when given, else encoded again. ``max_samples`` None: no limit."""
    _validate_splits(proxy, pool)
    device = search_device(device)
    if integer(neighbors_per_query, "neighbors_per_query") < 2:
        raise ValueError("PAS requires at least two slots to allocate both sides")
    if max_samples is None and exploration_fraction:
        raise ValueError("PAS exploration needs max_samples (its share of the budget)")
    if not 0 <= exploration_fraction <= 1 or (max_samples is not None and integer(max_samples, "max_samples") < 1):
        raise ValueError("Invalid PAS mining budget or exploration fraction")
    if exploration_fraction and explore is None:
        raise ValueError("Hybrid exploration needs the bound model's uncertainty scorer")
    excluded = set(excluded)
    pair_ids = {row["sample_id"]: row.get("idx", offset) for offset, row in enumerate(pool)}
    if excluded - pair_ids.keys():
        raise ValueError("Excluded samples reference another PAS mining pool")
    captions = {}
    index = PasPoolIndex(_pool_captions(pool, captions), vocab,
                         excluded_ids=[pair_ids[key] for key in excluded])

    if gap_report is None:
        report, gaps, text_vectors, query_samples = find_gaps(
            proxy, vocab, encode, proxy_images, gap_fraction=gap_fraction, max_gap_queries=max_gap_queries,
            evidence_depth=evidence_depth, seen_query_ids=seen_query_ids)
    else:
        report, gaps, text_vectors, query_samples = _reported_gaps(gap_report, encode, proxy_images, proxy_vectors)
    retrieval_budget = None if max_samples is None else max_samples - math.ceil(max_samples * exploration_fraction)
    result = {"pair_ids": [], "matches": [], "summary": {}}
    if gaps and retrieval_budget != 0 and index.eligible.any():
        matrix = _encode_pool(captions, encode, pool_images)
        result = select_pas_pairs(gaps, index, matrix, {g["query_id"]: text_vectors[g["caption"]] for g in gaps},
                                  neighbors_per_query=neighbors_per_query, max_samples=retrieval_budget, device=device)
        del matrix

    by_pair = dict(zip(index.pair_ids, pool, strict=True))
    rows = [by_pair[i] for i in result["pair_ids"]]
    links = [{**link, "sample_id": by_pair[link["training_idx"]]["sample_id"]} for link in result["matches"]]
    first_link = {}
    for link in links:
        first_link.setdefault(link["sample_id"], link)
    matches = []
    for row in rows:
        link = first_link[row["sample_id"]]
        matches.append({"sample_id": row["sample_id"], "training_idx": link["training_idx"],
                        "reason": "failure_neighbor", "similarity": link["caption_similarity"],
                        "acquisition_score": link["caption_similarity"],
                        "query_sample_id": query_samples[link["validation_query_id"]][0]})
    gap_sample_ids = {key for gap in gaps for key in query_samples[gap["query_id"]]}
    exploration = {}
    if exploration_fraction and len(rows) < max_samples:
        already = {row["sample_id"] for row in rows}
        available = [row for row, valid in zip(pool, index.eligible, strict=True)
                     if valid and row["sample_id"] not in already]
        if available:
            seeds = [row for row in proxy if row["sample_id"] in gap_sample_ids]
            remaining = max_samples - len(rows)
            exploration = explore(available, seeds, rows, remaining)
            additions = exploration["matches"]
            by_id = {row["sample_id"]: row for row in available}
            ids = [match["sample_id"] for match in additions]
            if (len(ids) > remaining or len(ids) != len(set(ids)) or set(ids) - by_id.keys()
                    or any(match["reason"] != "uncertainty_exploration" for match in additions)):
                raise ValueError("Hybrid exploration returned invalid or reused samples")
            rows.extend(by_id[key] for key in ids)
            matches.extend(additions)

    summary = {**result["summary"], "algorithm": "metadata_confusion_current_model_v1",
               "device": device,
               "gap_fraction": gap_fraction, "max_gap_queries": max_gap_queries, "evidence_depth": evidence_depth,
               "neighbors_per_query": neighbors_per_query, "max_samples": max_samples, "retrieval_budget": retrieval_budget,
               "retrieval_selected": len(result["pair_ids"]), "exploration_selected": len(rows) - len(result["pair_ids"]),
               "exploration_fraction": exploration_fraction, "selected": len(rows)}
    if exploration:
        summary["exploration"] = exploration.get("summary", {})
    return report, {"rows": rows, "matches": matches, "deft_links": links, "summary": summary,
                    "query_sample_ids": sorted(gap_sample_ids), "excluded_sample_ids": sorted(excluded),
                    "evidence": exploration.get("evidence", {})}
