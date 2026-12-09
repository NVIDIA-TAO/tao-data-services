# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PAS DEFT mining from validation AP, ranked gallery evidence and original training pairs."""

from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
import math
from numbers import Real

import numpy as np

from khai_data_services.ops.tmm import nearest_cosine

from .index import PasPoolIndex, UNKNOWN_LABELS, integer


def _stripped(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Record requires nonempty {key!r}")
    return value.strip()


def query_id(row) -> str:
    """Same identity as the DEFT evaluator's dataset/difficulty/exact-caption key."""
    fields = [_stripped(row, key) for key in ("dataset", "query_type", "caption")]
    return sha256(json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def select_gap_queries(records, *, lowest_fraction=0.25, max_queries=10000, seen_query_ids=(),
                       as_recorded=False):
    """Select bottom-AP validation queries per dataset/difficulty in stratified order.

    The percentile is computed over distinct queries with positive ground truth.
    Perfect AP is removed after the quantile cut. Within that cut, optional previous
    targets are considered after unseen queries in their own stratum.
    """
    if isinstance(lowest_fraction, bool) or not isinstance(lowest_fraction, Real) or not 0 < lowest_fraction <= 1:
        raise ValueError("lowest_fraction must be in (0, 1]")
    if integer(max_queries, "max_queries") <= 0:
        raise ValueError("max_queries must be positive")
    unique = {}
    for record in records:
        if record.get("source_split") != "val":
            raise ValueError("PAS gap targeting requires original validation evidence")
        if _stripped(record, "query_type") not in ("easy", "medium", "hard"):
            continue
        ap = record.get("ap")
        if isinstance(ap, bool) or not isinstance(ap, Real) or not 0 <= ap <= 1:
            raise ValueError("Expected measured per-query AP in [0,1]")
        count = integer(record.get("num_gt"), "num_gt")
        if count < 0:
            raise ValueError("num_gt cannot be negative")
        identity = query_id(record)
        row = dict(record, ap=float(ap), num_gt=count, query_id=identity)
        previous = unique.setdefault(identity, row)
        if (previous["ap"], previous["num_gt"]) != (row["ap"], count):
            raise ValueError("Duplicate validation query has inconsistent AP or ground truth")

    strata = defaultdict(list)
    for row in unique.values():
        if row["num_gt"]:
            strata[row["dataset"], row["query_type"]].append(row)
    queues = deque()
    seen = set(seen_query_ids)
    for key in sorted(strata):
        rows = sorted(strata[key], key=lambda r: (r["ap"], r["query_id"]))
        cut = math.ceil(len(rows) * lowest_fraction)
        failures = [row for row in rows[:cut] if row["ap"] < 1.0]
        if failures:
            # Stable sort preserves AP and query-ID tie breaking within each history class.
            queues.append(deque(sorted(failures, key=lambda r: r["query_id"] in seen)))
    selected = []
    while queues and len(selected) < max_queries:
        queue = queues.popleft()
        row = queue.popleft()
        if "root_cause" in row and not as_recorded:
            row = dict(row, root_cause=_repair_missing_observations(row["root_cause"]))
        selected.append(row)
        if queue:
            queues.append(queue)
    return selected


def _labels(vocab):
    return [vocab["id_to_value"][name] for name in vocab["attributes"]]


def _check_values(values, columns, field):
    if len(values) != len(columns):
        raise ValueError(f"{field} does not match the scalar vocabulary width")
    for value, labels in zip(values, columns):
        if not -1 <= integer(value, field) < len(labels):
            raise ValueError(f"{field} contains an out-of-vocabulary scalar ID")


def _diagnosis_summary(evidence):
    counts, grouped = Counter(), {}
    for item in evidence:
        known = item["contradictions"]
        counts["ranked_negative_images"] += 1
        counts["known_scalar_contradiction_images"] += bool(known)
        counts["unknown_scalar_images"] += bool(item["unknown_attribute_indices"])
        counts["accessory_annotation_absence_images"] += bool(item["missing_accessory_annotations"])
        counts["pattern_hue_schema_ambiguity_images"] += bool(item["pattern_hue_schema_ambiguity_attribute_indices"])
        counts["unknown_only_or_accessory_only_images"] += not bool(known)
        if item["strictly_above_weakest_positive"]:
            for contradiction in known:
                key = (contradiction["attribute_index"], contradiction["expected_id"], contradiction["observed_id"])
                root = grouped.setdefault(key, dict(contradiction, first_rank=item["rank"],
                                                    evidence_count=0, reciprocal_rank_weight=0.0))
                root["evidence_count"] += 1
                root["reciprocal_rank_weight"] += 1.0 / item["rank"]
    roots = sorted(grouped.values(), key=lambda r: (
        -r["reciprocal_rank_weight"], r["first_rank"], r["attribute_index"], r["observed_id"]))
    return dict(status="known_scalar_confusion" if roots else "no_known_scalar_confusion_in_topk",
                counts=dict(counts), confusions=roots)


def _repair_missing_observations(evidence):
    """Older evaluations sometimes decoded -1 as the vocabulary's last label."""
    items = evidence.get("retrieved_negatives", [])
    corrected, changes = [], 0
    for item in items:
        missing = [c for c in item["contradictions"] if c["observed_id"] < 0]
        if missing:
            changes += len(missing)
            known = [c for c in item["contradictions"] if c["observed_id"] >= 0]
            unknown = set(item["unknown_attribute_indices"]).union(c["attribute_index"] for c in missing)
            item = dict(item, contradictions=known, unknown_attribute_indices=sorted(unknown))
        corrected.append(item)
    if changes:
        return dict(evidence, retrieved_negatives=corrected, legacy_missing_observations_reclassified=changes,
                    **_diagnosis_summary(corrected))
    return evidence


def diagnose_query(scores, ground_truth, gallery, signatures, vocab, topk=20):
    """Diagnose scalar contradictions in the top-k native validation gallery.

    Scores and integer ground-truth offsets refer to exactly the same gallery order.
    The signatures are distinct (text_attribute_ids, text_accessory_ids) pairs for
    this dataset, difficulty and exact caption. Accessory absence, missing labels
    and pattern/hue ambiguity are retained as evidence but cannot become targets.
    """
    if integer(topk, "topk") <= 0:
        raise ValueError("topk must be positive")
    if len(signatures) != 1:
        return dict(status="ambiguous_query_signatures", num_signatures=len(signatures),
                    confusions=[], visually_verified=False)
    attrs, accessories = signatures[0]
    columns = _labels(vocab)
    _check_values(attrs, columns, "query_attr_values")
    attrs = [int(v) for v in attrs]
    accessories = [integer(v, "accessory ID") for v in accessories]
    if any(v < 0 for v in accessories):
        raise ValueError("Accessory IDs must be nonnegative")
    if any(v >= 0 and labels[v] in UNKNOWN_LABELS for v, labels in zip(attrs, columns)):
        return dict(status="query_requires_unknown_value", confusions=[], visually_verified=False)
    scores = np.asarray(scores)
    if scores.shape != (len(gallery),) or not np.isfinite(scores).all():
        raise ValueError("Scores must be finite and aligned to the native validation gallery")
    gt = {integer(i, "ground_truth") for i in ground_truth}
    if not gt or min(gt) < 0 or max(gt) >= len(gallery):
        raise ValueError("Root-cause diagnosis requires nonempty valid gallery ground truth")
    order = np.argsort(-scores, kind="stable")
    last_rank = max(rank for rank, offset in enumerate(order, 1) if int(offset) in gt)
    weakest = min(float(scores[i]) for i in gt)
    evidence = []
    for rank, offset in enumerate(order[:min(topk, last_rank-1)], 1):
        if int(offset) in gt:
            continue
        image = gallery[offset]
        actuals = image["image_attr_values"]
        _check_values(actuals, columns, "image_attr_values")
        contradictions, unknown, ambiguous = [], [], []
        similarity = float(scores[offset])
        for col, (wanted, actual, labels) in enumerate(zip(attrs, actuals, columns)):
            actual = int(actual)
            if wanted < 0 or wanted == actual:
                continue
            if actual < 0 or labels[actual] in UNKNOWN_LABELS:
                unknown.append(col)
                continue
            if "camouflage" in (labels[wanted], labels[actual]):
                ambiguous.append(col)
                continue
            item = dict(attribute_index=col, attribute=vocab["attributes"][col],
                        expected_id=wanted, observed_id=actual, expected=labels[wanted], observed=labels[actual])
            contradictions.append(item)
        missing = sorted(set(accessories).difference(image["image_accessory_ids"]))
        evidence.append(dict(rank=rank, image_key=image["image_key"], similarity=similarity,
                             margin_over_weakest_positive=similarity-weakest,
                             strictly_above_weakest_positive=similarity > weakest,
                             contradictions=contradictions, unknown_attribute_indices=unknown,
                             pattern_hue_schema_ambiguity_attribute_indices=ambiguous,
                             missing_accessory_annotations=missing))
    return dict(query_attr_values=attrs, query_accessory_ids=accessories, last_positive_rank=last_rank,
                weakest_positive_similarity=weakest, topk=topk, retrieved_negatives=evidence,
                visually_verified=False, **_diagnosis_summary(evidence))


def supported_roots(evidence, vocab, as_recorded):
    """Replay the historical missing-ID decoding only for an explicit archive comparison."""
    if not evidence["confusions"]:
        return
    columns = _labels(vocab)
    attrs = evidence["query_attr_values"]
    _check_values(attrs, columns, "query_attr_values")
    if any(value >= 0 and labels[value] in UNKNOWN_LABELS for value, labels in zip(attrs, columns)):
        return
    for root in evidence["confusions"]:
        col = integer(root["attribute_index"], "attribute_index")
        if not 0 <= col < len(columns):
            raise ValueError("Unknown confusion attribute index")
        wanted = integer(root["expected_id"], "expected_id")
        actual = integer(root["observed_id"], "observed_id")
        legacy_missing = as_recorded and actual == -1
        if wanted < 0 or (actual < 0 and not legacy_missing):
            continue
        labels = columns[col]
        if max(wanted, actual) >= len(labels) or attrs[col] != wanted or wanted == actual:
            raise ValueError("Confusion disagrees with the query signature or scalar vocabulary")
        if {labels[wanted], labels[actual]}.intersection(UNKNOWN_LABELS | {"camouflage"}):
            continue
        if (root["attribute"], root["expected"], root["observed"]) != (
                vocab["attributes"][col], labels[wanted], labels[actual]):
            raise ValueError("Confusion label names disagree with the supplied vocabulary")
        yield root


def select_pas_pairs(gaps, index: PasPoolIndex, pool_embeddings, query_vectors, *,
                     neighbors_per_query, max_samples, device="cpu", as_recorded=False):
    """Mine original pairs with per-side TMM cosine search and a global unique-pair cap (``max_samples`` None: none).

    Both text embedding sets must be L2-normalized and from the same checkpoint.
    Pool embedding rows are addressed by caption_id, validation vectors by query_id.
    Pair IDs are returned in numeric order. Matches preserve allocation order, with
    every accepted link retained even when several queries select the same pair.
    The archive replay option retains historical negative-ID diagnoses. Only the
    expected side can supply candidates for those diagnoses in the original index.
    """
    topn = integer(neighbors_per_query, "neighbors_per_query")
    budget = None if max_samples is None else integer(max_samples, "max_samples")
    if topn < 2 or (budget is not None and budget < 0):
        raise ValueError("PAS mining requires at least two neighbor slots and a nonnegative pair budget")
    matrix = np.asarray(pool_embeddings)
    if matrix.ndim != 2 or (len(index.caption_ids) and index.caption_ids.max() >= len(matrix)):
        raise ValueError("Pool caption IDs are not aligned with the caption embedding matrix")
    n_pos, n_contrast = (topn+1)//2, topn//2
    groups, stats, root_counts = [], Counter(), Counter()
    for gap in gaps:
        if gap.get("source_split") != "val":
            raise ValueError("PAS mining requires validation gaps")
        evidence = gap.get("root_cause")
        if evidence is None:
            raise ValueError("Validation gap requires measured PAS root_cause evidence")
        if not as_recorded:
            evidence = _repair_missing_observations(evidence)
        identity = query_id(gap)
        roots = list(supported_roots(evidence, index.vocab, as_recorded))
        if as_recorded:
            stats["archived_missing_id_roots"] += sum(r["observed_id"] == -1 for r in roots)
        stats[evidence["status"]] += 1
        stats.update(evidence.get("counts", {}))
        if "legacy_missing_observations_reclassified" in evidence:
            stats["legacy_missing_observations_reclassified"] += evidence["legacy_missing_observations_reclassified"]
        root_counts.update((r["attribute"], r["expected"], r["observed"]) for r in roots)
        chosen = []
        for root in roots:
            required, accessories = evidence["query_attr_values"], evidence["query_accessory_ids"]
            focal = root["attribute_index"]
            positives = index.find(required, accessories, focal, root["expected_id"])
            contrasts = index.find(required, accessories, focal, root["observed_id"])
            if not (len(positives) or len(contrasts)):
                continue
            for side, offsets, count in (("positive", positives, n_pos), ("contrast", contrasts, n_contrast)):
                ids, scores = nearest_cosine(
                    matrix, query_vectors[identity], count, source_rows=index.caption_ids[offsets],
                    source_ids=index.pair_ids[offsets], normalized=True, device=device,
                )
                for rank, (pair_id, score) in enumerate(zip(ids, scores), 1):
                    chosen.append(dict(training_idx=int(pair_id), caption_similarity=float(score),
                                       neighbor_rank_within_side=rank, side=side, validation_query_id=identity,
                                       validation_dataset=gap["dataset"], validation_query_type=gap["query_type"],
                                       validation_ap=gap["ap"], confusion=root, eligible_pairs_on_side=len(offsets),
                                       image_hardness_measured=False, visually_verified=False))
                stats[f"raw_{side}_links"] += len(ids)
            stats["queries_with_candidates"] += 1
            stats["queries_with_both_sides"] += bool(len(positives) and len(contrasts))
            if root["observed_id"] == -1:
                stats["queries_mined_from_archived_missing_id_root"] += 1
            break
        if roots and not chosen:
            stats["queries_without_exact_train_candidates"] += 1
        groups.append(chosen)

    selected, matches = set(), []
    for rank in range(topn):
        for group in groups:
            if rank >= len(group):
                continue
            link = group[rank]
            pair_id = link["training_idx"]
            if pair_id not in selected and budget is not None and len(selected) >= budget:
                stats["budget_links_excluded"] += 1
                continue
            stats["duplicate_links_collapsed"] += pair_id in selected
            selected.add(pair_id)
            matches.append(link)
    if as_recorded:
        historical_pairs = [m["training_idx"] for m in matches if m["confusion"]["observed_id"] == -1]
        stats["links_from_archived_missing_id_root"] = len(historical_pairs)
        stats["unique_pairs_linked_to_archived_missing_id_root"] = len(set(historical_pairs))
    summary = dict(method="metadata_confusion_current_model_v1", selected_pairs=len(selected),
                   missing_id_policy="as_recorded" if as_recorded else "unknown",
                   target_queries=len(groups), pair_budget=budget, neighbors_per_query_maximum=topn,
                   positive_slots=n_pos, contrast_slots=n_contrast, metadata_index=index.summary,
                   eligible_pairs=int(index.eligible.sum()), fallback_fill=False,
                   confusion_query_counts=[dict(attribute=a, expected=w, observed=o, queries=count)
                                           for (a, w, o), count in sorted(root_counts.items())], **stats)
    return dict(pair_ids=sorted(selected), matches=matches, summary=summary)
