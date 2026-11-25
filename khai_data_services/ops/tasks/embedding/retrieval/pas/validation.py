# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score PAS validation with its original per-dataset scalar-plus-accessory gallery."""

from collections import defaultdict
from itertools import islice

import numpy as np

from .index import integer
from .selection import diagnose_query, query_id


_DIFFICULTIES = ("easy", "medium", "hard")


def _required(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"PAS validation requires nonempty {field}")
    return value.strip()


def _sample_id(row):
    value = row.get("sample_id", row.get("source_sample_id"))
    if value is None and "idx" in row:
        index = integer(row["idx"], "idx")
        if index >= 0:
            return f"val-{index}"
    return _required(value, "sample_id")


class _Vocabulary:
    def __init__(self, vocab):
        names = vocab["attributes"]
        if not names or len(set(names)) != len(names):
            raise ValueError("PAS scalar vocabulary requires distinct named columns")
        self.columns = []
        self.missing = []
        for name in names:
            labels = vocab["id_to_value"][name]
            if not isinstance(labels, list) or not labels or any(not isinstance(v, str) for v in labels):
                raise ValueError(f"Invalid PAS scalar vocabulary for {name}")
            self.columns.append(len(labels))
            # The original TAO file loader maps only "not visible" to -1 on both sides.
            self.missing.append({i for i, label in enumerate(labels)
                                 if " ".join(label.replace("_", " ").lower().split()) == "not visible"})
        self.accessories = vocab.get("accessory_id_to_value")

    def signature(self, row, side):
        field = f"{side}_attr_values"
        values = row.get(field)
        if not isinstance(values, (list, tuple)) or len(values) != len(self.columns):
            raise ValueError(f"{field} does not match the PAS scalar vocabulary width")
        attrs = []
        for raw, size, missing in zip(values, self.columns, self.missing):
            value = integer(raw, field)
            if not -1 <= value < size:
                raise ValueError(f"{field} contains an out-of-vocabulary scalar ID")
            attrs.append(-1 if value in missing else value)
        field = f"{side}_accessory_ids"
        values = row.get(field)
        if not isinstance(values, (list, tuple)):
            raise ValueError(f"{field} must be a list of original accessory IDs")
        acc = tuple(integer(v, field) for v in values)
        if len(set(acc)) != len(acc) or any(v <= 0 for v in acc):
            raise ValueError(f"{field} must contain unique positive accessory IDs")
        if self.accessories is not None and any(v >= len(self.accessories) for v in acc):
            raise ValueError(f"{field} contains an out-of-vocabulary accessory ID")
        return tuple(attrs), acc


def _prepare(rows, vocab):
    gallery, paired = {}, {}
    captions, sample_ids = {}, defaultdict(list)
    groups = defaultdict(dict)
    ordered = defaultdict(dict)
    used_ids = set()
    # Pair rows have both modalities. Split-format manifests repeat each
    # physical image once as an explicit gallery row.
    for row in rows:
        sid = _sample_id(row)
        if sid in used_ids:
            raise ValueError(f"Duplicate validation sample ID {sid}")
        used_ids.add(sid)
        if row.get("source_split", "val") not in ("val", "proxy"):
            raise ValueError("PAS scoring requires proxy/validation rows")
        role = row.get("role", "both")
        if role not in ("both", "pair", "query", "gallery"):
            raise ValueError(f"Unsupported PAS validation role {role!r}")
        dataset = _required(row.get("dataset"), "dataset")
        path = _required(row.get("image_path") or row.get("file_name"), "source image path").replace("\\", "/")
        key = (dataset, path)
        if role != "query":
            attrs, acc = vocab.signature(row, "image")
            if key in gallery:
                original = gallery[key]
                if role == "gallery" or (attrs, acc) != (original["image_attr_values"], original["image_accessory_ids"]):
                    raise ValueError(f"Duplicate or inconsistent validation gallery image {key}")
            else:
                file_name = _required(row.get("file_name") or row.get("unique_name"), "file_name")
                gallery[key] = dict(image_key=f"{dataset}\t{path}", sample_id=sid, file_name=file_name,
                                    image_attr_values=attrs, image_accessory_ids=acc,
                                    identity=row.get("identity", row.get("person_key")))
        if role == "gallery":
            continue
        # Native evaluation orders each gallery by first occurrence in its pair sequence.
        ordered[dataset].setdefault(key, None)
        kind = _required(row.get("query_type"), "query_type")
        if kind not in _DIFFICULTIES:
            if kind in ("natural_caption", "original_captions"):
                continue
            raise ValueError(f"Unsupported PAS validation query_type {kind!r}")
        caption = _required(row.get("caption"), "caption")
        signature = vocab.signature(row, "text")
        if kind != "hard" and signature[1]:
            raise ValueError("Original easy/medium PAS queries must not require accessories")
        group = groups[dataset, kind].setdefault(caption, {})
        group.setdefault(signature, None)
        captions.setdefault(caption, sid)
        qid = query_id(dict(dataset=dataset, query_type=kind, caption=caption))
        sample_ids[qid].append(sid)
        # Check against gallery metadata after reading all rows (roles can be interleaved).
        image = None
        if role == "query" and ("image_attr_values" in row or "image_accessory_ids" in row):
            image = vocab.signature(row, "image")
        paired[sid] = key, signature[1], image, row.get("identity", row.get("person_key"))

    if not groups or {key for keys in ordered.values() for key in keys} != gallery.keys():
        raise ValueError("Validation queries must reference the complete, dataset-scoped proxy gallery")
    for key, accessories, image, identity in paired.values():
        source = gallery[key]
        if image is not None and image != (source["image_attr_values"], source["image_accessory_ids"]):
            raise ValueError(f"Query/gallery disagree on image metadata for {key}")
        if identity is not None and source["identity"] is not None and identity != source["identity"]:
            raise ValueError(f"Query/gallery disagree on identity for {key}")
        if not set(accessories).issubset(source["image_accessory_ids"]):
            raise ValueError(f"Required hard query accessories are absent on its paired image {key}")
    galleries = {dataset: [gallery[key] for key in keys] for dataset, keys in ordered.items()}
    return galleries, groups, captions, dict(sample_ids)


def _vectors(embed, rows, image_root):
    result = embed(rows, image_root)
    if set(result) != {row["sample_id"] for row in rows}:
        raise ValueError("PAS embedding output IDs do not match its input rows")
    vectors = {}
    for key, value in result.items():
        vector = np.asarray(value, dtype=np.float32)
        if vector.ndim != 1 or not vector.size or not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-4):
            raise ValueError(f"Expected finite, L2-normalized model embedding for {key}")
        vectors[key] = vector
    return vectors


def _query_items(groups, attributes, accessory_masks):
    """Generate only scored queries, unioning matches of all their exact-caption signatures."""
    for caption, signatures in groups.items():
        combined = np.zeros(len(attributes), dtype=bool)
        for wanted, accessories in signatures:
            mask = np.ones(len(attributes), dtype=bool)
            for column, value in enumerate(wanted):
                if value >= 0:
                    mask &= attributes[:, column] == value
            for accessory in accessories:
                mask &= accessory_masks[accessory]
            combined |= mask
        gt = np.flatnonzero(combined)
        if len(gt):
            yield caption, gt, list(signatures)


def _metrics(scores, gt):
    relevant = np.zeros(len(scores), dtype=bool)
    relevant[gt] = True
    ranking = np.argsort(-scores, kind="stable")
    ranks = np.flatnonzero(relevant[ranking]).astype(np.float64) + 1.0
    positives, negatives = len(gt), len(scores) - len(gt)
    hits = int(np.count_nonzero(ranks <= 5))
    auc = 1.0
    if negatives:
        reverse_rank_sum = (len(scores) - ranks + 1).sum()
        auc = (reverse_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
    return dict(ap=float(np.mean(np.arange(1, positives+1) / ranks)), num_gt=positives,
                first_pos=float(ranks[0]), rank1=float(ranks[0] <= 1), rank5=float(ranks[0] <= 5),
                auc=float(auc), top_k_rate=hits / min(5, positives), zero_match=float(hits == 0))


def score_validation(proxy_rows, vocab, embed, image_root, *, topk=20):
    """Return native PAS per-query records, caption embeddings and original proxy query IDs.

    Pass the model pack's data_enhancer.embed callable. It receives disjoint text-only
    and image-only model inputs and returns unit vectors. Each image is embedded once
    per dataset and each distinct caption once across the split.
    """
    if integer(topk, "topk") <= 0:
        raise ValueError("topk must be positive")
    galleries, groups, captions, sample_ids = _prepare(proxy_rows, _Vocabulary(vocab))
    text_inputs = [dict(sample_id=sid, text=caption) for caption, sid in captions.items()]
    text = _vectors(embed, text_inputs, image_root)
    text_by_caption = {caption: text[sid] for caption, sid in captions.items()}
    image_inputs = [dict(sample_id=g["sample_id"], file_name=g["file_name"])
                    for gallery in galleries.values() for g in gallery]
    images = _vectors(embed, image_inputs, image_root)
    records = []
    for dataset in sorted(galleries, key=lambda name: (name != "RSTPReid", name)):
        gallery = galleries[dataset]
        matrix = np.stack([images[g["sample_id"]] for g in gallery])
        attrs = np.array([g["image_attr_values"] for g in gallery])
        acc = defaultdict(lambda: np.zeros(len(gallery), dtype=bool))
        for i, g in enumerate(gallery):
            for accessory in g["image_accessory_ids"]:
                acc[accessory][i] = True
        for kind in _DIFFICULTIES:
            items = _query_items(groups.get((dataset, kind), {}), attrs, acc)
            while batch := list(islice(items, 512)):
                vectors = np.stack([text_by_caption[caption] for caption, _, _ in batch])
                for scores, (caption, gt, signatures) in zip(vectors @ matrix.T, batch):
                    records.append(dict(source_split="val", dataset=dataset, query_type=kind, caption=caption,
                                        gallery_size=len(gallery), **_metrics(scores, gt),
                                        root_cause=diagnose_query(scores, gt, gallery, signatures, vocab, topk)))
    return records, text_by_caption, sample_ids
