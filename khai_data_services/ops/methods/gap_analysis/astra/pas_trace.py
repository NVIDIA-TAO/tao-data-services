# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PAS inputs of ``gap_analysis.astra_attribute``: the dataset rows, and each query's ranking.

Rows are either the standard khai manifest rows (``role``, ``sample_id``, ``file_name``, ``caption``, ``text_attr_values`` and
``image_attr_values`` as attribute ids) or, for the legacy flow, PAS eval pairs. The ranking is the retrieval measurements'
own ``top_ids`` / ``gt_ids`` (scoring option ``trace_depth``), or, for the legacy flow, a ``pas_per_query.json``.

The legacy PAS evaluation (tao-pytorch ``run_pas_evaluation``) writes one trace record per evaluated query: ``dataset``,
``query_type``, ``caption``, ``gt`` and ``top`` (image keys ``<dataset>\\t<image_path>``, best first). The eval pairs carry
attribute *ids* (``text_attr_values`` / ``image_attr_values`` and the accessory id lists); the dataset's
``attribute_vocab.json`` and ``accessory_vocab.json`` turn them into the labels the method works with. "not visible" is a
missing value on both sides, as in the evaluation.
"""
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

TRACE_FILE = "pas_per_query.json"
ACCESSORY = "accessory"


def _canonical(label: Any) -> str:
    """``label`` lowercased with ``_`` as a space and single spaces."""
    return " ".join(str(label).strip().lower().replace("_", " ").split())


class Vocabulary:
    """The attribute and accessory labels of a PAS export."""

    def __init__(self, folder: str | Path) -> None:
        """Read ``attribute_vocab.json`` and ``accessory_vocab.json`` of ``folder``."""
        folder = Path(folder)
        attributes = json.loads((folder / "attribute_vocab.json").read_text(encoding="utf-8"))
        self.names = list(attributes["attributes"])
        self.values = {name: list(attributes["id_to_value"][name]) for name in self.names}
        self.accessories = list(json.loads((folder / "accessory_vocab.json").read_text(encoding="utf-8"))["id_to_value"])

    def attributes(self, ids: Sequence[int] | None) -> dict[str, str]:
        """``{attribute: label}`` of the scalar ids (negative, out of range and "not visible" ids are missing)."""
        found = {}
        for name, index in zip(self.names, ids or ()):
            labels = self.values[name]
            if 0 <= int(index) < len(labels) and _canonical(labels[int(index)]) != "not visible":
                found[name] = str(labels[int(index)])
        return found

    def accessory_labels(self, ids: Sequence[int] | None) -> list[str]:
        """The labels of accessory ``ids``."""
        return [str(self.accessories[int(i)]) for i in ids or () if 0 <= int(i) < len(self.accessories)]


def image_key(dataset: str, image_path: str) -> str:
    """The evaluation's image identity (``<dataset>\\t<image_path>``)."""
    return f"{dataset}\t{str(image_path).replace(chr(92), '/').strip()}"


def row_dataset(row: Mapping[str, Any]) -> str:
    """The row's dataset: its ``dataset`` field, else the folder after ``images`` or ``data`` in its image path."""
    explicit = str(row.get("dataset") or "").strip()
    if explicit:
        return explicit
    parts = [part for part in str(row.get("image_path") or "").replace("\\", "/").split("/") if part]
    for marker in ("images", "data"):
        if marker in parts and parts.index(marker) + 1 < len(parts):
            return parts[parts.index(marker) + 1].strip()
    return parts[0] if parts else ""


def is_pair(row: Mapping[str, Any]) -> bool:
    """Whether ``row`` is a legacy PAS eval pair (it names its image by ``unique_name`` or ``image_path``)."""
    return "unique_name" in row or "image_path" in row


def khai_row(row: Mapping[str, Any], vocabulary: Vocabulary) -> dict[str, Any]:
    """A standard khai manifest row in the shape ``astra_attribute`` reads.

    A gallery (or ``both``) row with image attributes is an image: ``image_id`` is its ``sample_id``, the id the
    retrieval measurements rank by, and ``attributes`` its labels. A query (or ``both``) row with text attributes
    asks for ``requested``. A row that is only a query carries no image, so it registers none.
    """
    role = row.get("role", "both")
    is_image = role in ("gallery", "both") and row.get("image_attr_values") is not None
    is_query = role in ("query", "both") and (row.get("text_attr_values") is not None or row.get("caption"))
    requested = vocabulary.attributes(row.get("text_attr_values")) if is_query else {}
    if is_query and row.get("text_accessory_ids"):
        requested[ACCESSORY] = vocabulary.accessory_labels(row["text_accessory_ids"])
    shown = vocabulary.attributes(row.get("image_attr_values")) if is_image else {}
    if is_image:
        shown[ACCESSORY] = vocabulary.accessory_labels(row.get("image_accessory_ids"))
    return {"sample_id": str(row["sample_id"]), "dataset": str(row.get("dataset") or ""),
            "query_type": str(row.get("query_type") or ("" if is_query else "gallery")),
            "caption": str(row.get("caption") or "") if is_query else "",
            "image_id": str(row["sample_id"]) if is_image else "", "file_name": str(row.get("file_name") or ""),
            "requested": requested, "attributes": shown if is_image and row.get("image_attr_values") else {}}


def pas_rows(pairs: Sequence[Mapping[str, Any]], vocabulary: Vocabulary) -> list[dict[str, Any]]:
    """Rows in the shape ``astra_attribute`` reads: ``requested`` and ``attributes`` as labels, ``image_id`` the id the
    ranking names the image by, ``file_name`` the image file and a unique ``sample_id``. Standard khai manifest rows are
    read natively (``khai_row``); legacy PAS eval pairs (``unique_name`` / ``image_path``) get the evaluation's image key as
    ``image_id`` and a ``sample_id`` of image, query type and caption.
    """
    rows = []
    for pair in pairs:
        if not is_pair(pair):
            rows.append(khai_row(pair, vocabulary))
            continue
        dataset = row_dataset(pair)
        requested = vocabulary.attributes(pair.get("text_attr_values"))
        shown = vocabulary.attributes(pair.get("image_attr_values"))
        if pair.get("text_accessory_ids"):
            requested[ACCESSORY] = vocabulary.accessory_labels(pair["text_accessory_ids"])
        if pair.get("image_attr_values") is not None:
            shown[ACCESSORY] = vocabulary.accessory_labels(pair.get("image_accessory_ids"))
        name = str(pair.get("unique_name") or "")
        rows.append({"sample_id": f"{name}::{pair.get('query_type')}::{pair.get('caption')}", "dataset": dataset,
                     "query_type": str(pair.get("query_type") or ""), "caption": str(pair.get("caption") or ""),
                     "image_id": image_key(dataset, pair.get("image_path", "")), "file_name": name, "requested": requested,
                     "attributes": shown if pair.get("image_attr_values") else {}})
    return rows


def trace_predictions(rows: Sequence[Mapping[str, Any]], trace: Sequence[Mapping[str, Any]]) -> list[dict[str, Any] | None]:
    """The trace record of each row's query (matched on dataset, query type and caption) as ``{"top", "gt"}``;
    ``None`` for a row whose query was not evaluated.
    """
    by_query = {(str(t.get("dataset", "")), str(t.get("query_type", "")), str(t.get("caption") or "")): t for t in trace}
    found = []
    for row in rows:
        record = by_query.get((row["dataset"], row["query_type"], row["caption"]))
        found.append({"top": list(record["top"]), "gt": list(record["gt"])} if record and record.get("top") and record.get("gt") else None)
    return found


def measurement_predictions(measurements: Sequence[Mapping[str, Any]]) -> list[dict[str, Any] | None]:
    """The ranking of each row's query as ``{"top", "gt"}`` from the retrieval measurements (one per row, in row order):
    ``top_ids`` (nearest first) and ``gt_ids`` (the relevant items in ranking order). ``None`` for a row that is not an
    evaluable query. ``ValueError`` when the evaluable measurements carry no ranking: score with ``trace_depth`` >= 1.
    """
    evaluable = [m for m in measurements if m.get("evaluable")]
    if evaluable and not any(m.get("top_ids") for m in evaluable):
        raise ValueError("gap_analysis.astra_attribute needs the retrieval ranking in the measurements: set the task scoring "
                         "option trace_depth (>= 1), or give options.gap_options.trace")
    return [{"top": list(m["top_ids"]), "gt": list(m["gt_ids"])} if m.get("evaluable") and m.get("top_ids") and m.get("gt_ids")
            else None for m in measurements]


def load_trace(path: str | Path) -> list[dict[str, Any]]:
    """The records of a ``pas_per_query.json``."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
