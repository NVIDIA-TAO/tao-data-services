# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PAS inputs of ``gap_analysis.astra_attribute``: the dataset rows, and each query's ranking.

Rows are the standard khai manifest rows (``role``, ``sample_id``, ``file_name``, ``caption``, ``text_attr_values`` and
``image_attr_values`` as attribute ids). The ranking is the retrieval measurements' own ``top_ids`` / ``gt_ids``
(scoring option ``trace_depth``). The dataset's ``attribute_vocab.json`` and ``accessory_vocab.json`` turn the
attribute *ids* into the labels the method works with. "not visible" is a missing value on both sides.
"""
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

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


def pas_rows(rows: Sequence[Mapping[str, Any]], vocabulary: Vocabulary) -> list[dict[str, Any]]:
    """Khai manifest rows in the shape ``astra_attribute`` reads (``khai_row``): ``requested`` and ``attributes`` as
    labels, ``image_id`` the id the ranking names the image by, ``file_name`` the image file and a unique ``sample_id``."""
    return [khai_row(row, vocabulary) for row in rows]


def measurement_predictions(measurements: Sequence[Mapping[str, Any]]) -> list[dict[str, Any] | None]:
    """The ranking of each row's query as ``{"top", "gt"}`` from the retrieval measurements (one per row, in row order):
    ``top_ids`` (nearest first) and ``gt_ids`` (the relevant items in ranking order). ``None`` for a row that is not an
    evaluable query. ``ValueError`` when the evaluable measurements carry no ranking: score with ``trace_depth`` >= 1.
    """
    evaluable = [m for m in measurements if m.get("evaluable")]
    if evaluable and not any(m.get("top_ids") for m in evaluable):
        raise ValueError("gap_analysis.astra_attribute needs the retrieval ranking in the measurements: set the task scoring "
                         "option trace_depth (>= 1)")
    return [{"top": list(m["top_ids"]), "gt": list(m["gt_ids"])} if m.get("evaluable") and m.get("top_ids") and m.get("gt_ids")
            else None for m in measurements]
