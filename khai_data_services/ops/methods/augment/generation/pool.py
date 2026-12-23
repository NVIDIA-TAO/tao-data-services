# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The source pool: the real crops rule A edits and rule B copies outfits from, built from a khai manifest.

One record per image (a manifest has one row per caption) that is

* of an identity that is not protected (rule R2: the identities of the evaluation sets),
* readable and at least ``min_height`` pixels tall (smaller crops leave the editor too little to work with).

A row needs ``file_name``, ``identity`` and ``image_attr_values``; ``image_accessory_ids`` is optional.
"""
import collections
import logging
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from khai_data_services.ops.methods.augment.generation.vocab import Vocab

logger = logging.getLogger(__name__)


def build_pool(rows: Iterable[Mapping[str, Any]], images: str | Path, vocab: Vocab, protected: Iterable[str] = (),
               min_height: int = 120) -> list[dict[str, Any]]:
    """Pool records ``{image, dataset, person_key, size, image_attributes, image_accessories, image_accessory_ids}``."""
    from PIL import Image  # noqa: PLC0415 -- Pillow is only needed when an image is decoded

    protected, root = set(protected), Path(images)
    seen, pool, skipped = set(), [], collections.Counter()
    for row in rows:
        name = row.get("file_name")
        if not name or name in seen or "image_attr_values" not in row:
            continue
        seen.add(name)
        if row.get("identity") in protected:
            skipped["protected identity"] += 1
            continue
        path = (root / name).resolve()
        try:
            with Image.open(path) as image:
                width, height = image.size
        except OSError:
            skipped["unreadable"] += 1
            continue
        if height < min_height:
            skipped[f"shorter than {min_height}px"] += 1
            continue
        accessory_ids = list(row.get("image_accessory_ids") or [])
        pool.append({
            "image": str(path), "dataset": row.get("dataset") or "", "person_key": row.get("identity"),
            "size": [width, height], "image_attributes": vocab.decode(row["image_attr_values"]),
            "image_accessories": [a for a in (vocab.accessory_name(i) for i in accessory_ids) if a],
            "image_accessory_ids": accessory_ids,
        })
    logger.info("%d images -> %d in the pool; skipped %s", len(seen), len(pool), dict(skipped))
    return pool
