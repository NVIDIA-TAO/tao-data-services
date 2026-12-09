# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared validation and training rows for exercising both PAS mining entry points."""
from types import SimpleNamespace

import numpy as np
import pytest


def _row(key, color, caption):
    return dict(sample_id=key, file_name=key + ".jpg", dataset="A", query_type="easy", caption=caption,
                image_attr_values=[color], text_attr_values=[color], image_accessory_ids=[], text_accessory_ids=[])


def _encode(rows, root):
    """Both validation captions rank the blue crop first, so the black query fails."""
    vectors = {}
    for row in rows:
        assert len(row) == 2 and ("file_name" in row) != ("text" in row)
        vector = [0, 1] if row.get("file_name") == "p1.jpg" else [1, 0]
        vectors[row["sample_id"]] = np.array(vector, np.float32)
    return vectors


@pytest.fixture
def pas_case():
    vocab = {"attributes": ["top color"], "id_to_value": {"top color": ["__missing__", "black", "blue", "red"]}}
    proxy = [_row("p1", 1, "black"), _row("p2", 2, "blue")]
    pool = [
        _row("t1", 1, "black cotton"), _row("t2", 2, "blue cotton"),
        _row("t3", 1, "black cotton"), _row("t4", 3, "red cotton"),
        dict(_row("excluded", 2, "blue cotton"), seed=True),
        dict(_row("conflict", 2, "wrong caption"), text_attr_values=[3]),
        _row("prior", 1, "black cotton"),
    ]
    return SimpleNamespace(proxy=proxy, pool=pool, vocab=vocab, encode=_encode)
