# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inverted index of the scalar and accessory labels on original PAS training pairs."""

from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from numbers import Integral

import numpy as np


UNKNOWN_LABELS = {"__missing__", "not visible", "unknown"}


def integer(value, field: str) -> int:
    """Require an integer annotation or ID, without silently truncating floats."""
    if type(value) is int:
        return value
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    return int(value)


class PasPoolIndex:
    """Index each pair once; multiple training pairs may share the same caption embedding.

    Rows carry an integer `idx`, a `caption_id` indexing the supplied caption matrix,
    and the original PAS image/text attribute and accessory vectors. If the matrix has
    one embedding per input row in input order, `caption_id` can be omitted. An
    explicit `seed` flag or an ID in `excluded_ids` excludes a pair before search.
    """

    def __init__(self, rows: Iterable[Mapping], vocab: Mapping, *, excluded_ids=()):
        self.vocab = vocab
        names = vocab["attributes"]
        if not names or len(set(names)) != len(names):
            raise ValueError("PAS requires distinct attribute vocabulary columns")
        vocab_sizes = [len(vocab["id_to_value"][name]) for name in names]
        width = len(names)
        dtype = [
            ("pair", "i8"), ("caption", "i8"), ("image", "i4", (width,)),
            ("text", "i4", (width,)), ("valid", "?"), ("seed", "?"),
        ]
        accessories = defaultdict(lambda: array("q"))
        conflicts = Counter()

        def records():
            for pos, row in enumerate(rows):
                if row.get("source_split", "train") not in {"train", "mining_pool"}:
                    raise ValueError("PAS pool accepts training rows only")
                pair_id = integer(row["idx"], "idx")
                caption_id = integer(row.get("caption_id", pos), "caption_id")
                if min(pair_id, caption_id) < 0:
                    raise ValueError("Pair and caption IDs must be nonnegative")
                seed = row.get("seed", False)
                if not isinstance(seed, (bool, Integral)) or seed not in (0, 1):
                    raise ValueError(f"Pair {pair_id} has an invalid seed flag")
                image, text = row["image_attr_values"], row["text_attr_values"]
                if len(image) != width or len(text) != width:
                    raise ValueError(f"Pair {pair_id} has an inconsistent PAS metadata width")
                # These values go into integer arrays. Check values before casting so
                # unsupported vocabulary versions and malformed annotations fail closed.
                for actual, wanted, size in zip(image, text, vocab_sizes):
                    if not (-1 <= integer(actual, "image_attr_values") < size and
                            -1 <= integer(wanted, "text_attr_values") < size):
                        raise ValueError(f"Pair {pair_id} has an out-of-vocabulary scalar ID")
                image_acc = set(row["image_accessory_ids"])
                text_acc = set(row["text_accessory_ids"])
                if any(integer(a, "accessory ID") < 0 for a in image_acc | text_acc):
                    raise ValueError(f"Pair {pair_id} has a negative accessory ID")
                scalar_ok = all(wanted < 0 or wanted == actual for actual, wanted in zip(image, text))
                accessory_ok = text_acc <= image_acc
                conflicts["paired_scalar_conflicts"] += not scalar_ok
                conflicts["paired_accessory_conflicts"] += not accessory_ok
                for accessory in image_acc:
                    accessories[accessory].append(pos)
                yield (pair_id, caption_id, image, text, scalar_ok and accessory_ok, bool(seed))

        table = np.fromiter(records(), dtype=np.dtype(dtype))
        self.pair_ids = table["pair"].copy()
        self.caption_ids = table["caption"].copy()
        if len(np.unique(self.pair_ids)) != len(self.pair_ids):
            raise ValueError("Training pair IDs must be unique")
        self.eligible = table["valid"] & ~table["seed"]
        prior = np.fromiter((integer(i, "excluded pair ID") for i in excluded_ids), dtype=np.int64)
        if len(prior):
            if len(np.unique(prior)) != len(prior) or not np.isin(prior, self.pair_ids).all():
                raise ValueError("Excluded IDs must be distinct original training pair IDs")
            self.eligible &= ~np.isin(self.pair_ids, prior)
        self.summary = dict(original_pairs=len(table), paired_consistent_pairs=int(table["valid"].sum()), **conflicts)
        self._columns = {}
        for side in ("image", "text"):
            for column, size in enumerate(vocab_sizes):
                values = np.ascontiguousarray(table[side][:, column])
                for value in range(size):
                    self._columns[side, column, value] = np.flatnonzero(self.eligible & (values == value))
        self._accessories = {key: np.asarray(items, dtype=np.int64) for key, items in accessories.items()}
        self._empty = np.empty(0, dtype=np.int64)

    def find(self, required, accessory_ids, focal: int, target: int):
        """Return row offsets meeting all image requirements and the caption's explicit focal value."""
        # The archived index only posts specified caption values. Even in an
        # as-recorded replay, a missing focal target has no eligible contrast.
        if target < 0:
            return self._empty
        terms = [self._columns["text", focal, target], self._columns["image", focal, target]]
        for column, value in enumerate(required):
            if column != focal and value >= 0:
                terms.append(self._columns.get(("image", column, value), self._empty))
        terms.extend(self._accessories.get(accessory, self._empty) for accessory in accessory_ids)
        terms.sort(key=len)
        matches = terms[0]
        for term in terms[1:]:
            if not len(matches):
                break
            matches = np.intersect1d(matches, term, assume_unique=True)
        return matches
