# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The 7-attribute vocabulary, read from the dataset's ``attribute_vocab.json`` (``options.gap_options.vocab_dir``).

The dataset's vocabulary is the single source of truth: attribute order, value spellings and ids are never hard-coded here, so
generated data always uses the same ids as the dataset it is mixed into (the data loader also checks this by
comparing the vocabulary files' digests).
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

MISSING = 0      # '__missing__': unknown / not confirmed
WILDCARD = -1    # text side: attribute not mentioned in the caption


def norm(value) -> Optional[str]:
    """Canonical form for comparing values from different sources: 'T-Shirt' == 't shirt'."""
    if value is None:
        return None
    return " ".join(str(value).lower().replace("-", " ").replace("_", " ").split())


# How a value reads in a caption or prompt (the vocabulary spells some with spaces).
_DISPLAY = {"knee length coat": "knee-length coat", "t shirt": "t-shirt", "flip flops": "flip-flops",
            "high heels": "high heels", "front view": "front view", "back view": "back view",
            "side view": "side view"}


def display(value) -> str:
    """'knee length coat' -> 'knee-length coat'; other values unchanged (normalized)."""
    n = norm(value)
    return _DISPLAY.get(n, n)


class Vocab:
    """Attribute order and value ids of one export (``attribute_vocab.json`` + ``accessory_vocab.json``)."""

    def __init__(self, attribute_vocab: dict, accessory_vocab: Optional[dict] = None,
                 attribute_path: Optional[Path] = None, accessory_path: Optional[Path] = None):
        self.raw = attribute_vocab
        self.accessory_raw = accessory_vocab
        self.attribute_path, self.accessory_path = attribute_path, accessory_path
        self.attrs: List[str] = list(attribute_vocab["attributes"])
        self.values: Dict[str, List[str]] = {a: list(attribute_vocab["id_to_value"][a]) for a in self.attrs}
        self._ids = {a: {norm(v): i for i, v in enumerate(vals)} for a, vals in self.values.items()}

    @classmethod
    def from_dir(cls, meta_dir) -> "Vocab":
        """Load from a folder holding ``attribute_vocab.json`` (and optionally ``accessory_vocab.json``)."""
        meta_dir = Path(meta_dir)
        attr_path = meta_dir / "attribute_vocab.json"
        acc_path = meta_dir / "accessory_vocab.json"
        with open(attr_path, encoding="utf-8") as f:
            attribute_vocab = json.load(f)
        accessory_vocab = None
        if acc_path.is_file():
            with open(acc_path, encoding="utf-8") as f:
                accessory_vocab = json.load(f)
        return cls(attribute_vocab, accessory_vocab, attr_path, acc_path if accessory_vocab else None)

    def value_id(self, attr: str, value) -> Optional[int]:
        """Id of ``value`` for ``attr``, or None if it is not in the vocabulary."""
        return self._ids[attr].get(norm(value))

    def canonical(self, attr: str, value) -> Optional[str]:
        """The vocabulary's own spelling of ``value`` ('T-Shirt' -> 't-shirt'), or None."""
        i = self.value_id(attr, value)
        return None if i is None else self.values[attr][i]

    def value(self, attr: str, value_id: int) -> str:
        """Value for an id."""
        return self.values[attr][value_id]

    def encode(self, values: Dict[str, Optional[str]], wildcard: int = MISSING) -> List[int]:
        """Id vector in attribute order; attributes that are absent (None) get ``wildcard``."""
        out = []
        for attr in self.attrs:
            v = values.get(attr)
            if v is None:
                out.append(wildcard)
                continue
            i = self.value_id(attr, v)
            if i is None:
                raise ValueError(f"{attr}: {v!r} is not in the attribute vocabulary")
            out.append(i)
        return out

    def decode(self, ids: List[int]) -> Dict[str, str]:
        """Values for an id vector (image side)."""
        return {a: self.values[a][i] for a, i in zip(self.attrs, ids)}

    def accessory_name(self, accessory_id: int) -> Optional[str]:
        """Accessory phrase for an id, if the accessory vocabulary is loaded."""
        if not self.accessory_raw:
            return None
        id_to_value = self.accessory_raw.get("id_to_value")
        if isinstance(id_to_value, dict):
            return id_to_value.get(str(accessory_id))
        if isinstance(id_to_value, list) and 0 <= accessory_id < len(id_to_value):
            return id_to_value[accessory_id]
        return None
