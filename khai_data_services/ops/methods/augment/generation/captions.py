# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose easy / medium / hard captions in the style of the PAS TAO-FT export.

Difficulty is attribute coverage, not phrasing:

* easy: the target garment and one other garment;
* medium: top, bottom and shoes;
* hard: adds viewpoint and accessories (always a sentence).

About two thirds of easy/medium captions are comma lists and one third are sentences, as in the export. The
target attribute is always mentioned. Each caption comes with ``text_attr_values`` naming exactly the attributes
it mentions (``WILDCARD`` elsewhere). Attributes whose label is ``None`` (not confirmed) are never mentioned.
"""

import random
from typing import Dict, List, Optional, Set, Tuple

from khai_data_services.ops.methods.augment.generation.vocab import WILDCARD, Vocab, display, norm

LIST_SHARE = 0.66
Part = Tuple[str, Set[str]]


def article(phrase: str) -> str:
    """'a red hoodie', 'an orange vest'; plurals ('black pants', 'red glasses') take none."""
    if phrase.endswith("s") and not phrase.endswith("dress"):
        return phrase
    return ("an " if phrase[0] in "aeiou" else "a ") + phrase


def _garment(values: Dict[str, Optional[str]], color_attr: str, type_attr: str) -> Optional[Part]:
    """('red hoodie', {attrs used}) or None when the garment type is unknown or not visible."""
    kind = values.get(type_attr)
    if kind is None or norm(kind) == "not visible":
        return None
    color = values.get(color_attr)
    used = {type_attr}
    words = display(kind)
    if color is not None and norm(color) not in ("not visible", "none"):
        words = f"{display(color)} {words}"
        used.add(color_attr)
    return words, used


def _shoes(values: Dict[str, Optional[str]]) -> Optional[Part]:
    kind = values.get("shoe type")
    if kind is not None and norm(kind) == "barefoot":
        return "barefoot", {"shoe type"}
    return _garment(values, "shoe color", "shoe type")


def _sentence(parts: List[str], rng: random.Random, barefoot: bool) -> str:
    items = [article(p) for p in parts if p != "barefoot"]
    if len(items) > 2:
        body = ", ".join(items[:-1]) + ", and " + items[-1]
    else:
        body = " and ".join(items)
    lead = rng.choice(["A person wearing", "A person in", "Someone wearing"])
    text = f"{lead} {body}" if body else "A person"
    return text + (" who is barefoot" if barefoot else "")


def compose(vocab: Vocab, values: Dict[str, Optional[str]], accessories: List[str], target: str,
            rng: random.Random) -> List[dict]:
    """Three caption records ``{query_type, caption, text_attr_values, text_accessories}`` for one image."""
    top = _garment(values, "top outer color", "top outer type")
    bottom = _garment(values, "bottom color", "bottom type")
    shoes = _shoes(values)
    target_part = next((g for g in (top, bottom, shoes) if g and target in g[1]), None)
    others = [g for g in (top, bottom) if g and g is not target_part]
    tiers = {
        "easy": ([target_part] if target_part else []) + others[: 2 if target_part is None else 1],
        "medium": [g for g in (top, bottom, shoes) if g],
        "hard": [g for g in (top, bottom, shoes) if g],
    }
    out = []
    for tier, parts in tiers.items():
        if target_part and target_part not in parts:
            parts = parts + [target_part]
        used = set().union(*(u for _, u in parts)) if parts else set()
        phrases = [p for p, _ in parts]
        view = values.get("viewpoint") if tier == "hard" else None
        acc = accessories if tier == "hard" else []
        if tier != "hard" and rng.random() < LIST_SHARE:
            rng.shuffle(phrases)
            caption = ", ".join(phrases)
        else:
            caption = _sentence(phrases, rng, "barefoot" in phrases)
            if acc:
                caption += ", carrying " + " and ".join(article(a) for a in acc)
            if view is not None and norm(view) != "not visible":
                v = display(view)
                caption = (f"{v.capitalize()} of {caption[0].lower()}{caption[1:]}"
                           if rng.random() < 0.5 else f"{caption}, {v}")
                used.add("viewpoint")
        text_values = [vocab.value_id(a, values[a]) if a in used else WILDCARD for a in vocab.attrs]
        out.append({"query_type": tier, "caption": caption, "text_attr_values": text_values,
                    "text_accessories": acc})
    return out
