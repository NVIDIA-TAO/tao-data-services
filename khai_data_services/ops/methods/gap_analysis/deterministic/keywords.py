# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keyword attribute groups of a caption (ported from the PAS DEFT ``analyze_clip_inference_gaps``): colors, clothing,
shoes, accessories, hair/head, body/view/action and pattern/logo. Pure functions, no I/O."""
import re

COLOR_ALIASES = {
    "black": "black", "white": "white", "gray": "gray", "grey": "gray", "red": "red", "maroon": "red", "blue": "blue",
    "navy": "blue", "cyan": "blue", "teal": "blue", "green": "green", "olive": "green", "yellow": "yellow",
    "brown": "brown", "purple": "purple", "pink": "pink", "orange": "orange", "beige": "beige/tan", "tan": "beige/tan",
    "khaki": "beige/tan", "blond": "blonde", "blonde": "blonde",
}
CONCEPT_TOKENS = {
    "Top clothing": {"shirt", "shirts", "tshirt", "tee", "top", "jacket", "coat", "hoodie", "sweater", "blouse", "tank",
                     "vest", "suit", "jersey", "uniform", "dress", "polo", "cardigan"},
    "Bottom clothing": {"pants", "trousers", "jeans", "shorts", "skirt", "leggings", "slacks"},
    "Shoe terms": {"shoe", "shoes", "sneaker", "sneakers", "boot", "boots", "sandal", "sandals", "footwear"},
    "Accessories": {"bag", "backpack", "purse", "handbag", "glasses", "sunglasses", "hat", "cap", "helmet", "mask",
                    "umbrella", "phone", "watch", "headphones", "headset", "scarf", "tie", "belt", "bracelet",
                    "wristband", "necklace"},
    "Hair/head": {"hair", "bald", "ponytail", "head"},
    "Body/view/action": {"person", "man", "woman", "male", "female", "boy", "girl", "child", "walking", "standing",
                         "sitting", "front", "back", "side", "profile", "facing", "tall", "short", "thin", "slim", "heavy"},
    "Pattern/logo": {"stripe", "stripes", "striped", "logo", "pattern", "patterned", "plain", "floral", "printed", "print",
                     "checkered", "plaid"},
}
COLOR_GROUP = "Color terms"
CONCEPT_ORDER = [COLOR_GROUP, "Top clothing", "Bottom clothing", "Shoe terms", "Accessories", "Hair/head",
                 "Body/view/action", "Pattern/logo"]


def tokens(text) -> list[str]:
    """Lowercase alphanumeric tokens of ``text`` (``t-shirt`` and ``t shirt`` are one token)."""
    cleaned = str(text or "").lower().replace("t-shirt", "tshirt").replace("t shirt", "tshirt")
    return re.findall(r"[a-z0-9]+", cleaned)


def normalize(text) -> str:
    """``text`` as single-spaced tokens: the identity of a caption."""
    return " ".join(tokens(text))


def attributes(text) -> list[str]:
    """The attribute groups ``text`` mentions, in ``CONCEPT_ORDER`` (a caption may belong to several)."""
    found = set(tokens(text))
    groups = [COLOR_GROUP] if any(token in COLOR_ALIASES for token in found) else []
    return groups + [name for name in CONCEPT_ORDER[1:] if found & CONCEPT_TOKENS[name]]
