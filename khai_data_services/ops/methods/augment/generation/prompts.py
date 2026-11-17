# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt templates for the two routes. Fixed text; only the values are filled in per sample.

All wording was chosen on measured runs (2026-11-13, 120 paired requests per setting):

* garment definitions (``VISUAL``): the dataset's meaning of a class, e.g. a "t-shirt" has no collar;
* garment cues (``GARMENT_CUES``): classes every generator drew weakly (jeans came out as plain trousers, boots as
  flat shoes) get explicit visual evidence; jeans keep rate 9/20 -> 19/20 together with realistic outfits;
* person variety (``PERSON``): without it small generators repeat the same few people;
* the negative prompt only matters for generators that use classifier-free guidance.
"""

import random
from typing import Dict

from khai_data_services.ops.methods.augment.generation.vocab import display, norm

VISUAL = {
    "camisole": "camisole (thin spaghetti straps, sleeveless, lightweight)",
    "vest": "sleeveless vest",
    "knee length coat": "long coat reaching the knees",
    "cropped jacket": "short jacket ending at the waist",
    "robe": "long loose robe",
    "jeans": "denim jeans",
    "leggings": "tight leggings",
    "dress": "dress",
    "t shirt": "crew-neck t-shirt with no collar and no buttons",
    "shirt": "collared button-up shirt",
}
GARMENT_CUES = {
    "jeans": "denim jeans with clearly visible denim fabric texture, stitched seams, rivets and front pockets",
    "boots": "boots that clearly cover the ankle (ankle boots or tall boots), not sneakers",
}
NEGATIVE = ("multiple people, crowd, two people, cropped body, cut-off head, cut-off feet, close-up, "
            "text, watermark, cartoon, illustration, flat vector art, silhouette, 3d render, "
            "security camera, CCTV camera, background pedestrians, people in the background")
PERSON = {
    "age": ["young adult in their twenties", "adult in their thirties", "middle-aged",
            "older adult in their sixties"],
    "ethnicity": ["East Asian", "Southeast Asian", "South Asian", "Black", "White", "Hispanic", "Middle Eastern"],
    "gender": ["man", "woman"],
    "build": ["slim", "average", "heavyset", "tall", "short"],
    "hair": ["short dark hair", "long hair", "a ponytail", "curly hair", "grey hair", "short blond hair",
             "a shaved head"],
    "motion": ["walking along the sidewalk", "walking briskly", "strolling slowly", "standing still"],
}
VIEW = {"front view": "facing the camera", "back view": "seen from behind, back to the camera",
        "side view": "seen from the side, in profile"}
KEEP = "Keep the same person, face, hair, pose, body shape, other clothing, shoes and background unchanged."
REAL_SHOE_COLORS = ["black", "white", "brown", "grey"]


def a_or_an(word: str) -> str:
    """'a' or 'an' for the next word."""
    return "an" if word[:1].lower() in "aeiou" else "a"


def phrase(value: str, cues: bool = True) -> str:
    """How a garment value is described to an image model."""
    n = norm(value)
    if cues and n in GARMENT_CUES:
        return GARMENT_CUES[n]
    return VISUAL.get(n, display(value))


def person_description(rng: random.Random) -> str:
    """One random person (not a label, only variety)."""
    p = {k: rng.choice(v) for k, v in PERSON.items()}
    return (f"The pedestrian is {a_or_an(p['build'])} {p['build']} {p['ethnicity']} {p['gender']}, {p['age']}, "
            f"with {p['hair']}, {p['motion']}.")


def generation_prompt(values: Dict[str, str], person: str = "", cues: bool = True) -> str:
    """Text-to-image prompt naming all 7 attributes (rule B)."""
    view = VIEW[norm(values["viewpoint"])]
    top_color = display(values["top outer color"])
    clothes = (f"{a_or_an(top_color)} {top_color} {phrase(values['top outer type'], cues)} "
               f"and {display(values['bottom color'])} {phrase(values['bottom type'], cues)}")
    if norm(values["shoe type"]) == "barefoot":
        clothes += ", and is barefoot"
    else:
        clothes += f", with {display(values['shoe color'])} {phrase(values['shoe type'], cues)}"
    text = (f"CCTV surveillance footage from an elevated camera, a single adult pedestrian, full body visible from "
            f"head to feet, {view}. {person} The person wears {clothes}.")
    return " ".join(text.split())


def edit_prompt(attr: str, requested: Dict[str, str], source: Dict[str, str], cues: bool = True) -> str:
    """One-attribute edit instruction (rule A): only ``attr`` differs between ``source`` and ``requested``."""
    if attr == "bottom type":
        new = f"{display(requested['bottom color'])} {phrase(requested[attr], cues)}"
        return f"Change the person's {display(source[attr])} to {new}. {KEEP}"
    if attr == "top outer type":
        new = f"{display(requested['top outer color'])} {phrase(requested[attr], cues)}"
        return f"Change the person's {display(source[attr])} (the outermost top layer) to {a_or_an(new)} {new}. {KEEP}"
    if attr == "top outer color":
        top = display(source["top outer type"])
        return (f"Change the color of the person's {top} (the outermost top layer, not any shirt underneath) "
                f"to {display(requested[attr])}. {KEEP}")
    if attr == "bottom color":
        return f"Change the color of the person's {display(source['bottom type'])} to {display(requested[attr])}. {KEEP}"
    raise ValueError(f"no edit prompt for {attr!r}")


def fix_shoes(values: Dict[str, str], rng: random.Random) -> None:
    """Barefoot means shoe color 'none'; real shoes need a real color (in place)."""
    if norm(values["shoe type"]) == "barefoot":
        values["shoe color"] = "none"
    elif norm(values["shoe color"]) in ("none", "not visible", "missing"):
        values["shoe color"] = rng.choice(REAL_SHOE_COLORS)
