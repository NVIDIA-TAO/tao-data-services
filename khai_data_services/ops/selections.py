# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Accumulated training selections: each DEFT iteration trains on every pool sample mined so far.

The mine step excludes what earlier iterations trained on, so each iteration's selection is new pool rows only. The
accumulate Job (component ``select.accumulated``, a packless ``mine`` Job: the two training manifests are staged, the
joined one is published) joins the previous iteration's accumulated selection and this iteration's: the sample ids
and the training manifest rows in order, earlier iterations first. The result is a khai ``Selection`` of the same
pool, so the train Job checks it like a mined one (every row an unchanged pool annotation).
"""
from copy import deepcopy
from typing import Any

from khai.core.cv.api import ComponentDescriptor
from khai.core.cv.api import Selection
from khai.core.cv.api import json_schema
from khai.core.cv.api import COMPONENT_VERSION, ArtifactSchema
from khai.op.api import SCHEMA_VERSION

from khai_data_services.contracts import ENHANCER

ACCUMULATE_COMPONENT = "select.accumulated"
MANIFEST_NAME = "training-samples.jsonl"


def accumulate_schemas() -> tuple[dict[str, Any], dict[str, Any]]:
    """``(request, result)`` JSON Schemas: this iteration's selection and the previous accumulated one (absent or
    null in the first iteration) in; a khai ``Selection`` out.
    """
    selection = json_schema(Selection)
    request = {
        "type": "object",
        "required": ["schema_version", "selection"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "previous": {"anyOf": [deepcopy(selection), {"type": "null"}]},
            "selection": deepcopy(selection),
        },
    }
    return request, selection


class AccumulatedSelection:
    """Joins the previous accumulated selection and this iteration's mined selection."""

    descriptor = ComponentDescriptor(
        id=ACCUMULATE_COMPONENT, version=COMPONENT_VERSION, kind=ENHANCER,
        description="Every pool sample mined so far: the earlier iterations' selections and this one's.")

    def invoke_with_context(self, request: dict[str, Any], context: Any) -> dict[str, Any]:
        """The joined selection. ``ValueError`` when the two selections name different pools or share a sample (the
        mine step excludes what was trained, so they never should).
        """
        current, previous = request["selection"], request.get("previous")
        if previous is None or not previous["count"]:
            return {**current, "provenance": {**current["provenance"], "iterations": 1}}
        if previous["pool"] != current["pool"]:
            raise ValueError("Accumulated selections must come from one mining pool")
        ids = list(previous["sample_ids"]) + list(current["sample_ids"])
        if len(set(ids)) != len(ids):
            raise ValueError("This iteration's selection repeats a sample already selected")
        manifest = context.workspace / MANIFEST_NAME
        with manifest.open("w") as output:
            for part in (previous, current):
                text = context.artifacts.path(part["training_manifest"]).read_text()
                output.write(text if not text or text.endswith("\n") else text + "\n")
        return {
            "schema_version": current["schema_version"],
            "count": len(ids),
            "sample_ids": ids,
            "pool": current["pool"],
            "training_manifest": context.artifacts.put_file(manifest, ArtifactSchema.TRAINING_SAMPLES),
            "provenance": {**current["provenance"],
                           "iterations": previous["provenance"].get("iterations", 1) + 1,
                           "previous_count": previous["count"]},
        }


__all__ = ["ACCUMULATE_COMPONENT", "AccumulatedSelection", "accumulate_schemas"]
