# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convert scored detections into pseudo-labels under the data operation's confidence policy."""

from copy import deepcopy

from khai.op.api import binary_mask, encode_rle, missing, predicts_no_target, top_box

from khai_data_services.ops.modules import Module

SCORE_THRESHOLD = "score_threshold"


def threshold(options):
    """The explicit confidence supplied by the pseudo-label operation."""
    if SCORE_THRESHOLD not in (options or {}):
        raise missing(f"options.methods.{Module.AUTO_LABELING}.params.min_confidence")
    return options[SCORE_THRESHOLD]


def box_labels(row, prediction, options):
    minimum = threshold(options)
    labeled = deepcopy(dict(row))
    labeled["annotations"] = [
        {
            "class_id": b["class_id"],
            "box": [float(v) for v in b["box"]],
            "pseudo_label": True,
        }
        for b in prediction["boxes"]
        if b["score"] >= minimum
    ]
    return labeled


def instance_labels(row, prediction, options):
    minimum = threshold(options)
    labeled = deepcopy(dict(row))
    labeled["annotations"] = [
        {
            "class_id": p["class_id"],
            "mask": encode_rle(binary_mask(p["mask"])),
            "pseudo_label": True,
        }
        for p in prediction["instances"]
        if p["score"] >= minimum
    ]
    return labeled


def grounding_labels(row, prediction, options):
    """detection.grounding.v1: the top box becomes the referred region; a no-target prediction labels no target."""
    labeled = deepcopy(dict(row))
    top = top_box(prediction)
    labeled["grounding"]["regions"] = [{"bbox": [float(v) for v in top["box"]], "pseudo_label": True}] if top else []
    return labeled


def referring_labels(row, prediction, options):
    """segmentation.referring.v1: the predicted mask becomes the referred region; a no-target prediction labels
    no target.
    """
    labeled = deepcopy(dict(row))
    mask = prediction.get("mask")
    encoded = mask if mask is None or isinstance(mask, dict) else encode_rle(mask)
    labeled["grounding"]["regions"] = [] if predicts_no_target(prediction) else [{"mask": encoded, "pseudo_label": True}]
    return labeled


LABELERS = {
    "detection.boxes.v1": box_labels,
    "detection.grounding.v1": grounding_labels,
    "segmentation.instance.v1": instance_labels,
    "segmentation.referring.v1": referring_labels,
}
