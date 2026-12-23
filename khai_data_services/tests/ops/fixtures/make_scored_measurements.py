# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate ``scored_measurements.json`` — the measurements each ops test feeds its task's gap analyzer.

Recorded once against the khai.op task scorers at tao-khai 2700aa84 (branch ``int/after-release``). The
scorers now live in tao-pytorch (``khai_pytorch.scoring``, registered through the model plug-in), and
``tasks.get(...)`` resolves them from ``plugins.registries().scorers`` — this script needs an environment
with the model stack installed (e.g. the combined ``venv-khai``); in a data-only image ``task.scorer``
fails ``UnsupportedOperation``:

    python tests/ops/fixtures/make_scored_measurements.py

Every case rebuilds the exact rows and predictions its test builds (duplicated on purpose): ``support.scored``
asserts the recorded inputs still equal the test's, so an input edit fails loudly until this script reruns.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

OPS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(OPS))
sys.path.insert(0, str(OPS / "unit" / "gap_analysis"))

from khai.op import tasks
from khai.op.components import ScoringContext
from khai.op.datasets import dataset_index
from khai.op.jobs.jobs import JobArtifacts
from khai.op.tasks.codecs import encode_rle
from support import REFERRING, REGION, jsonable, mgd_datasets, resolved
from test_astra_native import khai_rows

RESOLVED = resolved()                       # the decision values a host puts into every Job
SCORED = ScoringContext(resolved=RESOLVED)  # scoring under the Job's protocol, like the tests' SCORED
CASES = {}


def record(case, rows, predictions, measurements, task_options=None):
    """``measurements`` as the scorers produced them plus the inputs they were produced from (asserted on load)."""
    CASES[case] = {"inputs": [jsonable(rows), jsonable(predictions), task_options],
                   "measurements": jsonable(measurements)}


def score_all(profile, rows, predictions, task_options=None):
    """The ``analyze`` helper's scoring call: the profile options under the Job's resolved values."""
    return tasks.get(profile).score_all(rows, predictions, ScoringContext(options=task_options, resolved=RESOLVED))


def gaps_cases():
    # test_gap_analyzers.SegmentationTests::test_semantic_reports_confusion_missed_and_spurious_classes
    target = np.zeros((4, 4), int)
    target[:, 2:] = 1
    predicted = target.copy()
    predicted[:, 2:] = 2
    predicted[0, 0] = 3
    row = {"sample_id": "a", "file_name": "x", "target": target.tolist()}
    options = {"class_ids": [0, 1, 2, 3]}
    record("gaps.semantic", [row], [{"mask": predicted}], score_all("segmentation.semantic.v1", [row], [{"mask": predicted}], options), options)
    record("gaps.semantic_quiet", [row], [{"mask": target}], score_all("segmentation.semantic.v1", [row], [{"mask": target}], options), options)

    # test_instance_separates_class_confusion_from_background_and_slices_by_size
    small, other = np.zeros((40, 40), bool), np.zeros((40, 40), bool)
    small[:4, :4], other[30:, 30:] = True, True
    row = {"image_id": 1, "file_name": "x", "annotations": [{"class_id": 1, "mask": encode_rle(small)}]}
    prediction = {"instances": [{"class_id": 2, "score": .9, "mask": small}, {"class_id": 1, "score": .8, "mask": other}]}
    record("gaps.instance", [row], [prediction], score_all("segmentation.instance.v1", [row], [prediction]))

    # test_panoptic_slices_by_segment_type
    tmap = np.array([[1, 1, 2, 2], [1, 1, 2, 2]])
    target = {"map": tmap.tolist(), "segments": [{"id": 1, "class_id": 1, "isthing": True}, {"id": 2, "class_id": 2, "isthing": False}]}
    predicted = {"map": np.ones_like(tmap), "segments": [{"id": 1, "class_id": 1, "isthing": True}]}
    record("gaps.panoptic", [{"image_id": 1, "file_name": "x", "target": target}], [predicted],
           score_all("segmentation.panoptic.v1", [{"image_id": 1, "file_name": "x", "target": target}], [predicted]))

    # test_referring_slices_by_presence_and_expression_length
    region = {"mask": {"size": [2, 2], "counts": [1, 3]}}
    rows = [{"image_id": 1, "file_name": "x", "grounding": {"expression_id": i, "sent_id": 0, "expression": text, "regions": regions}}
            for i, (text, regions) in enumerate([("car", [region]), ("the red car parked on the left side of the road", []),
                                                 ("small dog", [region])])]
    masks = [np.array([[True, False], [False, False]]), np.ones((2, 2), bool), None]
    predictions = [{"mask": masks[0]}, {"mask": masks[1]}, {"mask": None, "no_target": True}]
    record("gaps.referring", rows, predictions, score_all("segmentation.referring.v1", rows, predictions))

    # test_boxes_report_missed_confused_background_and_loose_boxes_by_size (localization_iou is an analyzer option)
    row = {"image_id": 1, "file_name": "x", "annotations": [
        {"class_id": 1, "box": [0, 0, 10, 10]}, {"class_id": 2, "box": [100, 100, 300, 300]}, {"class_id": 3, "box": [400, 0, 460, 60]}]}
    boxes = [{"class_id": 2, "box": [0, 0, 10, 10], "score": .9},
             {"class_id": 2, "box": [100, 100, 280, 280], "score": .8},
             {"class_id": 3, "box": [400, 0, 445, 60], "score": .7},
             {"class_id": 1, "box": [600, 600, 650, 650], "score": .6}]
    record("gaps.boxes", [row], [{"boxes": boxes}], score_all("detection.boxes.v1", [row], [{"boxes": boxes}]))

    # test_grounding_slices_by_expression_length
    row = {"image_id": 1, "file_name": "x", "grounding": {"expression_id": 0, "expression": "the man holding a blue umbrella",
                                                          "regions": [{"bbox": [0, 0, 10, 10]}]}}
    record("gaps.grounding", [row], [{"boxes": [{"box": [20, 20, 30, 30], "score": .9}]}],
           score_all("detection.grounding.v1", [row], [{"boxes": [{"box": [20, 20, 30, 30], "score": .9}]}]))

    # test_metric_and_relative_depth_report_errors_by_range
    target = np.full((4, 4), 10.0)
    row = {"image_id": 1, "file_name": "x", "target": target.tolist(), "scene": "street"}
    record("gaps.depth_metric", [row], [{"depth": target * 1.5}], score_all("depth.metric.v1", [row], [{"depth": target * 1.5}]))
    record("gaps.depth_relative", [row], [{"depth": np.ones((4, 4))}], score_all("depth.relative.v1", [row], [{"depth": np.ones((4, 4))}]))

    # test_stereo_reports_end_point_error_outliers_and_disparity_range
    target = np.full((4, 4), 80.0)
    predicted = target + 2.0
    predicted[0, 0] = 120.0
    row = {"image_id": 1, "file_name": "x", "right_file_name": "y", "target": target.tolist()}
    record("gaps.stereo", [row], [{"disparity": predicted}], score_all("depth.stereo.v1", [row], [{"disparity": predicted}]))
    record("gaps.stereo_quiet", [row], [{"disparity": target + .5}], score_all("depth.stereo.v1", [row], [{"disparity": target + .5}]))

    # test_misses_name_the_identity_they_are_confused_with
    rows = [{"sample_id": s, "file_name": "x", "identity": identity} for s, identity in
            (("a1", "cat"), ("a2", "cat"), ("b1", "dog"), ("b2", "dog"))]
    predictions = [{"embedding": e} for e in ([1, 0], [.8, -.6], [.9, .1], [.85, .2])]
    record("gaps.retrieval", rows, predictions, score_all("embedding.retrieval.v1", rows, predictions))


def tasks_cases():
    # test_tasks::test_semantic_scores_present_classes_and_aggregates_over_the_dataset (score per row, no resolved)
    rng = np.random.default_rng(1)
    semantic = tasks.get("segmentation.semantic.v1")
    options = {"class_ids": [0, 1, 2], "ignore_index": 255}
    rows, predictions = [], []
    for i in range(3):
        target = rng.integers(0, 3, (6, 7))
        target[0, 0] = 255
        predicted = np.where(rng.random((6, 7)) < .7, target, rng.integers(0, 3, (6, 7)))
        rows.append({"sample_id": f"s{i}", "file_name": "x", "target": target.tolist()})
        predictions.append({"mask": predicted})
    record("tasks.semantic", rows, predictions,
           [semantic.score(row, prediction, ScoringContext(options=options)) for row, prediction in zip(rows, predictions)], options)

    # test_instance_masks_use_coco_matching_with_crowds_ignored
    instance = tasks.get("segmentation.instance.v1")
    a, b, crowd = np.zeros((10, 10), bool), np.zeros((10, 10), bool), np.zeros((10, 10), bool)
    a[0:4, 0:4], b[6:10, 6:10], crowd[0:4, 6:10] = True, True, True
    row = {"image_id": 1, "file_name": "x", "annotations": [{"class_id": 1, "mask": encode_rle(a)}, {"class_id": 1, "mask": encode_rle(b)},
                                                            {"class_id": 1, "mask": encode_rle(crowd), "iscrowd": True}]}
    near_a = a.copy()
    near_a[4, 0:4] = True
    prediction = {"instances": [{"class_id": 1, "score": .9, "mask": near_a}, {"class_id": 1, "score": .8, "mask": crowd},
                                {"class_id": 2, "score": .7, "mask": b}]}
    record("tasks.instance", [row], [prediction], [instance.score(row, prediction, SCORED)])

    # test_grounding_accuracy_presence_and_gap_kinds
    grounding = tasks.get("detection.grounding.v1")
    rows = [{"image_id": 1, "file_name": "x", "grounding": {"expression_id": 0, "expression": "the car", "regions": [{"bbox": [0, 0, 10, 10]}]}},
            {"image_id": 2, "file_name": "x", "grounding": {"expression_id": 0, "expression": "a dog", "regions": []}},
            {"image_id": 3, "file_name": "x", "grounding": {"expression_id": 0, "expression": "the bus", "regions": [{"bbox": [0, 0, 10, 10]}]}}]
    predictions = [{"boxes": [{"box": [1, 1, 10, 10], "score": .9}], "no_target": False},
                   {"boxes": [{"box": [0, 0, 5, 5], "score": .8}], "no_target": False},
                   {"boxes": [{"box": [20, 20, 30, 30], "score": .9}], "no_target": False}]
    record("tasks.grounding", rows, predictions, grounding.score_all(rows, predictions, SCORED))

    # test_metric_depth_uses_the_standard_errors (setUp's rng(3) target and predicted)
    rng = np.random.default_rng(3)
    target = rng.uniform(1, 30, (8, 9))
    predicted = target * rng.uniform(.8, 1.25, (8, 9))
    row = {"image_id": 1, "file_name": "x", "target": target.tolist(), "scene": "street"}
    record("tasks.depth_metric", [row], [{"depth": predicted}], [tasks.get("depth.metric.v1").score(row, {"depth": predicted})])

    # test_retrieval_ranks_the_whole_gallery_per_query
    rng = np.random.default_rng(5)
    retrieval = tasks.get("embedding.retrieval.v1")
    rows = [{"sample_id": f"s{i}", "file_name": "x", "identity": i % 3} for i in range(9)]
    rows.append({"sample_id": "g", "file_name": "x", "identity": 9, "role": "gallery"})
    embeddings = [rng.normal(size=4) + (row["identity"] if row["identity"] < 3 else 0) for row in rows]
    predictions = [{"embedding": e} for e in embeddings]
    record("tasks.retrieval", rows, predictions, retrieval.score_all(rows, predictions, SCORED))


def astra_cases():
    # test_astra_native: the retrieval measurements the astra gap analysis ranks by
    retrieval = tasks.get("embedding.retrieval.v1")
    rows = khai_rows()
    predictions = [{"embedding": r["embedding"]} for r in rows]
    record("astra.trace3", rows, predictions,
           retrieval.score_all(rows, predictions,
                               ScoringContext(options=retrieval.options({"trace_depth": 3}), resolved=resolved())),
           {"trace_depth": 3})
    record("astra.default", rows, predictions, retrieval.score_all(rows, predictions, ScoringContext(resolved=resolved())))


def flows_cases():
    # test_flows.saved_measurements: the proxy dataset's rows scored with its two fixture predictions
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        artifacts = JobArtifacts(root / "inputs", root / "outputs")
        datasets = mgd_datasets(artifacts, root / "data")
        rows = list(dataset_index(artifacts, datasets["proxy"])[1].values())
    exact = np.array([[False, True], [True, True]])
    predictions = [{"no_target": True}, {"mask": exact}]
    record("flows.proxy", rows, predictions, REFERRING.score_all(rows, predictions))


def support_cases():
    # support.referring_request's five expressions
    pixel = np.zeros((2, 2), dtype=bool)
    pixel[1, 0] = True
    exact = np.ones((2, 2), dtype=bool)
    exact[0, 0] = False
    cases = [([], {"no_target": True}), ([], {"mask": pixel}), ([REGION], {"no_target": True}),
             ([REGION], {"mask": pixel}), ([REGION], {"mask": exact})]
    rows = [{"image_id": 10, "file_name": "0.jpg",
             "grounding": {"expression_id": index, "sent_id": 0, "expression": f"object {index}", "regions": regions}}
            for index, (regions, _) in enumerate(cases)]
    predictions = [prediction for _, prediction in cases]
    record("support.referring", rows, predictions, [REFERRING.score(row, prediction) for row, prediction in zip(rows, predictions)])


def main():
    gaps_cases()
    tasks_cases()
    astra_cases()
    flows_cases()
    support_cases()
    output = Path(__file__).with_name("scored_measurements.json")
    output.write_text(json.dumps(CASES, indent=1) + "\n")
    print(f"wrote {len(CASES)} cases -> {output}")


if __name__ == "__main__":
    main()
