# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task scoring checked against each task's gap analyzer (the data gear's ``khai_data_services.ops.tasks``).

These are the analyzer-facing halves of the runtime's task tests: the measurements the shared evaluation
produces and the failures and slices the task's analyzer reports for them.
"""
import unittest

import numpy as np
from khai_data_services.ops.components.gap_analyzer import Evidence, Sample
from khai_data_services.ops.tasks.depth.metric.gap_analyzer import depth_range
from khai_data_services.ops.tasks.depth.stereo.gap_analyzer import disparity_range
from khai_data_services.ops.tasks.segmentation.referring.gap_analyzer import expression_length
from khai.op import tasks
from khai.op.components import ScoringContext
from khai.op.tasks.common import encode_rle
from support import ProbePack, resolved

RESOLVED = resolved()                                   # the decision values a host puts into every Job
SCORED = ScoringContext(resolved=RESOLVED)              # scoring under the Job's protocol (COCO), profile options


def analyzer(profile, config=None):
    """The task's registered analyzer, attached to a bare pack of that task."""
    pack = ProbePack({"id": "probe", "tasks": [profile]}, ".", config or {})
    pack.resolved = RESOLVED
    return pack.gap_analyzer


class SegmentationTests(unittest.TestCase):
    def test_semantic_scores_present_classes_and_aggregates_over_the_dataset(self):
        rng = np.random.default_rng(1)
        semantic = tasks.get("segmentation.semantic.v1")
        options = {"class_ids": [0, 1, 2], "ignore_index": 255}
        rows, predictions, measurements = [], [], []
        for i in range(3):
            target = rng.integers(0, 3, (6, 7))
            target[0, 0] = 255
            predicted = np.where(rng.random((6, 7)) < .7, target, rng.integers(0, 3, (6, 7)))
            rows.append({"sample_id": f"s{i}", "file_name": "x", "target": target.tolist()})
            predictions.append({"mask": predicted})
            measurements.append(semantic.score(rows[-1], predictions[-1], ScoringContext(options=options)))
            valid = target != 255
            unions = [((target == c) | (predicted == c))[valid].sum() for c in range(3)]
            ious = [((target == c) & (predicted == c))[valid].sum() / u for c, u in enumerate(unions) if u]
            self.assertAlmostEqual(measurements[-1]["mean_iou"], np.mean(ious))
            self.assertAlmostEqual(measurements[-1]["pixel_accuracy"], (target == predicted)[valid].mean())
        totals = {c: [0, 0] for c in "012"}
        for m in measurements:
            for label, c in m["class_counts"].items():
                totals[label][0] += c["intersection"]
                totals[label][1] += c["union"]
        self.assertAlmostEqual(semantic.metrics(measurements, ScoringContext(options=options))["miou"], np.mean([i / u for i, u in totals.values()]))
        report = analyzer("segmentation.semantic.v1").analyze(Evidence(rows, measurements, predictions))
        self.assertEqual(report["samples"][0]["slices"]["class"], [0, 1, 2])

    def test_instance_masks_use_coco_matching_with_crowds_ignored(self):
        instance = tasks.get("segmentation.instance.v1")
        a, b, crowd = np.zeros((10, 10), bool), np.zeros((10, 10), bool), np.zeros((10, 10), bool)
        a[0:4, 0:4], b[6:10, 6:10], crowd[0:4, 6:10] = True, True, True
        row = {"image_id": 1, "file_name": "x", "annotations": [{"class_id": 1, "mask": encode_rle(a)}, {"class_id": 1, "mask": encode_rle(b)},
                                                                {"class_id": 1, "mask": encode_rle(crowd), "iscrowd": True}]}
        near_a = a.copy()
        near_a[4, 0:4] = True  # IoU 16/20 = 0.8
        prediction = {"instances": [{"class_id": 1, "score": .9, "mask": near_a}, {"class_id": 1, "score": .8, "mask": crowd},
                                    {"class_id": 2, "score": .7, "mask": b}]}
        m = instance.score(row, prediction, SCORED)
        self.assertEqual([p["outcomes"][0] for p in m["predictions"]], [1, -1, 0])  # Match, crowd-ignored, wrong class.
        self.assertEqual(m["num_targets"], 2)
        metrics = instance.metrics([m], SCORED)
        self.assertAlmostEqual(metrics["mask_map_50"], 0.5, places=2)  # One of two class-1 objects found at precision 1.
        observed = dict((kind, severity) for kind, severity, _ in analyzer("segmentation.instance.v1").observations(Sample(row, m, prediction), {"score_threshold": .3, "localization_iou": .75}))
        # The class-2 mask lies on a class-1 object: a class confusion, not a background false positive.
        self.assertEqual((observed["instance.missed"], observed["instance.class_confusion"], observed["instance.false_positive"]),
                         (0.5, 0.5, 0.0))
        labeled = instance.to_label(row, prediction, {"score_threshold": .75})
        self.assertEqual([a["class_id"] for a in labeled["annotations"]], [1, 1])


class DetectionTests(unittest.TestCase):
    def test_grounding_accuracy_presence_and_gap_kinds(self):
        grounding = tasks.get("detection.grounding.v1")
        rows = [{"image_id": 1, "file_name": "x", "grounding": {"expression_id": 0, "expression": "the car", "regions": [{"bbox": [0, 0, 10, 10]}]}},
                {"image_id": 2, "file_name": "x", "grounding": {"expression_id": 0, "expression": "a dog", "regions": []}},
                {"image_id": 3, "file_name": "x", "grounding": {"expression_id": 0, "expression": "the bus", "regions": [{"bbox": [0, 0, 10, 10]}]}}]
        predictions = [{"boxes": [{"box": [1, 1, 10, 10], "score": .9}], "no_target": False},
                       {"boxes": [{"box": [0, 0, 5, 5], "score": .8}], "no_target": False},
                       {"boxes": [{"box": [20, 20, 30, 30], "score": .9}], "no_target": False}]
        measurements = grounding.score_all(rows, predictions, SCORED)
        self.assertEqual([m["correct"] for m in measurements], [True, False, False])
        metrics = grounding.metrics(measurements, SCORED)
        self.assertAlmostEqual(metrics["accuracy_50"], 1 / 3)
        self.assertEqual((metrics["target_accuracy"], metrics["no_target_accuracy"]), (1.0, 0.0))
        report = analyzer("detection.grounding.v1").analyze(Evidence(rows, measurements, predictions))
        self.assertEqual({f["kind"] for f in report["failures"] if f["slice"] is None}, {"grounding.false_presence", "grounding.wrong_box"})
        self.assertEqual(grounding.to_label(rows[0], predictions[0])["grounding"]["regions"][0]["bbox"], [1.0, 1.0, 10.0, 10.0])


class DepthTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.target = rng.uniform(1, 30, (8, 9))
        self.predicted = self.target * rng.uniform(.8, 1.25, (8, 9))
        self.row = {"image_id": 1, "file_name": "x", "target": self.target.tolist(), "scene": "street"}

    def test_metric_depth_uses_the_standard_errors(self):
        m = tasks.get("depth.metric.v1").score(self.row, {"depth": self.predicted})
        t, p = self.target, self.predicted
        expected = {"abs_rel": np.mean(np.abs(p - t) / t), "rmse": np.sqrt(np.mean((p - t) ** 2)),
                    "delta1": np.mean(np.maximum(p / t, t / p) < 1.25)}
        for key, value in expected.items():
            self.assertAlmostEqual(m[key], value)
        broken = self.predicted.copy()
        broken[0, 0] = np.nan
        self.assertGreater(tasks.get("depth.metric.v1").score(self.row, {"depth": broken})["invalid_fraction"], 0)
        report = analyzer("depth.metric.v1").analyze(Evidence([self.row], [m]))
        self.assertEqual(report["samples"][0]["slices"], {"scene": "street", "depth_range": "mid (5-20 m)"})


class RetrievalTests(unittest.TestCase):
    def test_retrieval_ranks_the_whole_gallery_per_query(self):
        rng = np.random.default_rng(5)
        rows = [{"sample_id": f"s{i}", "file_name": "x", "identity": i % 3} for i in range(9)]
        rows.append({"sample_id": "g", "file_name": "x", "identity": 9, "role": "gallery"})
        embeddings = [rng.normal(size=4) + (row["identity"] if row["identity"] < 3 else 0) for row in rows]
        retrieval = tasks.get("embedding.retrieval.v1")
        measurements = retrieval.score_all(rows, [{"embedding": e} for e in embeddings], SCORED)
        unit = [e / np.linalg.norm(e) for e in embeddings]
        for i, m in enumerate(measurements[:9]):
            ranked = sorted((j for j in range(10) if j != i), key=lambda j: -float(unit[j] @ unit[i]))
            hits = np.array([rows[j]["identity"] == rows[i]["identity"] for j in ranked])
            precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
            self.assertAlmostEqual(m["average_precision"], precision[hits].mean())
            self.assertEqual(int(m["recall_at_1"]), int(hits[0]))
        self.assertFalse(measurements[9]["evaluable"])  # Gallery-only row.
        metrics = retrieval.metrics(measurements)
        self.assertAlmostEqual(metrics["retrieval_map"], np.mean([m["average_precision"] for m in measurements[:9]]))
        report = analyzer("embedding.retrieval.v1").analyze(Evidence(rows, measurements))
        self.assertEqual(report["sample_count"], 10)
        with self.assertRaisesRegex(ValueError, "whole gallery"):
            retrieval.score(rows[0], {"embedding": embeddings[0]})


class SliceBoundaryTests(unittest.TestCase):
    def test_depth_range_boundaries(self):
        self.assertEqual([depth_range(d) for d in (4.99, 5, 20, 20.01)], ["near (<5 m)", "mid (5-20 m)", "mid (5-20 m)", "far (>20 m)"])

    def test_disparity_range_boundaries(self):
        self.assertEqual([disparity_range(d) for d in (15.9, 16, 64, 64.1)],
                         ["far (<16 px)", "mid (16-64 px)", "mid (16-64 px)", "near (>64 px)"])

    def test_expression_length_boundaries(self):
        self.assertEqual([expression_length(" ".join(["w"] * n)) for n in (0, 3, 4, 8, 9)], ["short", "short", "medium", "medium", "long"])


if __name__ == "__main__":
    unittest.main()
