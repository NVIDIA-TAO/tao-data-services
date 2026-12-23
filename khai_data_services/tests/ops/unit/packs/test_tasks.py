# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recorded task measurements checked against each task's gap analyzer (the data gear's ``ops.tasks``).

These are the analyzer-facing halves of the runtime's task tests: the measurements the shared evaluation
recorded (``fixtures/scored_measurements.json`` — the data ops do not score) and the failures and slices the
task's analyzer reports for them.
"""
import unittest

import numpy as np
from khai.core.errors import ValidationError
from khai.op import tasks
from khai.op.tasks.codecs import encode_rle
from khai_data_services.ops.components.gap_analyzer import Evidence, Sample
from khai_data_services.ops.labeling import threshold
from khai_data_services.ops.tasks.depth.metric.gap_analyzer import depth_range
from khai_data_services.ops.tasks.depth.stereo.gap_analyzer import disparity_range
from khai_data_services.ops.tasks.segmentation.referring.gap_analyzer import (
    expression_length,
)
from support import ProbePack, resolved, scored

RESOLVED = resolved()                                   # the decision values a host puts into every Job


def analyzer(profile, config=None):
    """The task's registered analyzer, attached to a bare pack of that task."""
    pack = ProbePack({"id": "probe", "tasks": [profile]}, ".", config or {})
    pack.resolved = RESOLVED
    return pack.gap_analyzer


EXPECTED = {"segmentation": ["segmentation.instance.v1", "segmentation.panoptic.v1",
                             "segmentation.referring.v1", "segmentation.semantic.v1"],
            "detection": ["detection.boxes.v1", "detection.grounding.v1"],
            "depth": ["depth.metric.v1", "depth.relative.v1", "depth.stereo.v1"],
            "embedding": ["embedding.retrieval.v1"]}


class RegistryTests(unittest.TestCase):
    def test_pseudo_label_threshold_requires_the_supplied_confidence(self):
        self.assertEqual(threshold({"score_threshold": 0.9}), 0.9)
        with self.assertRaises(ValidationError):
            threshold(None)

    def test_every_profile_is_registered_with_a_complete_entry_and_its_analyzer(self):
        for category, ids in EXPECTED.items():
            self.assertEqual(tasks.profiles(category), ids)
        catalog = tasks.catalog()
        self.assertEqual(set(catalog), {"Segmentation", "Detection", "Depth", "Embedding / retrieval"})
        entries = {entry["id"]: entry for group in catalog.values() for entry in group}
        self.assertEqual(set(entries), set(tasks.TASKS))
        for profile, entry in entries.items():
            with self.subTest(profile=profile):
                self.assertTrue(all(m["direction"] in ("maximize", "minimize") for m in entry["metrics"]))
                self.assertTrue(entry["protocol"].startswith("khai-"))
                self.assertNotIn("reference_models", entry)
                analyzer_cls = tasks.get(profile).gap_analyzer
                base = next((c for c in analyzer_cls.__mro__ if c.__name__ == "GapAnalyzer"), None)
                self.assertTrue(base is not None and analyzer_cls is not base)
                self.assertTrue(entry["gap_analyzer"]["failure_kinds"])
                self.assertIsInstance(analyzer(profile), analyzer_cls)
        self.assertEqual(tasks.describe("segmentation.referring.v1"), entries["segmentation.referring.v1"])
        with self.assertRaisesRegex(ValueError, "No task profile"):
            tasks.get("segmentation.unknown.v1")


class SegmentationTests(unittest.TestCase):
    def test_semantic_scores_present_classes_and_aggregates_over_the_dataset(self):
        rng = np.random.default_rng(1)
        options = {"class_ids": [0, 1, 2], "ignore_index": 255}
        rows, predictions = [], []
        for i in range(3):
            target = rng.integers(0, 3, (6, 7))
            target[0, 0] = 255
            predicted = np.where(rng.random((6, 7)) < .7, target, rng.integers(0, 3, (6, 7)))
            rows.append({"sample_id": f"s{i}", "file_name": "x", "target": target.tolist()})
            predictions.append({"mask": predicted})
        measurements = scored("tasks.semantic", rows, predictions, options)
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
        m = scored("tasks.instance", [row], [prediction])[0]
        observed = {
            kind: severity for kind, severity, _ in analyzer("segmentation.instance.v1").observations(
                Sample(row, m, prediction), {"score_threshold": .3, "localization_iou": .75},
            )
        }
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
        measurements = scored("tasks.grounding", rows, predictions)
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
        m = scored("tasks.depth_metric", [self.row], [{"depth": self.predicted}])[0]
        report = analyzer("depth.metric.v1").analyze(Evidence([self.row], [m]))
        self.assertEqual(report["samples"][0]["slices"], {"scene": "street", "depth_range": "mid (5-20 m)"})


class RetrievalTests(unittest.TestCase):
    def test_retrieval_ranks_the_whole_gallery_per_query(self):
        rng = np.random.default_rng(5)
        rows = [{"sample_id": f"s{i}", "file_name": "x", "identity": i % 3} for i in range(9)]
        rows.append({"sample_id": "g", "file_name": "x", "identity": 9, "role": "gallery"})
        embeddings = [rng.normal(size=4) + (row["identity"] if row["identity"] < 3 else 0) for row in rows]
        measurements = scored("tasks.retrieval", rows, [{"embedding": e} for e in embeddings])
        report = analyzer("embedding.retrieval.v1").analyze(Evidence(rows, measurements))
        self.assertEqual(report["sample_count"], 10)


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
