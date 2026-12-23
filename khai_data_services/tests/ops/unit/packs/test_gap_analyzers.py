# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every task's gap analyzer: its own module, declared failure kinds, and the failures and slices it reports."""
import importlib
import unittest

import numpy as np
from khai.op import tasks
from khai.op.loader import task_profiles
from khai.op.tasks.codecs import encode_rle
from khai_data_services.ops.components.gap_analyzer import Evidence
from khai_data_services.ops.tasks.settings import analyzer_settings
from support import ProbePack, resolved, scored

RESOLVED = resolved()   # the decision values a host puts into every Job (COCO protocol, gap analysis params)


def analyze(case, profile, rows, predictions, **options):
    """Analyze the measurements ``score_all`` recorded for ``case`` (as KHAI's runner does)."""
    measurements = scored(case, rows, predictions, options.pop("task_options", None))
    pack = ProbePack({"id": "probe", "tasks": [profile]}, ".", {})
    pack.resolved = RESOLVED
    report = pack.gap_analyzer.analyze(Evidence(rows, measurements), options)
    return report, {f["kind"]: f for f in report["failures"] if f["slice"] is None}


class LayoutTests(unittest.TestCase):
    def test_every_task_has_its_own_gap_analyzer_module(self):
        for profile, task in tasks.TASKS.items():
            with self.subTest(profile=profile):
                # The task's shared scorer is the model gear's (khai_pytorch.scoring, registered
                # through its plug-in); this image carries no scorer, and its registration is the
                # model stack's own test.
                core_profile = task_profiles()[profile]
                self.assertEqual(task.profile, core_profile)
                self.assertIsNot(task.profile, core_profile)
                analyzer = task.gap_analyzer
                analyzer_package = "khai_data_services.ops.tasks." + ".".join(profile.split(".")[:2])
                self.assertEqual(analyzer.__module__, analyzer_package + ".gap_analyzer")
                self.assertIs(getattr(importlib.import_module(analyzer_package), analyzer.__name__), analyzer)  # Re-exported by the task.
                module = importlib.import_module(analyzer.__module__)
                settings = analyzer_settings(module.__file__)
                self.assertEqual(list(analyzer.failure_kinds), settings.failure_kinds)
                self.assertEqual(analyzer.default_options, settings.options)
                self.assertEqual(analyzer.version, settings.version)
                self.assertNotIn("gap_analysis", type(task.profile).model_fields)
                self.assertTrue(analyzer.__doc__)


class SegmentationTests(unittest.TestCase):
    def test_semantic_reports_confusion_missed_and_spurious_classes(self):
        target = np.zeros((4, 4), int)
        target[:, 2:] = 1
        predicted = target.copy()
        predicted[:, 2:] = 2          # Class 1 is predicted as class 2 everywhere.
        predicted[0, 0] = 3           # One pixel of a class absent from the target.
        row = {"sample_id": "a", "file_name": "x", "target": target.tolist()}
        report, failures = analyze("gaps.semantic", "segmentation.semantic.v1", [row], [{"mask": predicted}],
                                   task_options={"class_ids": [0, 1, 2, 3]})
        self.assertEqual(set(failures), {"semantic.low_iou", "semantic.missed_class", "semantic.class_confusion",
                                         "semantic.spurious_class"})
        self.assertAlmostEqual(failures["semantic.class_confusion"]["priority_score"], 1.0)
        # Classes absent from the target (2 and 3) are spurious wherever they appear: 8 + 1 of 16 pixels.
        self.assertAlmostEqual(failures["semantic.spurious_class"]["priority_score"], 9 / 16)
        sample = report["samples"][0]
        self.assertEqual(sample["slices"], {"class": [0, 1], "confusion": ["1->2"]})
        self.assertEqual(sample["evidence"]["missed_classes"], ["1"])
        self.assertIn("confusion=1->2", {f["slice"] for f in report["failures"]})
        quiet = analyze("gaps.semantic_quiet", "segmentation.semantic.v1", [row], [{"mask": target}],
                        task_options={"class_ids": [0, 1, 2, 3]})[0]
        self.assertEqual((quiet["failures"], quiet["samples"][0]["slices"]), ([], {"class": [0, 1]}))

    def test_instance_separates_class_confusion_from_background_and_slices_by_size(self):
        small, other = np.zeros((40, 40), bool), np.zeros((40, 40), bool)
        small[:4, :4], other[30:, 30:] = True, True
        row = {"image_id": 1, "file_name": "x", "annotations": [{"class_id": 1, "mask": encode_rle(small)}]}
        prediction = {"instances": [{"class_id": 2, "score": .9, "mask": small}, {"class_id": 1, "score": .8, "mask": other}]}
        report, failures = analyze("gaps.instance", "segmentation.instance.v1", [row], [prediction])
        evidence = report["samples"][0]["evidence"]
        self.assertEqual((evidence["class_confusions"], evidence["false_positives"], evidence["missed"]), (1, 1, 1))
        self.assertEqual({k: failures[k]["priority_score"] for k in ("instance.class_confusion", "instance.false_positive")},
                         {"instance.class_confusion": .5, "instance.false_positive": .5})
        self.assertEqual(report["samples"][0]["slices"]["object_size"], ["small"])

    def test_panoptic_slices_by_segment_type(self):
        tmap = np.array([[1, 1, 2, 2], [1, 1, 2, 2]])
        target = {"map": tmap.tolist(), "segments": [{"id": 1, "class_id": 1, "isthing": True}, {"id": 2, "class_id": 2, "isthing": False}]}
        predicted = {"map": np.ones_like(tmap), "segments": [{"id": 1, "class_id": 1, "isthing": True}]}
        report, failures = analyze("gaps.panoptic", "segmentation.panoptic.v1", [{"image_id": 1, "file_name": "x", "target": target}], [predicted])
        self.assertEqual(report["samples"][0]["slices"], {"class": ["1", "2"], "segment_type": ["stuff", "thing"]})
        self.assertIn("panoptic.missed_segment", failures)

    def test_referring_slices_by_presence_and_expression_length(self):
        region = {"mask": {"size": [2, 2], "counts": [1, 3]}}
        rows = [{"image_id": 1, "file_name": "x", "grounding": {"expression_id": i, "sent_id": 0, "expression": text, "regions": regions}}
                for i, (text, regions) in enumerate([("car", [region]), ("the red car parked on the left side of the road", []),
                                                     ("small dog", [region])])]
        masks = [np.array([[True, False], [False, False]]), np.ones((2, 2), bool), None]
        predictions = [{"mask": masks[0]}, {"mask": masks[1]}, {"mask": None, "no_target": True}]
        report, failures = analyze("gaps.referring", "segmentation.referring.v1", rows, predictions)
        self.assertEqual(set(failures), {"referring.low_mask_iou", "referring.false_presence", "referring.false_absence"})
        self.assertEqual([s["slices"] for s in report["samples"]],
                         [{"target_presence": True, "expression_length": "short"},
                          {"target_presence": False, "expression_length": "long"},
                          {"target_presence": True, "expression_length": "short"}])


class DetectionTests(unittest.TestCase):
    def test_boxes_report_missed_confused_background_and_loose_boxes_by_size(self):
        row = {"image_id": 1, "file_name": "x", "annotations": [
            {"class_id": 1, "box": [0, 0, 10, 10]}, {"class_id": 2, "box": [100, 100, 300, 300]}, {"class_id": 3, "box": [400, 0, 460, 60]}]}
        boxes = [{"class_id": 2, "box": [0, 0, 10, 10], "score": .9},        # Right place, wrong class.
                 {"class_id": 2, "box": [100, 100, 280, 280], "score": .8},  # Matched, IoU 0.81.
                 {"class_id": 3, "box": [400, 0, 445, 60], "score": .7},     # Matched loosely, IoU 0.75 -> below 0.8.
                 {"class_id": 1, "box": [600, 600, 650, 650], "score": .6}]  # Background.
        report, failures = analyze("gaps.boxes", "detection.boxes.v1", [row], [{"boxes": boxes}], localization_iou=.8)
        evidence = report["samples"][0]["evidence"]
        self.assertEqual({k: evidence[k] for k in ("matched", "class_confusions", "false_positives", "missed")},
                         {"matched": 2, "class_confusions": 1, "false_positives": 1, "missed": 1})
        self.assertEqual(set(failures), {"detection.missed", "detection.class_confusion", "detection.false_positive",
                                         "detection.poor_localization"})
        self.assertEqual(report["samples"][0]["slices"]["object_size"], ["large", "medium", "small"])

    def test_grounding_slices_by_expression_length(self):
        row = {"image_id": 1, "file_name": "x", "grounding": {"expression_id": 0, "expression": "the man holding a blue umbrella",
                                                              "regions": [{"bbox": [0, 0, 10, 10]}]}}
        report, failures = analyze("gaps.grounding", "detection.grounding.v1", [row], [{"boxes": [{"box": [20, 20, 30, 30], "score": .9}]}])
        self.assertEqual(set(failures), {"grounding.wrong_box"})
        self.assertEqual(report["samples"][0]["slices"], {"target_presence": True, "expression_length": "medium"})


class DepthTests(unittest.TestCase):
    def test_metric_and_relative_depth_report_errors_by_range(self):
        target = np.full((4, 4), 10.0)
        row = {"image_id": 1, "file_name": "x", "target": target.tolist(), "scene": "street"}
        report, failures = analyze("gaps.depth_metric", "depth.metric.v1", [row], [{"depth": target * 1.5}])
        self.assertEqual(set(failures), {"depth.high_abs_rel", "depth.low_delta1"})
        self.assertEqual(report["samples"][0]["slices"], {"scene": "street", "depth_range": "mid (5-20 m)"})
        _, failures = analyze("gaps.depth_relative", "depth.relative.v1", [row], [{"depth": np.ones((4, 4))}])  # Constant: cannot be aligned.
        self.assertEqual(set(failures), {"depth.high_abs_rel", "depth.low_delta1"})

    def test_stereo_reports_end_point_error_outliers_and_disparity_range(self):
        target = np.full((4, 4), 80.0)
        predicted = target + 2.0
        predicted[0, 0] = 120.0
        row = {"image_id": 1, "file_name": "x", "right_file_name": "y", "target": target.tolist()}
        report, failures = analyze("gaps.stereo", "depth.stereo.v1", [row], [{"disparity": predicted}])
        evidence = report["samples"][0]["evidence"]
        self.assertAlmostEqual(evidence["epe"], (15 * 2 + 40) / 16)
        self.assertAlmostEqual(failures["stereo.high_epe"]["priority_score"], 1 - 1 / evidence["epe"])
        self.assertAlmostEqual(failures["stereo.outliers"]["priority_score"], 1 / 16)
        self.assertEqual(report["samples"][0]["slices"], {"disparity_range": "near (>64 px)"})
        quiet = analyze("gaps.stereo_quiet", "depth.stereo.v1", [row], [{"disparity": target + .5}])[0]
        self.assertEqual(quiet["failures"], [])


class RetrievalTests(unittest.TestCase):
    def test_misses_name_the_identity_they_are_confused_with(self):
        rows = [{"sample_id": s, "file_name": "x", "identity": identity} for s, identity in
                (("a1", "cat"), ("a2", "cat"), ("b1", "dog"), ("b2", "dog"))]
        embeddings = [[1, 0], [.8, -.6], [.9, .1], [.85, .2]]  # a1's nearest neighbour is the dog b1; b2's is b1.
        report, failures = analyze("gaps.retrieval", "embedding.retrieval.v1", rows, [{"embedding": e} for e in embeddings])
        slices = {s["sample_id"]: s["slices"] for s in report["samples"]}
        self.assertEqual(slices["a1"], {"identity": "cat", "confused_with": "dog"})
        self.assertNotIn("confused_with", slices["b2"])
        self.assertIn("retrieval.miss_at_1", failures)
        self.assertIn("confused_with=dog", {f["slice"] for f in report["failures"]})

    def test_the_task_declares_the_attribute_gap_analysis_failures(self):
        # The DEFT loop routes the task's failure kinds to mining; Astra reports attribute violations and
        # deterministic_v2 attribute confusions.
        analyzer = tasks.TASKS["embedding.retrieval.v1"].gap_analyzer
        self.assertEqual(
            set(analyzer.failure_kinds),
            {"retrieval.miss_at_1", "retrieval.low_ap", "attribute.violation", "attribute.confusion"},
        )


if __name__ == "__main__":
    unittest.main()
