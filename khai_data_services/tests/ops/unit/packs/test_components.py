# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``GapAnalyzer`` base and a task's analyzer, exercised with a bare pack on CPU."""
import unittest

from khai.core.errors import ValidationError
from khai_data_services.ops.components.gap_analyzer import Evidence, GapAnalyzer
from khai_data_services.ops.tasks.segmentation.referring.gap_analyzer import ReferringGapAnalyzer
from support import ProbePack, resolved

MANIFEST = {"id": "toy", "tasks": ["segmentation.referring.v1"]}
RESOLVED = resolved()                                   # the decision values a host puts into every Job


def job_pack(config=None):
    """A pack inside a Job: it has the Job's decision values (``flows.run`` sets them)."""
    pack = ProbePack(MANIFEST, ".", config or {})
    pack.resolved = RESOLVED
    return pack


def measurement(image_id, **outcome):
    """One expression's measurement; ``outcome`` overrides ``gt_nt``, ``pred_nt`` (no target) and ``iou``."""
    outcome = {"gt_nt": False, "pred_nt": False, "iou": 1.0, **outcome}
    return {"img_id": image_id, "expr_id": 0, "sent_id": 0, "gt_nt": outcome["gt_nt"], "pred_nt": outcome["pred_nt"],
            "I": 0, "U": 0, "cIoU": outcome["iou"]}


def row(image_id, regions=({},)):
    return {"image_id": image_id, "file_name": f"{image_id}.png",
            "grounding": {"expression_id": 0, "sent_id": 0, "expression": "the object", "regions": list(regions)}}


class GapAnalyzerTests(unittest.TestCase):
    def test_failures_are_grouped_by_kind_and_slice_and_ranked_by_affected_hardness(self):
        rows = [row(1), row(2), row(3), row(4, regions=())]
        measurements = [measurement(1, pred_nt=True, iou=0.0), measurement(2, iou=0.2), measurement(3, iou=0.9),
                        measurement(4, gt_nt=True, pred_nt=False, iou=0.0)]
        report = job_pack().gap_analyzer.analyze(Evidence(rows, measurements))
        self.assertEqual((report["sample_count"], report["bad_sample_count"]), (4, 3))
        overall = {f["kind"]: f for f in report["failures"] if f["slice"] is None}
        absence, presence = overall["referring.false_absence"], overall["referring.false_presence"]
        self.assertEqual((absence["affected_count"], absence["support"], presence["affected_count"], presence["support"]), (1, 3, 1, 1))
        # Equal priority (1 of 4 samples each): ties break by the stable failure id, not by list order.
        self.assertEqual(absence["priority_score"], presence["priority_score"])
        ties = [f for f in report["failures"] if f["priority_score"] == absence["priority_score"]]
        self.assertEqual([f["id"] for f in ties], sorted(f["id"] for f in ties))
        low = next(f for f in report["failures"] if f["kind"] == "referring.low_mask_iou" and f["slice"] is None)
        self.assertAlmostEqual(low["priority_score"], 0.8 / 4)
        self.assertEqual([f["rank"] for f in report["failures"]], list(range(1, len(report["failures"]) + 1)))
        self.assertEqual(GapAnalyzer.bad_sample_ids(report), ['[1, 0, 0]', '[4, 0, 0]', '[2, 0, 0]'])
        self.assertIsInstance(ProbePack(MANIFEST, ".", {}).gap_analyzer, ReferringGapAnalyzer)  # The task's analyzer by default.
        strict = type("Strict", (ReferringGapAnalyzer,), {"minimum_support": 5})(job_pack())
        self.assertEqual(strict.analyze(Evidence(rows, measurements))["failures"], [])
        with self.assertRaisesRegex(ValueError, "defines no failure observations"):
            GapAnalyzer(job_pack()).analyze(Evidence(rows, measurements))
        with self.assertRaisesRegex(ValueError, "one measurement per row"):
            strict.analyze(Evidence(rows, measurements[:2]))

    def test_ranking_params_are_the_jobs_and_missing_ones_fail_typed(self):
        rows, measurements = [row(1), row(2)], [measurement(1, iou=0.2), measurement(2, iou=0.9)]
        pack = ProbePack(MANIFEST, ".", {})
        pack.resolved = resolved({"methods": {"gap_analysis": {"task_metrics": {"hardness_threshold": 0.5}}}})
        report = pack.gap_analyzer.analyze(Evidence(rows, measurements))
        self.assertEqual((report["threshold"], report["bad_sample_count"]), (0.5, 1))   # hardness 0.8 > 0.5; 0.1 is not
        with self.assertRaises(ValidationError) as caught:
            ProbePack(MANIFEST, ".", {}).gap_analyzer.analyze(Evidence(rows, measurements))   # outside a Job: no values
        self.assertIn("options.methods.gap_analysis", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
