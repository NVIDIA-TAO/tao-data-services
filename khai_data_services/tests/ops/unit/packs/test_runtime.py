# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``analyze`` Job's ``TaskAnalyzer`` component (``khai_data_services.ops.analysis``)."""
import unittest
from pathlib import Path

from khai_data_services.ops.analyzers import analyzer
from khai.op.jobs import JobContext
from support import referring_request, resolved


class TaskAnalyzerTests(unittest.TestCase):
    def setUp(self):
        self.analyzer = analyzer("segmentation.referring.v1", "mask-grounding-dino")   # the worker's

    def analyze(self, request):
        return self.analyzer.invoke_with_context(request, JobContext(None, Path("."), resolved=resolved()))

    def test_referring_analysis_separates_presence_decisions_from_mask_quality(self):
        request = referring_request()
        report = self.analyze(request)
        failures = {f["kind"]: f for f in report["failures"]}
        self.assertEqual(set(failures), {"referring.false_presence", "referring.false_absence", "referring.low_mask_iou"})
        self.assertEqual(failures["referring.low_mask_iou"]["sample_ids"], [request["records"][3]["sample_id"]])
        self.assertEqual(failures["referring.false_presence"]["sample_ids"], [request["records"][1]["sample_id"]])
        self.assertEqual((report["sample_count"], report["hypotheses"]), (5, []))
        self.assertEqual(report["provenance"]["component_id"], "analyze.mask-grounding-dino.referring")
        reversed_request = {**request, "records": request["records"][::-1]}
        self.assertEqual(self.analyze(reversed_request)["failures"], report["failures"])

    def test_wrong_protocol_role_and_identity_are_rejected(self):
        for mutate in (lambda r: r["context"].update(protocol="other"), lambda r: r.pop("context"),
                       lambda r: r["records"][0].update(sample_id="[1, 2, 3]")):
            request = referring_request()
            mutate(request)
            with self.assertRaises(ValueError):
                self.analyze(request)


if __name__ == "__main__":
    unittest.main()
