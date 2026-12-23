# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The data stack's method contracts: each method declares its ``params_model`` and ``defaults``;
``describe()`` reports them under ``capabilities.methods`` and they equal the golden fixtures
(``tests/ops/fixtures/methods/``, captured from the base before the contracts moved here)."""

import json
import os
import unittest
from pathlib import Path
from unittest import mock

from khai.op import plugins
from khai.op.container import describe

FIXTURES = Path(__file__).parent / "fixtures" / "methods"
METHODS = (
    "augment.guided_augment",
    "auto_labeling.model_pseudo_label",
    "gap_analysis.astra_attribute",
    "gap_analysis.deterministic_v2",
    "gap_analysis.task_metrics",
    "mining.deterministic_v2",
    "mining.hybrid_mining",
    "mining.knn_embedding",
)


class MethodContractsTests(unittest.TestCase):
    def test_every_data_method_matches_its_fixture(self):
        with mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "data"}):
            plugins.reset()
            try:
                methods = describe()["capabilities"]["methods"]
            finally:
                plugins.reset()
        for key in METHODS:
            with self.subTest(method=key):
                fixture = json.loads((FIXTURES / f"{key}.json").read_text())
                entry = methods[key]
                self.assertEqual(entry["schema"], fixture["schema"])
                self.assertEqual(entry["defaults"], fixture["defaults"])
                self.assertTrue(entry["operation"])
        self.assertEqual(set(methods), set(METHODS))


if __name__ == "__main__":
    unittest.main()
