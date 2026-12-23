# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dataset services take their decision values from the Job; the analyzer components need no model pack."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from khai.core.cv.vocab import Operation
from khai_data_services.gear.names import ANALYZE
from khai_data_services.ops.analyzers import analyzer_component_id
from khai.core.errors import ValidationError
from khai.op import plugins
from khai.op.datasets import DatasetKind
from khai.op.jobs.jobs import JobArtifacts
from khai_data_services.ops.analyzers import TASK_ANALYZERS
from khai_data_services.ops.services import SERVICES, snapshot_dataset
from support import mgd_datasets


class ServiceTests(unittest.TestCase):
    def test_probe_counts_the_jobs_image_extensions(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("a.png", "b.jpg", "c.txt"):
                (Path(directory) / name).write_text("x")
            probe = SERVICES[Operation.PROBE]
            self.assertEqual(probe({"uri": directory, "datasets": {"image_extensions": [".png"]}}, None)["image_count"], 1)
            self.assertEqual(probe({"uri": directory, "datasets": {"image_extensions": [".PNG", ".jpg"]}}, None)["image_count"], 2)
            with self.assertRaises(ValidationError) as missing:
                probe({"uri": directory}, None)
            self.assertIn("options.datasets", str(missing.exception))

    def test_a_home_relative_location_snapshots_like_its_absolute_path(self):
        with tempfile.TemporaryDirectory() as directory:
            artifacts = JobArtifacts(Path(directory) / "inputs", Path(directory) / "outputs")
            reference = mgd_datasets(artifacts, Path(directory) / "data")["proxy"]
            with mock.patch.dict(os.environ, {"HOME": directory}):
                self.assertEqual(snapshot_dataset(artifacts, "~/data/proxy", DatasetKind("proxy", "mgd.referring")), reference)

    def test_a_snapshot_carries_the_vocabulary_sidecars_its_folder_has(self):
        """``*_vocab.json`` files beside the manifest go into the bundle's ``files`` (a gap analysis reads them
        when the model config names no ``vocab_dir``); the folder need not have them."""
        with tempfile.TemporaryDirectory() as directory:
            artifacts = JobArtifacts(Path(directory) / "inputs", Path(directory) / "outputs")
            data = Path(directory) / "data"
            reference = mgd_datasets(artifacts, data)["proxy"]
            self.assertNotIn("attribute_vocab.json", artifacts.read_json(reference)["files"])
            for name in ("attribute_vocab.json", "accessory_vocab.json"):
                (data / "proxy" / name).write_text("{}")
            files = artifacts.read_json(
                snapshot_dataset(artifacts, data / "proxy", DatasetKind("proxy", "mgd.referring")))["files"]
            self.assertIn("attribute_vocab.json", files)
            self.assertIn("accessory_vocab.json", files)


class AnalyzerComponentTests(unittest.TestCase):
    def test_every_task_has_an_analyzer_component_for_any_model_id(self):
        """The ``analyze`` Job names its model and task profile; no model pack is installed or read."""
        for profile in TASK_ANALYZERS:
            with self.subTest(task=profile):
                job = {"operation": ANALYZE, "model": "any-model", "options": {"task_profiles": [profile]}}
                offered = {c.descriptor.id for provider in plugins.registries().components for c in provider(job)}
                self.assertIn(analyzer_component_id("any-model", profile.split(".")[1]), offered)


if __name__ == "__main__":
    unittest.main()
