# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The accumulated selection (``ops/selections``) as a Job component: the cases of tao-khai's in-process
``select.accumulated`` (``khai/harness/cv/runner/gears/data_gear/selections.py``), with the two training manifests
staged as the Job's inputs and the joined one published as its output."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jsonschema import Draft202012Validator
from khai.core.cv.vocab import ArtifactSchema
from khai_data_services.gear.names import MINE
from khai.op import plugins
from khai.op.jobs import JobArtifacts, JobContext, invoke
from khai_data_services.ops.plugin import PLUGIN
from khai_data_services.ops.selections import (
    ACCUMULATE_COMPONENT,
    AccumulatedSelection,
    accumulate_schemas,
)

POOL = {"uri": "file:///pool", "sha256": "a" * 64, "schema": ArtifactSchema.DATASET.value}
OTHER_POOL = {**POOL, "sha256": "b" * 64}


class AccumulatedSelectionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.staged = self.root / "inputs"
        self.staged.mkdir()
        (self.root / "work").mkdir()
        self.producer = JobArtifacts(self.root / "none", self.root / "earlier")   # the Jobs that mined
        self.context = JobContext(JobArtifacts(self.staged, self.root / "outputs"), self.root / "work")

    def selection(self, ids, text, **changes):
        """A mined selection of ``ids`` whose training manifest (``text``) is staged for the Job."""
        source = self.root / "rows.jsonl"
        source.write_text(text)
        manifest = self.producer.put_file(source, ArtifactSchema.TRAINING_SAMPLES)
        shutil.copy(self.producer.path(manifest), self.staged / manifest["sha256"])
        return {"schema_version": 1, "count": len(ids), "sample_ids": list(ids), "pool": POOL,
                "training_manifest": manifest, "provenance": {"policy": {"top_k": 5}}, **changes}

    def join(self, previous, current):
        return AccumulatedSelection().invoke_with_context(
            {"schema_version": 1, "previous": previous, "selection": current}, self.context)

    def test_the_first_iteration_is_its_own_selection(self):
        current = self.selection(["a", "b"], '{"id": "a"}\n{"id": "b"}\n')
        expected = {**current, "provenance": {"policy": {"top_k": 5}, "iterations": 1}}
        self.assertEqual(self.join(None, current), expected)
        without = AccumulatedSelection().invoke_with_context({"schema_version": 1, "selection": current}, self.context)
        self.assertEqual(without, expected)        # a build list leaves a null ``previous`` out
        empty = self.selection([], "")
        self.assertEqual(self.join(empty, current), expected)

    def test_later_iterations_join_ids_and_manifest_rows_earlier_first(self):
        previous = self.selection(["a", "b"], '{"id": "a"}\n{"id": "b"}', provenance={"iterations": 2, "policy": {}})
        current = self.selection(["c"], '{"id": "c"}\n')
        joined = self.join(previous, current)
        self.assertEqual((joined["count"], joined["sample_ids"], joined["pool"]), (3, ["a", "b", "c"], POOL))
        self.assertEqual(joined["provenance"], {"policy": {"top_k": 5}, "iterations": 3, "previous_count": 2})
        manifest = joined["training_manifest"]
        self.assertEqual(manifest["schema"], ArtifactSchema.TRAINING_SAMPLES.value)
        # the previous manifest had no final newline: its last row still ends its line
        self.assertEqual(self.context.artifacts.path(manifest).read_text(), '{"id": "a"}\n{"id": "b"}\n{"id": "c"}\n')
        self.assertTrue((self.root / "outputs" / "objects" / manifest["sha256"]).is_file())  # published
        Draft202012Validator(accumulate_schemas()[1]).validate(joined)

    def test_a_previous_selection_without_iterations_counts_as_one(self):
        joined = self.join(self.selection(["a"], '{"id": "a"}\n'), self.selection(["b"], '{"id": "b"}\n'))
        self.assertEqual(joined["provenance"]["iterations"], 2)

    def test_another_pool_or_a_repeated_sample_is_refused(self):
        previous = self.selection(["a"], '{"id": "a"}\n')
        with self.assertRaisesRegex(ValueError, "one mining pool"):
            self.join(previous, self.selection(["b"], '{"id": "b"}\n', pool=OTHER_POOL))
        with self.assertRaisesRegex(ValueError, "repeats a sample already selected"):
            self.join(previous, self.selection(["a"], '{"id": "a"}\n'))

    def test_a_manifest_that_was_not_staged_fails_the_job(self):
        previous = self.selection(["a"], '{"id": "a"}\n')
        current = self.selection(["b"], '{"id": "b"}\n')
        (self.staged / current["training_manifest"]["sha256"]).unlink()
        with self.assertRaisesRegex(FileNotFoundError, "not staged for this Job"):
            self.join(previous, current)

    def test_the_request_schema_takes_a_selection_with_or_without_a_previous_one(self):
        request_schema = Draft202012Validator(accumulate_schemas()[0])
        current = self.selection(["a"], '{"id": "a"}\n')
        for request in ({"schema_version": 1, "selection": current},
                        {"schema_version": 1, "previous": None, "selection": current},
                        {"schema_version": 1, "previous": current, "selection": current}):
            request_schema.validate(request)
        self.assertFalse(request_schema.is_valid({"schema_version": 1, "previous": current}))
        self.assertFalse(request_schema.is_valid({"schema_version": 1, "selection": current, "ask": True}))

    def test_a_packless_mine_job_runs_it_by_its_component_name(self):
        current = self.selection(["a"], '{"id": "a"}\n')
        job = {"operation": MINE, "pack": "", "model": "",
               "options": {"component": ACCUMULATE_COMPONENT, "task_profiles": [],
                           "request": {"schema_version": 1, "selection": current}}}
        with mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: PLUGIN.name}):
            plugins.reset()
            try:
                result = invoke(job, self.context)
            finally:
                plugins.reset()
        self.assertEqual(result["provenance"]["iterations"], 1)


if __name__ == "__main__":
    unittest.main()
