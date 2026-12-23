# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dataset snapshots and formats on the worker: snapshots bind their files by content and catch a renamed overlap,
and rows must follow the task's annotation contract."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from khai.core.cv.vocab import ErrorCode, Operation
from khai.core.errors import ValidationError
from khai_data_services.ops.services import SERVICES, check_embeddings, profile_rows, snapshot_dataset
from khai.op.datasets import DatasetKind, dataset_index, dataset_rows, load_embeddings, require_disjoint, to_columnar
from khai.op.jobs.jobs import JobArtifacts
from support import REGION, mgd_datasets


class DatasetTests(unittest.TestCase):
    def test_snapshots_bind_assets_by_content_and_detect_renamed_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = JobArtifacts(root / "inputs", root / "outputs")
            datasets = mgd_datasets(artifacts, root / "data")
            proxy, mining = dataset_rows(artifacts, datasets["proxy"], "proxy"), dataset_rows(artifacts, datasets["mining_pool"], "mining")  # "mining" is an accepted alias
            require_disjoint(proxy, mining)
            self.assertEqual(sorted(proxy[1]), ["[0, 0, 0]", "[1, 0, 0]"])
            with self.assertRaisesRegex(ValueError, "Expected a mining"):
                dataset_rows(artifacts, datasets["proxy"], "mining")
            # Same image bytes under another identity and file name are still an overlap.
            copy = root / "copy"
            (copy / "images").mkdir(parents=True)
            (copy / "images/renamed.jpg").write_bytes((root / "data/proxy/images/0.jpg").read_bytes())
            row = {"image_id": 99, "file_name": "renamed.jpg",
                   "grounding": {"expression_id": 0, "sent_id": 0, "expression": "x", "regions": [REGION]}}
            (copy / "annotations.jsonl").write_text(json.dumps(row) + "\n")
            renamed = dataset_rows(artifacts, snapshot_dataset(artifacts, copy, DatasetKind("validation", "mgd.referring")))
            with self.assertRaisesRegex(ValueError, "overlap"):
                require_disjoint(proxy, renamed)
            with self.assertRaisesRegex(ValueError, "Unknown dataset format"):
                snapshot_dataset(artifacts, copy, DatasetKind("validation", "coco"))

    def test_rows_must_follow_the_task_annotation_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = JobArtifacts(root / "inputs", root / "outputs")
            (root / "data/images").mkdir(parents=True)
            (root / "data/images/0.jpg").write_text("pixels")
            row = {"image_id": 1, "file_name": "0.jpg", "grounding": {"expression_id": 0, "sent_id": 0, "expression": "x",
                                                                     "regions": [{"bbox": [0, 0, 1, 1]}]}}
            (root / "data/annotations.jsonl").write_text(json.dumps(row) + "\n")
            reference = snapshot_dataset(artifacts, root / "data", DatasetKind("proxy", "mgd.referring"))
            with self.assertRaisesRegex(ValueError, "mgd.referring"):
                dataset_rows(artifacts, reference)


    def test_columnar_embeddings_are_snapshotted_loaded_profiled_and_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = JobArtifacts(root / "inputs", root / "outputs")
            mgd_datasets(artifacts, root / "data")
            kind = DatasetKind("proxy", "mgd.referring")
            inline = dataset_index(artifacts, snapshot_dataset(artifacts, root / "data/proxy", kind))
            to_columnar(root / "data/proxy", "mgd.referring", "siglip2")
            columnar = dataset_index(artifacts, snapshot_dataset(artifacts, root / "data/proxy", kind))
            self.assertTrue({"embeddings.npy", "sample_ids.json", "embeddings.json"} <= set(columnar[0]["files"]))
            self.assertTrue(all("embedding" not in row for row in columnar[1].values()))
            loaded = load_embeddings(artifacts, columnar[0], columnar[1])
            for key, row in load_embeddings(artifacts, inline[0], inline[1]).items():   # the same vectors in both forms
                self.assertEqual(loaded[key]["embedding_space"], row["embedding_space"])
                np.testing.assert_allclose(loaded[key]["embedding"], np.asarray(row["embedding"]) / np.linalg.norm(row["embedding"]))
            profile = profile_rows(artifacts, columnar)
            self.assertEqual((profile["embedding_count"], profile["embedding_spaces"]), (2, ["fixture-v1"]))
            check_embeddings(artifacts, [inline, columnar], "fixture-v1")
            with self.assertRaisesRegex(ValueError, "pinned space other"):
                check_embeddings(artifacts, [columnar], "other")

    def test_malformed_columnar_embeddings_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = JobArtifacts(root / "inputs", root / "outputs")
            mgd_datasets(artifacts, root / "data")
            data, kind = root / "data/proxy", DatasetKind("proxy", "mgd.referring")
            to_columnar(data, "mgd.referring")
            manifest, ids = (data / "annotations.jsonl").read_text(), (data / "sample_ids.json").read_text()

            def refused(message):
                with self.assertRaisesRegex(ValueError, message):
                    check_embeddings(artifacts, [dataset_index(artifacts, snapshot_dataset(artifacts, data, kind))], "fixture-v1")

            (data / "sample_ids.json").write_text(json.dumps(json.loads(ids)[:1]))
            refused("one row for each of 1 sample ids")
            (data / "sample_ids.json").write_text(json.dumps([json.loads(ids)[0], "unknown"]))
            refused("the manifest lacks")
            (data / "sample_ids.json").write_text(ids)
            first, rest = manifest.split("\n", 1)
            (data / "annotations.jsonl").write_text(json.dumps({**json.loads(first), "embedding": [1, 0]}) + "\n" + rest)
            refused("both a columnar and a per-row")
            (data / "annotations.jsonl").write_text(json.dumps({**json.loads(first), "embedding_space": "x"}) + "\n" + rest)
            refused("another embedding space")
            (data / "annotations.jsonl").write_text(manifest)
            document = json.loads((data / "embeddings.json").read_text())
            (data / "embeddings.json").write_text(json.dumps({**document, "dim": 3}))
            refused("states 2x3")
            (data / "embeddings.json").write_text(json.dumps({**document, "normalized": True}))
            check_embeddings(artifacts, [dataset_index(artifacts, snapshot_dataset(artifacts, data, kind))], "fixture-v1")  # [1, 0] rows are unit
            (data / "embeddings.npy").write_bytes(b"")
            np.save(data / "embeddings.npy", np.float32([[2, 0], [2, 0]]), allow_pickle=False)
            refused("declared normalized")
            (data / "embeddings.json").unlink()
            with self.assertRaisesRegex(ValueError, "need all of"):
                snapshot_dataset(artifacts, data, kind)


    def test_check_disjoint_reports_every_overlapping_pair_in_one_error(self):
        """``check_disjoint`` collects each pair's overlap: one ``role_overlap`` naming them all."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = JobArtifacts(root / "inputs", root / "outputs")
            datasets = mgd_datasets(artifacts, root / "data")
            # A benchmark that shares a sample with the proxy and image bytes with the pool.
            leak = root / "leak"
            (leak / "images").mkdir(parents=True)
            (leak / "images/x.jpg").write_bytes((root / "data/proxy/images/0.jpg").read_bytes())
            (leak / "images/y.jpg").write_bytes((root / "data/mining_pool/images/0.jpg").read_bytes())
            rows = [
                {"image_id": 0, "file_name": "x.jpg",
                 "grounding": {"expression_id": 0, "sent_id": 0, "expression": "object", "regions": [REGION]}},
                {"image_id": 9, "file_name": "y.jpg",
                 "grounding": {"expression_id": 1, "sent_id": 0, "expression": "other", "regions": [REGION]}},
            ]
            (leak / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            datasets["benchmark"] = snapshot_dataset(
                artifacts, leak, DatasetKind("benchmark", "mgd.referring")
            )

            with self.assertRaises(ValidationError) as raised:
                SERVICES[Operation.CHECK_DISJOINT]({"datasets": datasets}, artifacts)

        error = raised.exception
        self.assertEqual(error.code, ErrorCode.ROLE_OVERLAP.value)
        self.assertIn("mining_pool and benchmark overlap", str(error))
        self.assertIn("proxy and benchmark overlap", str(error))
        overlaps = {tuple(item["roles"]): item for item in error.detail["overlaps"]}
        self.assertEqual(
            sorted(overlaps), [("mining_pool", "benchmark"), ("proxy", "benchmark")]
        )
        self.assertEqual(overlaps[("proxy", "benchmark")]["samples"], 1)
        self.assertEqual(overlaps[("mining_pool", "benchmark")]["images"], 1)


if __name__ == "__main__":
    unittest.main()
