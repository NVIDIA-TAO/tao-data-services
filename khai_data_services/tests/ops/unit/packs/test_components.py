# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``GapAnalyzer`` base and a task's analyzer, and the ``DataEnhancer`` base's embedding and mining, exercised with
a bare pack on CPU."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from khai.core.cv.container import CANCEL_FILE, PROGRESS_FILE
from khai.core.errors import ValidationError
from khai.op.progress import Cancelled, Pace, Progress, active
from khai.op.vectors import unit
from khai_data_services.ops.components.data_enhancer import EMBED_PHASE, DataEnhancer, MiningRequest, RowSet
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


def expression(image_id, expression_id):
    """A referring row: one expression of image ``image_id``."""
    return {"image_id": image_id, "file_name": f"{image_id}.png",
            "grounding": {"expression_id": expression_id, "sent_id": 0, "expression": f"object {expression_id}",
                          "regions": [{}]}}


class RowEnhancer(DataEnhancer):
    """Implements only ``embed_one`` (the vector of a row's sample): records the rows it embedded."""

    def __init__(self, pack):
        super().__init__(pack)
        self.embedded = []

    def embed_one(self, row, image_root):
        self.embedded.append(row)
        return [row["image_id"], row["grounding"]["expression_id"] + 1.0]


class ImageEnhancer(DataEnhancer):
    """Embeds rows from their image only, ``size`` at a time (``batches``: the rows of each batch it embedded);
    ``on_batch`` runs after each batch.
    """

    def __init__(self, pack, size, on_batch=lambda: None):
        super().__init__(pack)
        self.size, self.on_batch, self.batches = size, on_batch, []

    def embed_key(self, row):
        return row["file_name"]

    def embed_many(self, rows, image_root):
        for start in range(0, len(rows), self.size):
            batch = rows[start:start + self.size]
            self.batches.append(batch)
            self.on_batch()
            yield from ([row["image_id"], 2.0] for row in batch)


class DataEnhancerEmbedTests(unittest.TestCase):
    def test_rows_of_one_image_are_embedded_once_in_batches(self):
        rows = [expression(image, index) for index in range(3) for image in (3, 1, 2)] + [expression(4, 0)]
        enhancer = ImageEnhancer(job_pack(), size=3)
        vectors = enhancer.embed(rows, ".")
        self.assertEqual([[row["image_id"] for row in batch] for batch in enhancer.batches], [[1, 2, 3], [4]])
        self.assertEqual(list(vectors), [enhancer.task.sample_id(row) for row in rows])   # every row, in row order
        for row in rows:
            np.testing.assert_allclose(vectors[enhancer.task.sample_id(row)], unit([row["image_id"], 2.0]))

    def test_a_pack_with_only_embed_one_embeds_each_sample(self):
        rows = [expression(1, 0), expression(1, 1), expression(2, 0), expression(1, 0)]   # the last repeats a sample
        enhancer = RowEnhancer(job_pack())
        vectors = enhancer.embed(rows, ".")
        self.assertEqual(len(enhancer.embedded), 3)
        self.assertEqual(list(vectors), [enhancer.task.sample_id(row) for row in rows[:3]])
        for row in rows:
            np.testing.assert_allclose(vectors[enhancer.task.sample_id(row)],
                                       unit([row["image_id"], row["grounding"]["expression_id"] + 1.0]))
        self.assertEqual(RowEnhancer(job_pack()).embed([], "."), {})

    def test_each_input_ticks_the_progress_and_a_cancel_stops_between_batches(self):
        rows = [expression(image, index) for image in range(5) for index in range(2)]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            with active(Progress(folder, Pace(every_s=0, poll_s=0))):
                ImageEnhancer(job_pack(), size=2).embed(rows, ".")
            lines = [json.loads(line) for line in (folder / PROGRESS_FILE).read_text().splitlines()]
            self.assertEqual([(line["phase"], line["step"], line["of"]) for line in lines],
                             [(EMBED_PHASE, step, 5) for step in range(5)])
            enhancer = ImageEnhancer(job_pack(), size=2, on_batch=(folder / CANCEL_FILE).touch)
            with active(Progress(folder, Pace(every_s=0, poll_s=0))), self.assertRaises(Cancelled):
                enhancer.embed(rows, ".")
            self.assertEqual(len(enhancer.batches), 1)

    def test_a_batch_hook_must_give_one_vector_per_input(self):
        class Short(ImageEnhancer):
            def embed_many(self, rows, image_root):
                yield from list(super().embed_many(rows, image_root))[:-1]

        with self.assertRaises(ValueError):
            Short(job_pack(), size=2).embed([expression(1, 0), expression(2, 0)], ".")


class DataEnhancerMineTests(unittest.TestCase):
    POLICY = {"top_k": 1, "max_samples": None, "similarity_threshold": -1.0}

    def setUp(self):
        self.enhancer = RowEnhancer(job_pack())
        self.proxy = [expression(1, 0), expression(2, 0), expression(3, 0)]
        self.pool = [expression(1, 1), expression(3, 1)]
        self.ids = [self.enhancer.task.sample_id(row) for row in self.proxy]
        # every proxy sample failed; the round routed only the last one to mining
        self.report = {"samples": [{"sample_id": key, "hardness": 1.0, "bad": True} for key in self.ids]}

    def mine(self, **given):
        request = MiningRequest(self.report, RowSet(self.proxy, "."), RowSet(self.pool, "."), self.POLICY, (), **given)
        return self.enhancer.mine(request)

    def test_the_routed_seeds_with_their_known_vectors_are_mined_and_only_the_pool_is_embedded(self):
        known = {self.ids[2]: np.array([3.0, 1.0])}
        result = self.mine(seeds=[self.ids[2]], vectors=known)
        self.assertEqual(result["query_sample_ids"], [self.ids[2]])
        self.assertEqual([m["query_sample_id"] for m in result["matches"]], [self.ids[2]])
        self.assertEqual(self.enhancer.embedded, self.pool)   # the seed's vector was known

    def test_without_seeds_every_failing_sample_is_a_seed_and_embedded(self):
        result = self.mine()
        self.assertEqual(result["query_sample_ids"], sorted(self.ids))
        self.assertEqual(len(self.enhancer.embedded), len(self.proxy) + len(self.pool))

    def test_a_seed_missing_from_the_known_vectors_is_refused(self):
        with self.assertRaisesRegex(ValueError, "lack 1 mining seeds"):
            self.mine(seeds=self.ids[1:], vectors={self.ids[2]: np.array([3.0, 1.0])})


if __name__ == "__main__":
    unittest.main()
