# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``gap_analysis.astra_attribute`` on standard khai manifest rows, ranked by the retrieval measurements themselves: no
``pas_per_query.json`` and no pairs-format manifest."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from khai.core.cv import defaults
from khai.core.cv.vocab import Method
from khai.op import tasks
from khai.op.context import ScoringContext
from khai.op.components.data import write_jsonl

from khai_data_services.ops import flows
from khai_data_services.ops.methods.gap_analysis.astra import pas_trace
from support import resolved

PARAMS = {**defaults.method_params("gap_analysis", "astra_attribute"), "minimum_support": 2, "verify": False}
RETRIEVAL = tasks.get("embedding.retrieval.v1")
RESOLVED = resolved()   # the decision values a host puts into every Job (retrieval's scoring.retrieval.block_scores)
# image: (attribute ids [top, shoes], accessory ids, embedding)
IMAGES = {"red": ([0, -1], [], [1, 0, 0, 0, 0]), "blue": ([1, -1], [], [0, 1, 0, 0, 0]), "white": ([-1, 1], [], [0, 0, 1, 0, 0]),
          "black": ([-1, 0], [], [0, 0, 0, 1, 0]), "hat": ([-1, -1], [1], [0, 0, 0, 0, 1])}


def vocabulary(folder):
    folder = Path(folder)
    (folder / "attribute_vocab.json").write_text(json.dumps({"attributes": ["top", "shoes"], "id_to_value": {
        "top": ["red", "blue", "not visible"], "shoes": ["black", "white"]}}))
    (folder / "accessory_vocab.json").write_text(json.dumps({"id_to_value": ["__unknown__", "hat"]}))
    return folder


def khai_rows():
    """Standard khai manifest rows: five gallery images and 24 queries (12 ask for a red top, eight of which retrieve the
    blue one; four ask for black shoes and retrieve white; eight ask for a hat and get it)."""
    rows = [{"sample_id": f"img-{n}", "role": "gallery", "identity": f"id-{n}", "file_name": f"{n}.jpg", "image_attr_values": a,
             "image_accessory_ids": acc, "embedding": e} for n, (a, acc, e) in IMAGES.items()]
    queries = [("red", f"red top {n}", [0, -1], [], "blue" if n < 8 else "red") for n in range(12)]
    queries += [("black", f"black shoes {n}", [-1, 0], [], "white") for n in range(4)]
    queries += [("hat", f"a hat {n}", [-1, -1], [1], "hat") for n in range(8)]
    for n, (own, caption, text, acc, nearest) in enumerate(queries):
        rows.append({"sample_id": f"q-{n}", "role": "query", "identity": f"id-{own}", "file_name": f"q{n}.jpg", "caption": caption,
                     "query_type": "hard", "text_attr_values": text, "text_accessory_ids": acc, "embedding": IMAGES[nearest][2]})
    return rows


def pack(depth, configured=None):
    """A pack whose evaluator predicts the rows' stored vectors and scores them with khai's real retrieval task; its
    analyzer's options are the binding configuration's ``gap_options`` (``configured``), then the Job's."""
    options = RETRIEVAL.options({"trace_depth": depth})
    analyzer = SimpleNamespace(model_id="m", pack=SimpleNamespace(manifest={"tasks": ["embedding.retrieval.v1"]}), task=SimpleNamespace(protocol="p"),
                               options=lambda overrides=None: {**(configured or {}), **(overrides or {})})
    choice = SimpleNamespace(name=Method.ASTRA_ATTRIBUTE, params=PARAMS)
    evaluator = SimpleNamespace(
        predictions=lambda rows, images: [{"embedding": np.asarray(r["embedding"], dtype=np.float32)} for r in rows],
        measure=lambda rows, images, predictions: RETRIEVAL.score_all(rows, predictions, ScoringContext(options=options, resolved=RESOLVED)),
        metrics=lambda measurements: RETRIEVAL.metrics(measurements))
    return SimpleNamespace(gap_analyzer=analyzer, resolved=SimpleNamespace(method=lambda module: choice), evaluator=evaluator)


class NativeRowTests(unittest.TestCase):
    def test_khai_rows_become_images_and_queries_without_any_pairs_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = pas_trace.pas_rows(khai_rows(), pas_trace.Vocabulary(vocabulary(folder)))
        image = next(r for r in rows if r["sample_id"] == "img-red")
        self.assertEqual((image["image_id"], image["file_name"], image["attributes"], image["requested"]),
                         ("img-red", "red.jpg", {"top": "red", "accessory": []}, {}))
        query = next(r for r in rows if r["sample_id"] == "q-0")
        self.assertEqual((query["requested"], query["attributes"], query["image_id"], query["caption"]), ({"top": "red"}, {}, "", "red top 0"))
        hat = next(r for r in rows if r["sample_id"] == "q-16")
        self.assertEqual(hat["requested"], {"accessory": ["hat"]})
        self.assertEqual(len({r["sample_id"] for r in rows}), len(rows))

    def test_pairs_rows_are_still_read_as_before(self):
        pair = {"dataset": "D", "query_type": "hard", "caption": "red top", "unique_name": "red.jpg", "image_path": "images/D/red.jpg",
                "image_attr_values": [0, -1], "image_accessory_ids": [], "text_attr_values": [0, -1], "text_accessory_ids": []}
        with tempfile.TemporaryDirectory() as folder:
            (row,) = pas_trace.pas_rows([pair], pas_trace.Vocabulary(vocabulary(folder)))
        self.assertEqual((row["image_id"], row["sample_id"]), ("D\timages/D/red.jpg", "red.jpg::hard::red top"))

    def test_measurements_give_each_query_its_ranking_and_other_rows_none(self):
        measurements = RETRIEVAL.score_all(khai_rows(), [{"embedding": r["embedding"]} for r in khai_rows()],
                                           ScoringContext(options=RETRIEVAL.options({"trace_depth": 3}), resolved=RESOLVED))
        found = pas_trace.measurement_predictions(measurements)
        self.assertEqual([f is None for f in found[:5]], [True] * 5)               # the gallery rows are not queries
        self.assertEqual((found[5]["top"][0], found[5]["gt"][0]), ("img-blue", "img-red"))   # a failed red-top query
        self.assertEqual((found[13]["top"][0], found[13]["gt"][0]), ("img-red", "img-red"))  # a satisfied one

    def test_measurements_without_a_ranking_name_the_option_to_set(self):
        measurements = RETRIEVAL.score_all(khai_rows(), [{"embedding": r["embedding"]} for r in khai_rows()],
                                           ScoringContext(resolved=RESOLVED))
        with self.assertRaisesRegex(ValueError, "trace_depth"):
            pas_trace.measurement_predictions(measurements)


class NativeFlowTests(unittest.TestCase):
    def analyze(self, depth, **gap_options):
        with tempfile.TemporaryDirectory() as folder:
            manifest, output = Path(folder) / "rows.jsonl", Path(folder) / "out"
            write_jsonl(manifest, khai_rows())
            output.mkdir()
            job = {"dataset": {"manifest": str(manifest), "images": folder},
                   "options": {"gap_options": {"vocab_dir": str(vocabulary(folder)), "query_types": ["hard"], **gap_options}}}
            result = flows.analyze(pack(depth), job, output)
            return result, json.loads((output / flows.GAP_REPORT).read_text())

    def test_analyze_needs_no_trace_file_and_finds_the_failures_the_evaluator_counted(self):
        result, report = self.analyze(10)
        self.assertEqual((result["count"], sorted(f["slice"] for f in report["failures"])), (12, ["shoes=black", "top=red"]))
        self.assertEqual((report["summary"]["failed_queries"], report["summary"]["vlm"]["verified"]), (12, False))

    def test_without_a_ranking_in_the_measurements_the_flow_stops_and_says_which_option(self):
        with self.assertRaisesRegex(ValueError, "trace_depth"):
            self.analyze(0)

    def test_the_binding_configuration_can_name_the_vocabulary(self):
        """A ``mine`` Job carries no gap options of its own: the vocabulary comes from the binding's ``gap_options``."""
        with tempfile.TemporaryDirectory() as folder:
            manifest, output = Path(folder) / "rows.jsonl", Path(folder) / "out"
            write_jsonl(manifest, khai_rows())
            output.mkdir()
            configured = {"vocab_dir": str(vocabulary(folder)), "query_types": ["hard"]}
            result = flows.analyze(pack(10, configured), {"dataset": {"manifest": str(manifest), "images": folder}}, output)
        self.assertEqual(result["count"], 12)

    def test_the_vocabulary_is_still_required(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "rows.jsonl"
            write_jsonl(manifest, khai_rows())
            with self.assertRaisesRegex(ValueError, "vocab_dir"):
                flows.analyze(pack(10), {"dataset": {"manifest": str(manifest), "images": folder}}, Path(folder))


if __name__ == "__main__":
    unittest.main()
