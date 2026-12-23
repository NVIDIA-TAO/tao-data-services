# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``gap_analysis.astra_attribute`` on standard khai manifest rows, ranked by the retrieval measurements themselves: no
``pas_per_query.json`` and no pairs-format manifest."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from khai.op import tasks
from khai.op.jobs.jobs import JobArtifacts
from khai_data_services.ops import analysis
from khai_data_services.ops.analyzers import analyzer
from khai_data_services.ops.methods.gap_analysis.astra import pas_trace
from khai_data_services.ops.methods.gap_analysis.astra.astra_attribute import AstraAttribute
from support import scored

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

    def test_measurements_give_each_query_its_ranking_and_other_rows_none(self):
        measurements = scored("astra.trace3", khai_rows(), [{"embedding": r["embedding"]} for r in khai_rows()],
                              {"trace_depth": 3})
        found = pas_trace.measurement_predictions(measurements)
        self.assertEqual([f is None for f in found[:5]], [True] * 5)               # the gallery rows are not queries
        self.assertEqual((found[5]["top"][0], found[5]["gt"][0]), ("img-blue", "img-red"))   # a failed red-top query
        self.assertEqual((found[13]["top"][0], found[13]["gt"][0]), ("img-red", "img-red"))  # a satisfied one

    def test_measurements_without_a_ranking_name_the_option_to_set(self):
        measurements = scored("astra.default", khai_rows(), [{"embedding": r["embedding"]} for r in khai_rows()])
        with self.assertRaisesRegex(ValueError, "trace_depth"):
            pas_trace.measurement_predictions(measurements)


REF = {"uri": "file:///fixture", "sha256": "a" * 64, "schema": "fixture.v1"}


class AnalysisFlowTests(unittest.TestCase):
    """The ``astra_attribute`` choice of ``TaskAnalyzer``: one object of per-claim VLM rows beside the gap report."""

    def test_the_detailed_verdicts_leave_the_report_for_their_own_object(self):
        task = tasks.get("embedding.retrieval.v1")
        with tempfile.TemporaryDirectory() as directory:
            context = SimpleNamespace(artifacts=JobArtifacts(Path(directory) / "inputs", Path(directory) / "outputs"),
                                      workspace=Path(directory) / "workspace")
            vocab = Path(directory) / "vocab"
            vocab.mkdir()
            params = {**AstraAttribute.defaults, "minimum_support": 2, "verify": False, "vocab_dir": str(vocabulary(vocab))}
            context.resolved = SimpleNamespace(method=lambda module: SimpleNamespace(name="astra_attribute", params=params))
            rows, predictions = khai_rows(), [{"embedding": r["embedding"]} for r in khai_rows()]
            measurements = scored("astra.trace3", rows, predictions, {"trace_depth": 3})
            records = [{"sample_id": task.sample_id(row), "row": row, "measurement": m} for row, m in zip(rows, measurements)]
            request = {"schema_version": 1, "task_profile": task.id, "records": records,
                       "options": {"query_types": ["hard"]},
                       "context": {"dataset_role": "proxy", "checkpoint": REF, "dataset": REF, "predictions": REF,
                                   "protocol": task.protocol}}
            result = analyzer(task.id, "m").invoke_with_context(request, context)
            detailed = context.artifacts.read_json(result["provenance"]["verdicts_detailed"])
            report = context.artifacts.read_json(result["provenance"]["report"])
            self.assertEqual(detailed, [])   # verify is off here: nothing checked, an empty object
            self.assertNotIn("verdicts_detailed", report)


if __name__ == "__main__":
    unittest.main()
