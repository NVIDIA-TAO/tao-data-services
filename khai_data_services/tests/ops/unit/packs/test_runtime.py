# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``analyze`` Job's ``TaskAnalyzer`` component (``khai_data_services.ops.analysis``)."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from khai.op import tasks
from khai.op.datasets import DatasetKind
from khai.op.jobs import JobArtifacts, JobContext
from khai_data_services.ops import routing
from khai_data_services.ops.analyzers import analyzer
from khai_data_services.ops.methods.gap_analysis.astra import astra_attribute
from khai_data_services.ops.methods.gap_analysis.astra import usage
from khai_data_services.ops.methods.gap_analysis.astra.astra_client import AstraError
from khai_data_services.ops.services import snapshot_dataset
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


SNAPSHOT_REF = {"uri": "file:///fixture", "sha256": "a" * 64, "schema": "fixture.v1"}
# Gallery images by name: their (top, shoes) attribute ids and their bytes.
GALLERY = {"g-red": ((0, 0), b"red top, black shoes"), "g-blue": ((1, 0), b"blue top, black shoes")}


class FakeVlm:
    """Stands in for the Astra client: confirms every claimed violation and records the image files it was shown."""

    shown = []

    def __init__(self, params, cache_path=None, seed_cache=None, api_key=None):
        self.calls_made = self.cache_hits = 0

    def verify(self, caption, claims, reference_image, retrieved_image, reference_id, retrieved_id, groups=()):
        FakeVlm.shown.append((Path(reference_image).read_bytes(), Path(retrieved_image).read_bytes()))
        self.calls_made += 1
        return [{"a": True, "b": False, "reason": "the retrieved top is blue", "issue": "wrong colour"} for _ in claims]


class AstraAnalyzerTests(unittest.TestCase):
    """The ``analyze`` Job with ``gap_analysis.astra_attribute``: PAS rows, each query's ranking from its measurement,
    and the proxy images of the context's snapshot shown to the VLM."""

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)
        self.analyzer = analyzer("embedding.retrieval.v1", "siglip2-pas")
        self.artifacts = JobArtifacts(self.root / "inputs", self.root / "outputs")
        self.vocab = self.root / "vocab"
        self.vocab.mkdir()
        (self.vocab / "attribute_vocab.json").write_text(json.dumps({
            "attributes": ["top", "shoes"],
            "id_to_value": {"top": ["red", "blue", "not visible"], "shoes": ["black", "white", "not visible"]}}))
        (self.vocab / "accessory_vocab.json").write_text(json.dumps({"id_to_value": []}))
        FakeVlm.shown = []

    def dataset(self):
        """Two gallery images and eight queries: four ask for a red top (three retrieve the blue top), four for black
        shoes (all satisfied). Returns the snapshot reference and the analysis records."""
        data = self.root / "proxy"
        (data / "images").mkdir(parents=True)
        rows, measurements = [], []
        for name, (attributes, pixels) in GALLERY.items():
            (data / "images" / f"{name}.jpg").write_bytes(pixels)
            rows.append({"sample_id": name, "file_name": f"{name}.jpg", "identity": name, "role": "gallery",
                         "image_attr_values": list(attributes)})
            measurements.append({"sample_id": name, "identity": name, "evaluable": False})
        for n in range(8):
            asks_top = n < 4
            name = f"q-{'top' if asks_top else 'shoes'}-{n}"
            (data / "images" / f"{name}.jpg").write_bytes(name.encode())
            rows.append({"sample_id": name, "file_name": f"{name}.jpg", "identity": "g-red", "role": "query",
                         "caption": f"query {n}", "text_attr_values": [0, 2] if asks_top else [2, 0]})
            top = "g-blue" if n < 3 else "g-red"
            measurements.append({"sample_id": name, "identity": "g-red", "evaluable": True, "average_precision": 1.0,
                                 "recall_at_1": top == "g-red", "recall_at_5": True, "margin": 0.1,
                                 "nearest_identity": top, "top_ids": [top], "gt_ids": ["g-red"]})
        (data / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        snapshot = snapshot_dataset(self.artifacts, data, DatasetKind("proxy", "retrieval.identities"))
        records = [{"sample_id": row["sample_id"], "row": row, "measurement": m} for row, m in zip(rows, measurements)]
        return snapshot, records

    def request(self, snapshot, records):
        context = {"dataset_role": "proxy", "checkpoint": SNAPSHOT_REF, "dataset": SNAPSHOT_REF,
                   "predictions": SNAPSHOT_REF, "protocol": tasks.get("embedding.retrieval.v1").protocol}
        if snapshot is not None:
            context["snapshot"] = snapshot
        return {"schema_version": 1, "task_profile": "embedding.retrieval.v1", "records": records,
                "options": {"vocab_dir": str(self.vocab)}, "context": context}

    def analyze(self, request, **params):
        astra = {"minimum_support": 2, "verify": True, **params}
        values = resolved({"methods": {"gap_analysis": {"default": "astra_attribute", "astra_attribute": astra}}})
        workspace = Path(tempfile.mkdtemp(prefix="workspace-", dir=self.root))   # each Job has its own
        with mock.patch.object(astra_attribute, "AstraClient", FakeVlm):
            return self.analyzer.invoke_with_context(request, JobContext(self.artifacts, workspace, resolved=values))

    def test_astra_ranks_the_attribute_groups_queries_fail_on_and_shows_the_vlm_the_staged_images(self):
        report = self.analyze(self.request(*self.dataset()))
        (failure,) = report["failures"]
        self.assertEqual((failure["kind"], failure["slice"]), ("attribute.violation", "top=red"))
        self.assertEqual(failure["sample_ids"], ["q-top-0", "q-top-1", "q-top-2"])
        self.assertEqual(report["ranking_policy"]["id"], "astra-attribute.v1")
        self.assertEqual(report["ranking_policy"]["minimum_support"], 2)
        # Each failed query's reference image (the red top) and the image it retrieved (the blue top).
        self.assertEqual(FakeVlm.shown, [(GALLERY["g-red"][1], GALLERY["g-blue"][1])] * 3)
        self.assertEqual(report["gap_report"]["summary"]["vlm"]["planned_calls"], 3)

    def test_the_report_saves_the_rounds_root_cause_ledger_and_its_verdicts_beside_the_whole_report(self):
        report = self.analyze(self.request(*self.dataset()))
        saved = {name: json.loads(self.artifacts.path(report["provenance"][name]).read_text())
                 for name in ("report", "ledger", "verdicts_detailed")}
        self.assertEqual(saved["ledger"]["schema_version"], "khai.root-cause-ledger.v1")
        self.assertEqual([cause["name"] for cause in saved["ledger"]["causes"].values()], ["top=red"])
        self.assertEqual(saved["ledger"]["latest_round"], 1)
        self.assertEqual(len(saved["verdicts_detailed"]), 3)                    # one row per VLM-checked claim
        self.assertNotIn("verdicts_detailed", report["gap_report"])             # the rows are not in the gap report
        self.assertNotIn("verdicts_detailed", saved["report"])

    def test_the_report_says_what_the_vlm_used_in_all_and_for_each_group(self):
        answer = FakeVlm.verify

        def verify(vlm, caption, claims, *images, groups=()):
            usage.record(groups, 1000, 21)   # as the client counts one answered request
            return answer(vlm, caption, claims, *images, groups=groups)

        with mock.patch.object(FakeVlm, "verify", verify):
            report = self.analyze(self.request(*self.dataset()))
        used = report["provenance"]["model_usage"]
        self.assertEqual((used["calls"], used["input_tokens"], used["output_tokens"]), (3, 3000, 63))
        self.assertEqual(used["by_group"], {"top=red": {"calls": 3, "input_tokens": 3000, "output_tokens": 63}})

    def next_round(self, data, report, advise):
        """The analysis of round 2 of ``data`` with round 1's ``report``'s ledger (a staged artifact, as KHAI passes it)
        and the router's advice call replaced by ``advise``."""
        request = self.request(*data)
        request["options"] = {**request["options"], "round": 2, "pool_used": 0.25,
                              "previous_ledger": report["provenance"]["ledger"]}
        with mock.patch.object(routing, "AstraClient", lambda params: SimpleNamespace(advise=advise)):
            second = self.analyze(request)
        return json.loads(self.artifacts.path(second["provenance"]["ledger"]).read_text())

    def test_the_next_round_extends_the_ledger_the_last_round_saved_as_an_artifact(self):
        data = self.dataset()
        first = self.analyze(self.request(*data))
        asked = []

        def advise(groups, pool_used=None):
            asked.append((groups, pool_used))
            return {key: {"action": "generate", "reason": "flat across rounds"} for key in groups}

        ledger = self.next_round(data, first, advise)
        self.assertEqual(([entry["round"] for entry in ledger["rounds"]], ledger["latest_round"]), ([1, 2], 2))
        ((groups, pool_used),) = asked
        self.assertEqual(([group["name"] for group in groups.values()], pool_used), (["top=red"], 0.25))
        (cause,) = ledger["causes"].values()
        self.assertEqual((cause["status"], cause["suggestion"]["action"]), ("open", "generate"))

    def test_a_failed_advice_call_leaves_the_cause_without_a_suggestion_and_the_analysis_completes(self):
        data = self.dataset()
        first = self.analyze(self.request(*data))

        def advise(groups, pool_used=None):
            raise AstraError("HTTP 500: the server is down")

        with self.assertLogs("khai_data_services.ops.routing", "WARNING"):
            ledger = self.next_round(data, first, advise)
        (cause,) = ledger["causes"].values()
        self.assertEqual(cause["suggestion"], {"action": None, "source": "vlm_unusable",
                                               "reason": "the advice call failed: HTTP 500: the server is down"})

    def test_a_round_that_finds_no_weak_group_ends_well_and_keeps_the_ledger_of_the_rounds_before(self):
        snapshot, records = self.dataset()
        first = self.analyze(self.request(snapshot, records))
        repaired = deepcopy(records)
        for record in repaired:
            if record["measurement"].get("top_ids"):
                record["measurement"]["top_ids"] = record["measurement"]["gt_ids"]
        request = self.request(snapshot, repaired)
        request["options"] = {**request["options"], "round": 2, "pool_used": 0.25,
                              "previous_ledger": first["provenance"]["ledger"]}
        report = self.analyze(request)
        self.assertEqual(report["failures"], [])
        self.assertIn("no group", report["limitations"][-1])
        ledger = json.loads(self.artifacts.path(report["provenance"]["ledger"]).read_text())
        self.assertEqual([(entry["round"], list(entry["groups"])) for entry in ledger["rounds"]], [(1, ["top=red"]), (2, [])])
        (cause,) = ledger["causes"].values()
        self.assertEqual((cause["name"], cause["last_seen"], cause["checked_in_latest"]), ("top=red", 1, None))

    def test_without_verification_neither_the_vlm_nor_the_images_are_needed(self):
        _, records = self.dataset()
        report = self.analyze(self.request(None, records), verify=False)
        self.assertEqual([f["slice"] for f in report["failures"]], ["top=red"])
        self.assertEqual(FakeVlm.shown, [])

    def test_astra_needs_the_snapshot_to_verify_the_vocabulary_and_the_ranking(self):
        snapshot, records = self.dataset()
        unranked = [{**r, "measurement": {k: v for k, v in r["measurement"].items() if k not in ("top_ids", "gt_ids")}}
                    for r in records]
        no_vocab = {**self.request(snapshot, records), "options": {}}
        for request, message in ((self.request(None, records), "snapshot"), (no_vocab, "vocab_dir"),
                                 (self.request(snapshot, unranked), "trace_depth")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.analyze(request)
