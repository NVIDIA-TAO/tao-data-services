# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gap_analysis.astra_attribute: failures from attribute metadata, VLM confirmation, ranking, report shape."""
import email.message
import email.utils
import http.client
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from khai.core.cv import defaults
from khai.core.cv.vocab import Method, Module
from khai.core.errors import ProviderError
from khai.op import registry
from khai_data_services.ops import routing
from khai_data_services.ops.methods.gap_analysis.astra import astra_attribute as astra
from khai_data_services.ops.methods.gap_analysis.astra import pas_trace
from khai_data_services.ops.methods.gap_analysis.astra import astra_client
from khai_data_services.ops.methods.gap_analysis.astra.astra_client import (
    AstraClient,
    AstraError,
    AstraRateLimited,
    parse_advice,
    parse_verdicts,
    retry_after_seconds,
)

PARAMS = {**defaults.method_params("gap_analysis", "astra_attribute"), "minimum_support": 2, "verify": False}


def dataset():
    """Twelve queries asking for a red top (eight retrieve a blue one: a violation); four asking for black shoes (all retrieve
    white ones); eight asking for a hat (all satisfied). The global violation rate is 12/24."""
    rows, predictions = [], []
    images = {"red": {"top": "red"}, "blue": {"top": "blue"}, "white": {"shoes": "white"}, "black": {"shoes": "black"}, "hat": {"hat": "yes"}}
    for name, attributes in images.items():
        rows.append({"sample_id": f"img-{name}", "image_id": name, "file_name": f"{name}.jpg", "caption": f"image {name}",
                     "query_type": "gallery", "attributes": attributes, "requested": {}})
        predictions.append(None)
    for n in range(12):
        rows.append({"sample_id": f"top-{n}", "image_id": "red", "file_name": "red.jpg", "caption": f"red top {n}", "query_type": "hard",
                     "attributes": {"top": "red"}, "requested": {"top": "red"}})
        predictions.append({"top": ["blue" if n < 8 else "red"], "gt": ["red"]})
    for n in range(4):
        rows.append({"sample_id": f"shoe-{n}", "image_id": "black", "file_name": "black.jpg", "caption": f"black shoes {n}",
                     "query_type": "hard", "attributes": {"shoes": "black"}, "requested": {"shoes": "black"}})
        predictions.append({"top": ["white"], "gt": ["black"]})
    for n in range(8):
        rows.append({"sample_id": f"hat-{n}", "image_id": "hat", "file_name": "hat.jpg", "caption": f"a hat {n}", "query_type": "hard",
                     "attributes": {"hat": "yes"}, "requested": {"hat": "yes"}})
        predictions.append({"top": ["hat"], "gt": ["hat"]})
    return rows, predictions


ANSWER = {"output_text": '{"claims": [{"id": 1, "a": true, "b": false}]}'}


def http_error(status, headers=None):
    message = email.message.Message()
    for name, value in (headers or {}).items():
        message[name] = value
    return urllib.error.HTTPError("https://vlm.example/v1/responses", status, "error", message, io.BytesIO(b'{"error": "slow down"}'))


class FakeClient:
    """Confirms every violation of the ``top`` claims, refutes those of ``shoes`` (the reference does not show them)."""

    calls_made = cache_hits = 0

    def __init__(self, params, cache_path=None, seed_cache=None, api_key=None):
        FakeClient.calls_made = 0

    def verify(self, caption, claims, reference_image, retrieved_image, reference_id, retrieved_id, groups=()):
        FakeClient.calls_made += 1
        return [{"a": not claim.startswith("shoes"), "b": False, "reason": f"checked {claim}", "issue": "clear"} for claim in claims]


class StatisticsTests(unittest.TestCase):
    def test_a_query_fails_when_its_top1_image_violates_a_requested_attribute(self):
        rows, predictions = dataset()
        stats = astra.failure_records(rows, predictions, ())
        self.assertEqual((len(stats["records"]), sum(r["failed"] for r in stats["records"])), (24, 12))
        self.assertEqual((stats["n_req"][("top", "red")], stats["n_viol"][("top", "red")]), (12, 8))
        self.assertEqual(stats["n_viol"][("shoes", "black")], 4)

    def test_list_values_and_wildcards(self):
        row = {"requested": {"accessory": ["hat", "bag"], "top": None}}
        self.assertEqual(astra.requested_groups(row), [("accessory", "bag"), ("accessory", "hat")])
        self.assertEqual(astra.violated_groups(row, {"accessory": ["hat"]}), [("accessory", "bag")])
        self.assertEqual(astra.violated_groups(row, {}), [("accessory", "bag"), ("accessory", "hat")])

    def test_a_query_with_several_rows_is_satisfied_by_any_of_them(self):
        rows, predictions = dataset()
        rows.append({**rows[5], "sample_id": "top-0-alt", "requested": {"top": "blue"}})   # same caption, other metadata
        predictions.append(predictions[5])
        stats = astra.failure_records(rows, predictions, ())
        self.assertFalse(next(r for r in stats["records"] if r["sample_id"] == "top-0-alt")["failed"])


class RankingTests(unittest.TestCase):
    def test_budget_ranks_excess_violations_and_drops_groups_no_worse_than_average(self):
        stats = astra.failure_records(*dataset(), ())
        candidates = astra.candidate_groups(stats, PARAMS)
        weak, _ = astra.rank_groups(stats, PARAMS, candidates, None, len(candidates))
        self.assertEqual([g["label"] for g in weak], ["top=red", "shoes=black"])   # global rate 12/24: top 8/12 and shoes 4/4 beat it (excess 2 each, ties by queries); hat 0/8 scores zero

    def test_topk_ranks_the_violation_rate_and_keeps_k(self):
        params = {**PARAMS, "selection": "topk", "weak_group_count": 1}
        stats = astra.failure_records(*dataset(), ())
        weak, _ = astra.rank_groups(stats, params, astra.candidate_groups(stats, params), None, 1)
        self.assertEqual([g["label"] for g in weak], ["shoes=black"])

    def test_too_few_supported_groups_raise(self):
        stats = astra.failure_records(*dataset(), ())
        with self.assertRaises(ValueError):
            astra.candidate_groups(stats, {**PARAMS, "minimum_support": 100})

    def test_confirmation_rate_is_shrunk_towards_the_global_rate(self):
        stats = astra.failure_records(*dataset(), ())
        params = {**PARAMS, "verify": True}
        candidates = astra.candidate_groups(stats, params)
        tally = {("top", "red"): {"decided": 10, "confirmed": 10}, ("shoes", "black"): {"decided": 10, "confirmed": 0}}
        weak, groups = astra.rank_groups(stats, params, candidates, tally, 2)
        rate = {g["label"]: g["confirm_rate"] for g in groups}
        self.assertAlmostEqual(rate["top=red"], (10 + 5 * 0.5) / 15)
        self.assertAlmostEqual(rate["shoes=black"], (0 + 5 * 0.5) / 15)
        self.assertEqual([g["label"] for g in weak], ["top=red"])   # shoes: confirmation 0.17 < min_confirm 0.2


class MethodTests(unittest.TestCase):
    def run_method(self, params, **request):
        rows, predictions = dataset()
        identity = {"model": "m", "task_profile": "embedding.retrieval.v1", "protocol": "p"}
        method = registry.get(Module.GAP_ANALYSIS, Method.ASTRA_ATTRIBUTE)(params)
        return method.run({"rows": rows, "predictions": predictions, "images": "/images", "identity": identity, **request}, None)

    def test_registered_with_default_params(self):
        self.assertIn((Module.GAP_ANALYSIS, "astra_attribute"), registry.names(Module.GAP_ANALYSIS))
        registry.get(Module.GAP_ANALYSIS, Method.ASTRA_ATTRIBUTE)(defaults.method_params("gap_analysis", "astra_attribute"))

    def test_report_has_the_gap_report_shape_without_a_vlm(self):
        report = self.run_method(PARAMS)
        self.assertEqual((report["kind"], report["sample_count"], report["bad_sample_count"]), ("khai.gap-report", 24, 12))
        self.assertEqual([f["slice"] for f in report["failures"]], ["top=red", "shoes=black"])
        failure = report["failures"][0]
        self.assertEqual((failure["rank"], failure["support"], failure["affected_count"], len(failure["sample_ids"])), (1, 12, 8, 8))
        self.assertTrue(set(failure["sample_ids"]) <= {s["sample_id"] for s in report["samples"] if s["bad"]})
        self.assertEqual(report["summary"]["vlm"]["verified"], False)

    def test_vlm_verification_downweights_unconfirmed_groups(self):
        with mock.patch.object(astra, "AstraClient", FakeClient):
            report = self.run_method({**PARAMS, "verify": True, "min_confirm": 0.5})
        self.assertEqual([f["slice"] for f in report["failures"]], ["top=red"])   # shoes: the VLM never saw it in the reference
        self.assertEqual(report["summary"]["vlm"]["planned_calls"], FakeClient.calls_made)

    def test_the_report_carries_one_detailed_row_per_checked_claim(self):
        with mock.patch.object(astra, "AstraClient", FakeClient):
            report = self.run_method({**PARAMS, "verify": True, "min_confirm": 0.5})
        rows = report["verdicts_detailed"]
        self.assertTrue(rows)
        self.assertEqual(set(rows[0]), {"group", "caption", "cause", "a", "b", "reason", "issue", "reference_image", "retrieved_image"})
        by_group = {row["group"]: row for row in rows}
        self.assertEqual((by_group["top=red"]["cause"], by_group["top=red"]["reference_image"], by_group["top=red"]["retrieved_image"]),
                         ("model_error", "red.jpg", "blue.jpg"))
        self.assertEqual((by_group["shoes=black"]["cause"], by_group["top=red"]["reason"], by_group["top=red"]["issue"]),
                         ("reference_label", "checked top: red", "clear"))
        self.assertEqual(self.run_method(PARAMS)["verdicts_detailed"], [])   # no VLM, nothing checked

    def test_cause_of_the_two_answers(self):
        self.assertEqual([astra.cause_of(*pair) for pair in ((True, False), (True, True), (False, True), (False, False), (None, True), (True, None))],
                         ["model_error", "retrieved_label", "reference_label", "reference_label", "unverifiable", "unverifiable"])

    def test_target_rows_caps_the_report(self):
        report = self.run_method({**PARAMS, "target_rows": 6, "rows_per_group": 4})
        self.assertEqual([len(f["sample_ids"]) for f in report["failures"]], [4, 2])

    def test_a_model_that_fails_nowhere_gets_a_report_without_failures(self):
        rows, predictions = dataset()
        right = [prediction and {**prediction, "top": prediction["gt"]} for prediction in predictions]
        for verify in (False, True):
            with self.subTest(verify=verify), mock.patch.object(astra, "AstraClient", FakeClient):
                report = self.run_method({**PARAMS, "verify": verify}, rows=rows, predictions=right)
                self.assertEqual((report["sample_count"], report["bad_sample_count"], report["failures"]), (24, 0, []))
                self.assertEqual((report["summary"]["weak_groups"], report["summary"]["vlm"]["calls_made"]), ([], 0))
                self.assertIn("no group", report["limitations"][-1])

    def test_failures_that_the_vlm_does_not_confirm_make_no_weak_group(self):
        class Refutes(FakeClient):
            def verify(self, caption, claims, reference_image, retrieved_image, reference_id, retrieved_id, groups=()):
                FakeClient.calls_made += 1
                return [{"a": False, "b": False, "reason": "not in the reference", "issue": "clear"} for _ in claims]

        with mock.patch.object(astra, "AstraClient", Refutes):
            report = self.run_method({**PARAMS, "verify": True})
        self.assertEqual((report["bad_sample_count"], report["failures"]), (12, []))   # the queries still fail
        self.assertEqual({row["cause"] for row in report["verdicts_detailed"]}, {"reference_label"})
        self.assertIn("min_confirm 0.2", report["limitations"][-1])   # what decided it, to read in the report

    def test_a_report_with_failures_says_nothing_about_missing_ones(self):
        self.assertEqual(len(self.run_method(PARAMS)["limitations"]), 2)

    def test_no_predictions_raise(self):
        with self.assertRaises(ValueError):
            self.run_method(PARAMS, predictions=[None] * 20)

    def test_a_vlm_endpoint_still_rate_limiting_fails_the_job_with_a_retryable_code(self):
        class RateLimitedClient(FakeClient):
            def verify(self, caption, claims, reference_image, retrieved_image, reference_id, retrieved_id, groups=()):
                FakeClient.calls_made += 1
                if FakeClient.calls_made > 1:
                    raise AstraRateLimited("Astra VLM calls are still rate-limited (HTTP 429) after 5 retries", 5, 30.0)
                return super().verify(caption, claims, reference_image, retrieved_image, reference_id, retrieved_id)

        with mock.patch.object(astra, "AstraClient", RateLimitedClient), self.assertLogs(astra.LOG, "ERROR") as logs, \
                self.assertRaises(ProviderError) as caught:
            self.run_method({**PARAMS, "verify": True, "workers": 1})
        error = caught.exception
        self.assertEqual((error.code, error.info.retryable), ("vlm_rate_limited", True))
        self.assertEqual(dict(error.detail), {"model": PARAMS["model"], "retries": 5, "retry_after_seconds": 30.0})
        self.assertIn("still rate-limits the gap analysis", logs.output[0])


def pas_dataset(folder):
    """The ``dataset()`` of PAS eval pairs (attribute ids), its ``pas_per_query.json`` and vocabulary files in ``folder``."""
    folder = Path(folder)
    (folder / "attribute_vocab.json").write_text(json.dumps({"attributes": ["top", "shoes"], "id_to_value": {
        "top": ["red", "blue", "not visible"], "shoes": ["black", "white"]}}))
    (folder / "accessory_vocab.json").write_text(json.dumps({"id_to_value": ["hat", "bag"]}))
    images = {"red": ([0, -1], []), "blue": ([1, -1], []), "white": ([-1, 1], []), "black": ([-1, 0], []), "hat": ([-1, -1], [0])}
    key = lambda name: f"D\timages/D/{name}.jpg"   # noqa: E731
    pairs, trace = [], []

    def pair(name, caption, text_attrs, text_acc=()):
        values, accessories = images[name]
        pairs.append({"dataset": "D", "query_type": "hard", "caption": caption, "unique_name": f"{name}.jpg", "image_path": f"images/D/{name}.jpg",
                      "image_attr_values": values, "image_accessory_ids": accessories, "text_attr_values": text_attrs, "text_accessory_ids": list(text_acc)})

    for name in ("blue", "white"):   # images only retrieved, never queried: no caption
        pairs.append({**{k: v for k, v in zip(("image_attr_values", "image_accessory_ids"), images[name])}, "dataset": "D", "query_type": "gallery",
                      "caption": "", "unique_name": f"{name}.jpg", "image_path": f"images/D/{name}.jpg", "text_attr_values": [], "text_accessory_ids": []})
    for n in range(12):
        pair("red", f"red top {n}", [0, -1])
        trace.append({"dataset": "D", "query_type": "hard", "caption": f"red top {n}", "gt": [key("red")], "top": [key("blue" if n < 8 else "red")]})
    for n in range(4):
        pair("black", f"black shoes {n}", [-1, 0])
        trace.append({"dataset": "D", "query_type": "hard", "caption": f"black shoes {n}", "gt": [key("black")], "top": [key("white")]})
    for n in range(8):
        pair("hat", f"a hat {n}", [-1, -1], [0])
        trace.append({"dataset": "D", "query_type": "hard", "caption": f"a hat {n}", "gt": [key("hat")], "top": [key("hat")]})
    (folder / "pas_per_query.json").write_text(json.dumps(trace))
    return pairs, folder


class PasTraceTests(unittest.TestCase):
    def test_ids_become_labels_and_not_visible_is_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            pairs, _ = pas_dataset(folder)
            vocabulary = pas_trace.Vocabulary(folder)
            self.assertEqual(vocabulary.attributes([2, 1]), {"shoes": "white"})   # "not visible" top
            rows = pas_trace.pas_rows(pairs, vocabulary)
            hat = next(r for r in rows if r["caption"] == "a hat 0")
            self.assertEqual((hat["requested"], hat["attributes"]), ({"accessory": ["hat"]}, {"accessory": ["hat"]}))
            self.assertEqual(hat["image_id"], "D\timages/D/hat.jpg")
            self.assertEqual(len({r["sample_id"] for r in rows}), len(rows))

    def test_trace_records_are_matched_on_dataset_type_and_caption(self):
        with tempfile.TemporaryDirectory() as folder:
            pairs, _ = pas_dataset(folder)
            rows = pas_trace.pas_rows(pairs, pas_trace.Vocabulary(folder))
            found = pas_trace.trace_predictions(rows, pas_trace.load_trace(Path(folder) / pas_trace.TRACE_FILE))
            self.assertEqual(sum(f is not None for f in found), 24)
            self.assertIsNone(found[0])   # the gallery-only row was not a query
            self.assertEqual(found[2]["top"], ["D\timages/D/blue.jpg"])


class FlowTests(unittest.TestCase):
    def pack(self, params):
        from types import SimpleNamespace
        analyzer = SimpleNamespace(model_id="m", pack=SimpleNamespace(manifest={"tasks": ["embedding.retrieval.v1"]}), task=SimpleNamespace(protocol="p"),
                                   options=lambda overrides=None: dict(overrides or {}))
        choice = SimpleNamespace(name=Method.ASTRA_ATTRIBUTE, params=params)
        return SimpleNamespace(gap_analyzer=analyzer, resolved=SimpleNamespace(method=lambda module: choice),
                               evaluator=SimpleNamespace(predictions=lambda r, i: [None] * len(r), measure=lambda r, i, p: [{}] * len(r),
                                                         metrics=lambda m: {"ok": 1.0}))

    def test_analyze_reads_pas_per_query_when_the_job_names_the_method(self):
        from khai_data_services.ops import flows
        with tempfile.TemporaryDirectory() as folder:
            pairs, _ = pas_dataset(folder)
            manifest, output = Path(folder) / "rows.jsonl", Path(folder) / "out"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in pairs))
            output.mkdir()
            job = {"dataset": {"manifest": str(manifest), "images": folder},
                   "options": {"gap_options": {"trace": str(Path(folder) / "pas_per_query.json"), "vocab_dir": folder, "query_types": ["hard"]}}}
            result = flows.analyze(self.pack(PARAMS), job, output)
            report = json.loads((output / flows.GAP_REPORT).read_text())
        self.assertEqual((result["count"], [f["slice"] for f in report["failures"]]), (12, ["top=red", "shoes=black"]))

    def test_analyze_always_writes_the_detailed_verdicts_file(self):
        from khai_data_services.ops import flows
        with tempfile.TemporaryDirectory() as folder:
            pairs, _ = pas_dataset(folder)
            manifest, output = Path(folder) / "rows.jsonl", Path(folder) / "out"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in pairs))
            output.mkdir()
            job = {"dataset": {"manifest": str(manifest), "images": folder},
                   "options": {"gap_options": {"trace": str(Path(folder) / "pas_per_query.json"), "vocab_dir": folder, "query_types": ["hard"]}}}
            flows.analyze(self.pack(PARAMS), job, output)
            report = json.loads((output / flows.GAP_REPORT).read_text())
            self.assertTrue((output / flows.ASTRA_VERDICTS_DETAILED).is_file())   # verify is off here: an empty file
            self.assertEqual((output / flows.ASTRA_VERDICTS_DETAILED).read_text(), "")
            self.assertNotIn("verdicts_detailed", report)

    def test_analyze_writes_the_ledger_and_extends_the_previous_rounds_one(self):
        from khai_data_services.ops import flows
        with tempfile.TemporaryDirectory() as folder:
            pairs, _ = pas_dataset(folder)
            manifest, output = Path(folder) / "rows.jsonl", Path(folder) / "out"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in pairs))
            output.mkdir()
            options = {"trace": str(Path(folder) / "pas_per_query.json"), "vocab_dir": folder, "query_types": ["hard"]}
            job = {"dataset": {"manifest": str(manifest), "images": folder}, "options": {"gap_options": options}}
            flows.analyze(self.pack(PARAMS), job, output)
            first = json.loads((output / "root_cause_ledger.json").read_text())
            self.assertEqual((first["schema_version"], first["latest_round"], len(first["rounds"])),
                             ("khai.root-cause-ledger.v1", 1, 1))
            self.assertEqual(first["summary"], {"found": 2, "fixed": 0, "open": 2, "review": 0, "mine": 2, "generate": 0,
                              "unsuggested": 0})
            second_output = Path(folder) / "out2"
            second_output.mkdir()
            options.update(round=2, previous_ledger=str(output / "root_cause_ledger.json"))
            flows.analyze(self.pack(PARAMS), job, second_output)
            second = json.loads((second_output / "root_cause_ledger.json").read_text())
        self.assertEqual([entry["round"] for entry in second["rounds"]], [1, 2])
        self.assertEqual([cause["status"] for cause in second["causes"].values()], ["open", "open"])
        self.assertEqual([len(cause["attempts"]) for cause in second["causes"].values()], [2, 2])
        self.assertEqual(second["summary"]["unsuggested"], 2)   # verify is off: no VLM, so no suggestion for a cause with a trend

    def test_the_vocabulary_is_required(self):
        from khai_data_services.ops import flows
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "rows.jsonl"
            manifest.write_text(json.dumps({"sample_id": "a"}) + "\n")
            with self.assertRaisesRegex(ValueError, "gap_options.vocab_dir"):
                flows.analyze(self.pack(PARAMS), {"dataset": {"manifest": str(manifest), "images": folder}}, Path(folder))


class ClientTests(unittest.TestCase):
    def test_parse_advice_keeps_only_a_known_action_for_a_known_group(self):
        text = 'x {"causes": [{"id": "RC-01", "action": "generate", "reason": " flat "}, {"id": "RC-02", "action": "buy"}, {"id": "RC-9", "action": "mine"}]}'

        advice = parse_advice(text, ["RC-01", "RC-02", "RC-03"])

        self.assertEqual(advice["RC-01"], {"action": "generate", "reason": "flat"})
        self.assertEqual(advice["RC-02"], {"action": None, "reason": ""})   # not an action
        self.assertEqual(advice["RC-03"], {"action": None, "reason": ""})   # not answered
        self.assertNotIn("RC-9", advice)
        self.assertEqual(parse_advice("not json", ["RC-01"]), {"RC-01": {"action": None, "reason": ""}})

    def test_advise_has_its_own_output_budget_not_the_verdicts(self):
        """Regression (real run, round 8): the router's answer for 31 causes at once did not fit the verdicts' 1024 tokens."""
        client = AstraClient({**PARAMS, "max_output_tokens": 1024, "advice_max_output_tokens": 6000}, api_key="k")
        with mock.patch.object(AstraClient, "_post", return_value={"output_text": "{}"}) as post:
            client.advise({"RC-01": {"name": "bottom color=grey", "rates": [(1, 0.4), (2, 0.2)]}})
        self.assertEqual(post.call_args.args[0]["max_output_tokens"], 6000)

    def test_advise_sends_the_rates_as_text_only_and_returns_the_answer(self):
        reply = {"output_text": '{"causes": [{"id": "RC-01", "action": "mine", "reason": "fell"}]}'}
        client = AstraClient(PARAMS, api_key="k")
        with mock.patch.object(AstraClient, "_post", return_value=reply) as post:
            advice = client.advise({"RC-01": {"name": "bottom color=grey", "rates": [(1, 0.4), (2, 0.2)]}})

        self.assertEqual(advice, {"RC-01": {"action": "mine", "reason": "fell"}})
        content = post.call_args.args[0]["input"][0]["content"]
        self.assertEqual([part["type"] for part in content], ["input_text"])   # no image
        self.assertIn("RC-01. bottom color=grey: round 1: 0.400, round 2: 0.200", content[0]["text"])

    def test_the_flows_ledger_holds_sdg_back_until_the_pool_is_used_enough(self):
        from khai_data_services.ops import flows
        group = {"slice": "g=1", "support": 10, "affected_count": 5, "affected_fraction": 0.5,
                 "vlm": {"decided": 5, "confirmed": 4, "confirm_rate": 0.8}}
        report = {"failures": [group], "summary": {}}
        with tempfile.TemporaryDirectory() as folder:
            saved = Path(folder) / "ledger.json"
            saved.write_text(json.dumps(flows.router.build(report, 1)))
            answer = {"RC-01": {"action": "generate", "reason": "flat"}}
            options = {"previous_ledger": str(saved), "sdg_min_pool_used": 0.4}
            with mock.patch.object(AstraClient, "advise", return_value=answer) as advise:
                held = routing.route(report, [], 2, {**PARAMS, "verify": True}, {**options, "pool_used": 0.3})
                open_ = routing.route(report, [], 2, {**PARAMS, "verify": True}, {**options, "pool_used": 0.45})
        self.assertEqual(held["causes"]["RC-01"]["suggestion"]["source"], "pool_below_threshold")
        self.assertEqual(open_["causes"]["RC-01"]["suggestion"]["action"], "generate")
        self.assertEqual(advise.call_count, 1)
        self.assertEqual(advise.call_args.kwargs["pool_used"], 0.45)

    def test_the_flows_ledger_asks_the_vlm_only_when_it_verifies_and_a_cause_has_a_trend(self):
        from khai_data_services.ops import flows
        failure_group = {"slice": "g=1", "support": 10, "affected_count": 5, "affected_fraction": 0.5,
                         "vlm": {"decided": 5, "confirmed": 4, "confirm_rate": 0.8}}
        report = {"failures": [failure_group], "summary": {}}
        previous = flows.router.build(report, 1)
        with tempfile.TemporaryDirectory() as folder:
            saved = Path(folder) / "ledger.json"
            saved.write_text(json.dumps(previous))
            options = {"previous_ledger": str(saved)}
            answer = {"RC-01": {"action": "generate", "reason": "flat"}}
            with mock.patch.object(AstraClient, "advise", return_value=answer) as advise:
                asked = routing.route(report, [], 2, {**PARAMS, "verify": True}, options)
                skipped = routing.route(report, [], 2, {**PARAMS, "verify": False}, options)
                first = routing.route(report, [], 1, {**PARAMS, "verify": True}, {})
        self.assertEqual(advise.call_count, 1)
        self.assertEqual(asked["causes"]["RC-01"]["suggestion"]["action"], "generate")
        self.assertIsNone(skipped["causes"]["RC-01"]["suggestion"])   # no VLM: no suggestion, never a guess
        self.assertEqual(first["causes"]["RC-01"]["suggestion"]["source"], "first_round")

    def test_parse_verdicts_leaves_malformed_answers_undecided(self):
        self.assertEqual(parse_verdicts('{"claims": [{"id": 2, "a": true, "b": "no"}]}', 2),
                         [{"a": None, "b": None, "reason": "", "issue": "other"}, {"a": True, "b": None, "reason": "", "issue": "other"}])
        self.assertEqual(parse_verdicts("not json", 1), [{"a": None, "b": None, "reason": "", "issue": "other"}])

    def test_parse_verdicts_keeps_the_reason_and_a_known_issue(self):
        text = json.dumps({"claims": [{"id": 1, "a": True, "b": False, "reason": " dark blue vs light grey ", "issue": "low_quality"},
                                      {"id": 2, "a": True, "b": True, "reason": "x" * 900, "issue": "weird"}]})
        first, second = parse_verdicts(text, 2)
        self.assertEqual((first["reason"], first["issue"]), ("dark blue vs light grey", "low_quality"))
        self.assertEqual((len(second["reason"]), second["issue"]), (400, "other"))

    def test_cache_is_reused_and_the_key_never_stored(self):
        params = {**PARAMS, "api_key_env": "ASTRA_TEST_KEY"}
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "verdicts.jsonl"
            client = AstraClient(params, cache, api_key="secret-key")
            payload = {"output_text": '{"claims": [{"id": 1, "a": true, "b": false}]}'}
            with mock.patch.object(AstraClient, "_post", return_value=payload), mock.patch("khai_data_services.ops.methods.gap_analysis.astra.astra_client.image_data_url", return_value="data:"):
                first = client.verify("c", ["top: red"], "a.jpg", "b.jpg", "a", "b")
            again = AstraClient(params, cache, api_key="secret-key").verify("c", ["top: red"], "a.jpg", "b.jpg", "a", "b")
            self.assertEqual((first, again), ([{"a": True, "b": False, "reason": "", "issue": "other"}], [{"a": True, "b": False, "reason": "", "issue": "other"}]))
            self.assertNotIn("secret-key", cache.read_text())
            self.assertEqual(len(cache.read_text().splitlines()), 1)

    def _client_calls(self, *outcomes):
        """verify() over a ``_post`` that raises or returns ``outcomes`` in order; the waits it slept and its logs."""
        replies, sleeps = list(outcomes), []

        def post(_, body):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        client = AstraClient({**PARAMS, "api_key_env": "ASTRA_TEST_KEY"}, api_key="secret-key")
        with mock.patch.object(AstraClient, "_post", post), mock.patch.object(astra_client, "image_data_url", return_value="data:"), \
                mock.patch.object(astra_client.time, "sleep", sleeps.append), mock.patch.object(astra_client.random, "random", return_value=0.0), \
                self.assertLogs(astra_client.LOG, "WARNING") as logs:
            try:
                result = client.verify("c", ["top: red"], "a.jpg", "b.jpg", "a", "b")
            except AstraError as error:
                result = error
        return result, sleeps, logs.output

    def test_a_rate_limited_call_waits_the_endpoints_retry_after_then_succeeds(self):
        verdicts, sleeps, logs = self._client_calls(http_error(429, {"Retry-After": "7"}), ANSWER)
        self.assertEqual((verdicts, sleeps), ([{"a": True, "b": False, "reason": "", "issue": "other"}], [7.0]))
        self.assertIn("got HTTP 429: retry 1 of 5 in 7.0 s (Retry-After)", logs[0])

    def test_without_a_retry_after_the_wait_doubles(self):
        verdicts, sleeps, _ = self._client_calls(http_error(503), http_error(429), http_error(502), ANSWER)
        self.assertEqual((verdicts, sleeps), ([{"a": True, "b": False, "reason": "", "issue": "other"}], [1.0, 2.0, 4.0]))

    def test_a_call_still_rate_limited_after_five_retries_raises_rate_limited(self):
        error, sleeps, logs = self._client_calls(*(http_error(429) for _ in range(6)))
        self.assertIsInstance(error, AstraRateLimited)
        self.assertEqual((error.retries, error.retry_after, sleeps), (5, None, [1.0, 2.0, 4.0, 8.0, 16.0]))
        self.assertIn("still failed with HTTP 429 after 5 retries: giving up", logs[-1])

    def test_a_retry_after_longer_than_ten_minutes_ends_the_retries_at_once(self):
        error, sleeps, _ = self._client_calls(http_error(429, {"Retry-After": "3600"}))
        self.assertIsInstance(error, AstraRateLimited)
        self.assertEqual((error.retries, error.retry_after, sleeps), (0, 3600.0, []))

    def test_other_failures_end_with_an_astra_error_not_a_rate_limit(self):
        error, sleeps, _ = self._client_calls(http_error(400))
        self.assertEqual((type(error), sleeps), (AstraError, []))
        error, sleeps, _ = self._client_calls(*(http_error(500) for _ in range(6)))
        self.assertEqual((type(error), len(sleeps)), (AstraError, 5))

    def test_a_connection_dropped_after_the_request_is_retried_like_an_unreachable_endpoint(self):
        """Regression: http.client.RemoteDisconnected (the endpoint closed the connection without a reply) used to escape
        the retries and end the whole analysis; so did a reset connection and a reply cut short."""
        dropped = (http.client.RemoteDisconnected("Remote end closed connection without response"),
                   ConnectionResetError(104, "Connection reset by peer"), http.client.IncompleteRead(b"{"))
        verdicts, sleeps, logs = self._client_calls(*dropped, ANSWER)
        self.assertEqual((verdicts, sleeps), ([{"a": True, "b": False, "reason": "", "issue": "other"}], [1.0, 2.0, 4.0]))
        self.assertIn("got RemoteDisconnected: retry 1 of 5", logs[0])

    def test_a_connection_dropped_on_every_retry_ends_with_an_astra_error(self):
        error, sleeps, _ = self._client_calls(*(http.client.RemoteDisconnected("closed") for _ in range(6)))
        self.assertEqual((type(error), len(sleeps)), (AstraError, 5))   # counted as one failed call by the analysis

    def test_a_dropped_connection_during_the_advice_call_leaves_the_round_without_advice(self):
        """The router's advice call goes through the same retries; once they are spent, the round mines (no suggestion)."""
        client = AstraClient({**PARAMS, "api_key_env": "ASTRA_TEST_KEY"}, api_key="k")
        with mock.patch.object(AstraClient, "_post", side_effect=http.client.RemoteDisconnected("closed")), \
                mock.patch.object(astra_client.time, "sleep"), self.assertRaises(AstraError):
            client.advise({"RC-01": {"name": "top=red", "rates": [(1, 0.4), (2, 0.3)]}})

    def test_retry_after_is_seconds_or_an_http_date(self):
        now = 1_800_000_000.0
        self.assertEqual(retry_after_seconds("12", now), 12.0)
        self.assertEqual(retry_after_seconds(email.utils.formatdate(now + 30, usegmt=True), now), 30.0)
        self.assertEqual(retry_after_seconds(email.utils.formatdate(now - 30, usegmt=True), now), 0.0)
        for value in (None, "-1", "soon", "90000"):
            self.assertIsNone(retry_after_seconds(value, now))

    def test_the_key_goes_as_a_bearer_token_and_without_one_no_authorization_header_is_sent(self):
        """An endpoint that needs no key (khai gives its Jobs none) is asked without an Authorization header."""
        sent = []

        def urlopen(request, timeout):
            sent.append(request.get_header("Authorization"))
            return io.BytesIO(json.dumps({"output_text": json.dumps({"claims": [{"id": 1, "a": True, "b": False}]})}).encode())

        keyless = {**PARAMS, "api_key_env": "ASTRA_UNSET_KEY_FOR_TEST"}
        with mock.patch.object(astra_client.urllib.request, "urlopen", urlopen), \
                mock.patch.object(astra_client, "image_data_url", return_value="data:"):
            for client in (AstraClient(keyless), AstraClient(keyless, api_key="secret-key")):
                self.assertEqual(client.verify("c", ["top: red"], "a.jpg", "b.jpg", "a", "b"), [{"a": True, "b": False, "reason": "", "issue": "other"}])
        self.assertEqual(sent, [None, "Bearer secret-key"])

    def test_each_image_names_its_detail(self):
        """The API reference requires an image's ``detail``, and a vLLM build refuses an image without it (HTTP 400)."""
        bodies = []

        def urlopen(request, timeout):
            bodies.append(json.loads(request.data))
            return io.BytesIO(json.dumps({"output_text": json.dumps({"claims": [{"id": 1, "a": True, "b": False}]})}).encode())

        with mock.patch.object(astra_client.urllib.request, "urlopen", urlopen), \
                mock.patch.object(astra_client, "image_data_url", return_value="data:"):
            AstraClient({**PARAMS, "api_key_env": "ASTRA_UNSET_KEY_FOR_TEST"}).verify("c", ["top: red"], "a.jpg", "b.jpg", "a", "b")
        images = [part for part in bodies[0]["input"][0]["content"] if part["type"] == "input_image"]
        self.assertEqual([(part["image_url"], part["detail"]) for part in images], [("data:", "auto")] * 2)

    def test_an_endpoint_that_wants_a_key_refuses_a_call_without_one_and_says_so(self):
        client = AstraClient({**PARAMS, "api_key_env": "ASTRA_UNSET_KEY_FOR_TEST"})
        with mock.patch.object(AstraClient, "_post", side_effect=http_error(401)), \
                mock.patch.object(astra_client, "image_data_url", return_value="data:"), self.assertRaises(AstraError) as refused:
            client.verify("c", ["top: red"], "a.jpg", "b.jpg", "a", "b")
        self.assertIn("HTTP 401 for a call without a key (ASTRA_UNSET_KEY_FOR_TEST is empty", str(refused.exception))


if __name__ == "__main__":
    unittest.main()
