# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gap_analysis.astra_attribute: failures from attribute metadata, VLM confirmation, ranking, report shape."""
import email.message
import email.utils
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from khai.core.cv.vocab import ArtifactSchema
from khai.core.errors import ProviderError
from khai.op import registry
from khai.op.jobs.jobs import JobArtifacts
from khai_data_services.ops import analysis
from khai_data_services.ops.methods.gap_analysis.astra import astra_attribute as astra
from khai_data_services.ops.methods.gap_analysis.astra import astra_client
from khai_data_services.ops.methods.gap_analysis.astra.astra_client import (
    AstraClient,
    AstraError,
    AstraRateLimited,
    parse_verdicts,
    retry_after_seconds,
)
from khai_data_services.ops.modules import Module

PARAMS = {**astra.AstraAttribute.defaults, "minimum_support": 2, "verify": False}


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

    def verify(self, caption, claims, reference_image, retrieved_image, reference_id, retrieved_id):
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
        method = registry.get(Module.GAP_ANALYSIS, "astra_attribute")(params)
        return method.run({"rows": rows, "predictions": predictions, "images": "/images", "identity": identity, **request}, None)

    def test_registered_with_default_params(self):
        self.assertIn((Module.GAP_ANALYSIS, "astra_attribute"), registry.names(Module.GAP_ANALYSIS))
        registry.get(Module.GAP_ANALYSIS, "astra_attribute")(astra.AstraAttribute.defaults)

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

    def test_no_predictions_raise(self):
        with self.assertRaises(ValueError):
            self.run_method(PARAMS, predictions=[None] * 20)

    def test_a_vlm_endpoint_still_rate_limiting_fails_the_job_with_a_retryable_code(self):
        class RateLimitedClient(FakeClient):
            def verify(self, caption, claims, reference_image, retrieved_image, reference_id, retrieved_id):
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


class ClientTests(unittest.TestCase):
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


class VocabSourceTests(unittest.TestCase):
    """``astra_vocab``: the method's ``vocab_dir`` param wins; else the analysed dataset's snapshot folder."""

    def _context(self, directory):
        return SimpleNamespace(artifacts=JobArtifacts(Path(directory) / "inputs", Path(directory) / "outputs"),
                               workspace=Path(directory) / "workspace")

    def test_the_method_params_vocab_dir_wins(self):
        with tempfile.TemporaryDirectory() as directory:
            context = self._context(directory)
            request = {"options": {}, "context": {}}
            self.assertEqual(analysis.astra_vocab(request, context, "/model/vocab"), Path("/model/vocab"))

    def test_the_vocabularies_fall_back_to_the_analysed_datasets_snapshot_folder(self):
        """A snapshot of a dataset folder holding ``*_vocab.json`` sidecars serves them: no model config needed."""
        with tempfile.TemporaryDirectory() as directory:
            context = self._context(directory)
            files = {}
            for name in analysis.VOCAB_FILES:
                source = Path(directory) / name
                source.write_text(json.dumps({"id_to_value": []}))
                files[name] = context.artifacts.put_file(source, ArtifactSchema.DATASET_FILE)
            snapshot = context.artifacts.put_json(
                {"schema_version": 1, "role": "proxy", "format": "pas.retrieval.v1",
                 "manifest": "annotations.jsonl", "files": files}, ArtifactSchema.DATASET)
            request = {"options": {}, "context": {"snapshot": snapshot}}
            folder = analysis.astra_vocab(request, context, None)
            self.assertEqual({path.name for path in folder.iterdir()}, set(analysis.VOCAB_FILES))
            self.assertEqual((folder / "attribute_vocab.json").resolve(),
                             context.artifacts.path(files["attribute_vocab.json"]))

    def test_missing_vocabularies_name_both_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            context = self._context(directory)
            request = {"options": {}, "context": {}}
            with self.assertRaises(ValueError) as missing:
                analysis.astra_vocab(request, context, None)
            message = str(missing.exception)
            self.assertIn("vocab_dir", message)
            self.assertIn("attribute_vocab.json", message)
            self.assertIn("accessory_vocab.json", message)


if __name__ == "__main__":
    unittest.main()
