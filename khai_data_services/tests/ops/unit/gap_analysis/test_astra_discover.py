# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gap_analysis.astra_discover: VLM-defined failure types, their report shape, the taxonomy carried by the ledger, the
analyze flow's files, and the client's cache. The VLM is a fake that answers from the prompt."""
import http.client
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from khai.core.cv import defaults
from khai.core.cv.vocab import Method, Module
from khai.op import registry, tasks
from khai.op.components.data import write_jsonl
from khai.op.context import ScoringContext

from khai_data_services.ops import flows, routing
from khai_data_services.ops.methods.gap_analysis.astra import astra_discover, discover, router
from khai_data_services.ops.methods.gap_analysis.astra.astra_client import AstraError
from support import resolved

PARAMS = {**defaults.method_params("gap_analysis", "astra_discover"), "samples": 40, "assign_batch": 5, "workers": 2,
          "rows_per_type": 6, "task_groups_per_type": 1}
TYPES = {"types": [{"id": "T1", "name": "Colour confusion", "definition": "a garment of another colour", "labels": []},
                   {"id": "T2", "name": "Suspected label error", "definition": "the labels look wrong", "labels": []}]}


class FakeVlm:
    """Answers a describe call from the caption (red top: a model error of colour; black shoes: a label error; anything
    else: unclear), a consolidate call with ``TYPES`` and an assign call from each failure's label. Counts its calls."""

    def __init__(self):
        self.calls = Counter()

    def __call__(self, client, prompt, images=(), long=False, what="", max_retries=0):
        task = prompt.split("\n", 1)[0]
        self.calls[task] += 1
        if task == "TASK: describe":
            caption = prompt.split("Context: ", 1)[1].split("\n", 1)[0]
            if "red top" in caption:
                return json.dumps({"label": "confuses red and blue", "what_went_wrong": "blue top", "cause": "model_error",
                                   "factors": ["similar_colors"]})
            if "black shoes" in caption:
                return json.dumps({"label": "shoe label looks wrong", "what_went_wrong": "shoes", "cause": "label_error",
                                   "factors": []})
            return json.dumps({"label": "cannot tell", "what_went_wrong": "?", "cause": "unclear", "factors": []})
        if task == "TASK: consolidate":
            return json.dumps(TYPES)
        if task == "TASK: assign":
            lines = [line for line in prompt.split("\n") if " | " in line and not line.startswith("For each")]
            answer = []
            for line in lines:
                sample_id, label = line.split(" | ")[:2]
                answer.append({"id": sample_id, "type": "T1" if "red" in label else "T2" if "shoe" in label else "T9"})
            return json.dumps({"assignments": answer})
        raise AssertionError(task)



def dataset():
    """Gallery images red / blue / white / black / hat, and 24 queries: 12 ask for a red top (8 get the blue one), 4 for
    black shoes (all get white ones), 8 for a hat (all satisfied)."""
    rows, predictions = [], []
    images = {"red": {"top": "red"}, "blue": {"top": "blue"}, "white": {"shoes": "white"}, "black": {"shoes": "black"},
              "hat": {"hat": "yes"}}
    for name, attributes in images.items():
        rows.append({"sample_id": f"img-{name}", "image_id": name, "file_name": f"{name}.jpg", "caption": f"image {name}",
                     "query_type": "gallery", "attributes": attributes, "requested": {}})
        predictions.append(None)
    for n in range(12):
        rows.append({"sample_id": f"top-{n}", "image_id": "red", "file_name": "red.jpg", "caption": f"red top {n}",
                     "query_type": "hard", "attributes": {"top": "red"}, "requested": {"top": "red"}})
        predictions.append({"top": ["blue" if n < 8 else "red"], "gt": ["red"]})
    for n in range(4):
        rows.append({"sample_id": f"shoe-{n}", "image_id": "black", "file_name": "black.jpg", "caption": f"black shoes {n}",
                     "query_type": "hard", "attributes": {"shoes": "black"}, "requested": {"shoes": "black"}})
        predictions.append({"top": ["white"], "gt": ["black"]})
    for n in range(8):
        rows.append({"sample_id": f"hat-{n}", "image_id": "hat", "file_name": "hat.jpg", "caption": f"a hat {n}",
                     "query_type": "hard", "attributes": {"hat": "yes"}, "requested": {"hat": "yes"}})
        predictions.append({"top": ["hat"], "gt": ["hat"]})
    return rows, predictions


def run(params=None, taxonomy=None, vlm=None):
    rows, predictions = dataset()
    vlm = vlm or FakeVlm()
    method = registry.get(Module.GAP_ANALYSIS, Method.ASTRA_DISCOVER)({**PARAMS, **(params or {})})
    request = {"rows": rows, "predictions": predictions, "images": "/nowhere", "query_types": ["hard"], "taxonomy": taxonomy,
               "identity": {"model": "m", "task_profile": "embedding.retrieval.v1", "protocol": "p"}}
    with mock.patch.object(discover.DiscoverClient, "ask", autospec=True, side_effect=vlm):
        return method.run(request, None), vlm


class StepTests(unittest.TestCase):
    def test_the_sample_takes_turns_over_the_strata(self):
        records = [{"sample_id": f"{d}-{n}", "key": (d, "hard", f"c{n}"), "failed": True} for d in ("A", "B") for n in range(5)]
        records += [{"sample_id": "B-ok", "key": ("B", "hard", "ok"), "failed": False}]
        chosen = discover.sample_failures(records, 4, "seed")
        self.assertEqual(sorted(discover.stratum(r) for r in chosen), ["A / hard"] * 2 + ["B / hard"] * 2)
        self.assertEqual(chosen, discover.sample_failures(records, 4, "seed"))   # the seed fixes it
        self.assertEqual(len(discover.sample_failures(records, 99, "seed")), 10)   # never a satisfied query

    def test_a_description_that_is_not_json_is_unclear_and_unparsed(self):
        self.assertEqual(discover.parse_description("no json")["cause"], "unclear")
        self.assertFalse(discover.parse_description("no json")["parsed"])
        parsed = discover.parse_description('{"label": " Mixes  UP colours ", "cause": "model_error", "factors": ["dark", "x"]}')
        self.assertEqual((parsed["label"], parsed["cause"], parsed["factors"]), ("mixes up colours", "model_error", ["dark"]))

    def test_a_taxonomy_needs_types_with_distinct_names_and_other_is_implicit(self):
        types = discover.parse_taxonomy(json.dumps({"types": [{"id": "T1", "name": "A"}, {"name": "Other"}, {"id": "NEW", "name": "B"}]}))
        self.assertEqual([(t["id"], t["name"]) for t in types], [("T1", "A"), ("T3", "B")])
        with self.assertRaisesRegex(ValueError, "no failure type"):
            discover.parse_taxonomy('{"types": []}')
        with self.assertRaisesRegex(ValueError, "alike"):
            discover.parse_taxonomy(json.dumps({"types": [{"name": "A"}, {"name": "A"}]}))

    def test_an_assignment_to_an_unknown_or_missing_type_is_other(self):
        found = discover.parse_assign('{"assignments": [{"id": "a", "type": "t1"}, {"id": "b", "type": "T7"}]}', {"T1", "OTHER"},
                                      {"a", "b", "c"})
        self.assertEqual(found, {"a": "T1", "b": "OTHER", "c": "OTHER"})

    def test_the_action_sends_label_errors_and_unclear_types_to_a_person(self):
        self.assertEqual(discover.action_of({"model_error": 3, "label_error": 1, "unclear": 0}, 4, PARAMS), "mine")
        self.assertEqual(discover.action_of({"model_error": 2, "label_error": 2, "unclear": 0}, 4, PARAMS), "review_labels")
        self.assertEqual(discover.action_of({"model_error": 1, "label_error": 1, "unclear": 2}, 4, PARAMS), "check_visibility")


class ReportTests(unittest.TestCase):
    def test_each_type_is_a_failure_group_of_the_declared_kind_and_label_errors_are_not_mined(self):
        report, vlm = run()
        self.assertEqual(vlm.calls, Counter({"TASK: describe": 12, "TASK: consolidate": 1, "TASK: assign": 3}))
        types = {t["slice"]: t for t in report["types"]}
        self.assertEqual(set(types), {"Colour confusion", "Suspected label error"})
        self.assertEqual({t["kind"] for t in report["types"]}, {"attribute.violation"})   # the kind the route step routes
        colour, labels = types["Colour confusion"], types["Suspected label error"]
        self.assertEqual((colour["discover"]["count"], colour["affected_count"], colour["support"]), (8, 8, 24))
        self.assertEqual((colour["vlm"]["confirmed"], colour["vlm"]["confirm_rate"]), (8, 1.0))
        self.assertNotIn("gap_action", colour)
        self.assertEqual(labels["gap_action"], "review_labels")
        self.assertEqual([f["slice"] for f in report["failures"]], ["Colour confusion"])   # only the types to mine
        self.assertEqual(report["failures"][0]["rank"], 1)
        self.assertEqual(colour["discover"]["task_groups"], {"top=red": 8})
        self.assertEqual(report["set_aside"], [])
        self.assertEqual((report["summary"]["described"], report["summary"]["failed_queries"]), (12, 12))
        self.assertFalse(report["summary"]["taxonomy_reused"])
        found = report[astra_discover.DISCOVER_KEY]
        self.assertEqual((len(found["descriptions"]), [t["name"] for t in found["taxonomy"]["types"]]),
                         (12, ["Colour confusion", "Suspected label error"]))
        described = {s["sample_id"]: s["slices"].get("discover") for s in report["samples"]}
        self.assertEqual((described["top-0"], described["hat-0"]), (["Colour confusion"], None))

    def test_a_type_mines_its_described_queries_then_those_failing_its_main_groups(self):
        report, _ = run({"samples": 3, "rows_per_type": 5})
        colour = next(t for t in report["types"] if t["slice"] == "Colour confusion")
        described = colour["discover"]["count"]
        self.assertEqual(len(colour["sample_ids"]), 5)
        self.assertTrue(all(s.startswith("top-") for s in colour["sample_ids"]))   # every one fails top=red
        self.assertEqual(len(set(colour["sample_ids"])), 5)
        self.assertGreater(len(colour["sample_ids"]), described)

    def test_a_reused_taxonomy_skips_the_consolidation_and_keeps_the_names(self):
        report, vlm = run(taxonomy={"types": [{"id": "T1", "name": "Colour confusion", "definition": "d"}]})
        self.assertEqual(vlm.calls["TASK: consolidate"], 0)
        self.assertTrue(report["summary"]["taxonomy_reused"])
        self.assertEqual([t["slice"] for t in report["types"]], ["Colour confusion"])
        self.assertEqual(sorted(s["id"] for s in report["set_aside"]), ["OTHER"])   # shoes: T2 is not in it: no stable identity

    def test_too_many_failed_describe_calls_stop_the_analysis(self):
        class Broken(FakeVlm):
            """The first describe call answers (it runs alone, to surface a key or model problem); the rest fail."""
            def __call__(self, client, prompt, *args, **kwargs):
                if prompt.startswith("TASK: describe") and self.calls["TASK: describe"] >= 1:
                    raise AstraError("HTTP 500")
                return super().__call__(client, prompt, *args, **kwargs)
        with self.assertRaisesRegex(AstraError, "describe calls failed"):
            run(vlm=Broken())

    def test_the_first_describe_call_fails_alone_before_the_fan_out(self):
        class Refused(FakeVlm):
            def __call__(self, client, prompt, *args, **kwargs):
                self.calls[prompt.split("\n", 1)[0]] += 1
                raise AstraError("HTTP 401: no key")
        vlm = Refused()
        with self.assertRaisesRegex(AstraError, "401"):
            run(vlm=vlm)
        self.assertEqual(vlm.calls["TASK: describe"], 1)


class LedgerTests(unittest.TestCase):
    def test_the_ledger_carries_the_taxonomy_and_the_next_round_reuses_it(self):
        first, _ = run()
        found = first.pop(astra_discover.DISCOVER_KEY)
        ledger = routing.route_types(first, 1, PARAMS, {}, found["taxonomy"])
        self.assertEqual(ledger["taxonomy"]["types"][0]["name"], "Colour confusion")
        causes = {c["name"]: c for c in ledger["causes"].values()}
        self.assertEqual((causes["Colour confusion"]["status"], causes["Suspected label error"]["status"]), ("open", "review"))
        with tempfile.TemporaryDirectory() as folder:
            saved = Path(folder) / router.LEDGER_FILE
            saved.write_text(json.dumps(ledger))
            options = {"previous_ledger": str(saved), "round": 2}
            self.assertEqual(routing.previous_taxonomy(options), ledger["taxonomy"])
            second, vlm = run(taxonomy=routing.previous_taxonomy(options))
            second.pop(astra_discover.DISCOVER_KEY)
            with mock.patch.object(routing.AstraClient, "advise", return_value={}) as advise:
                after = routing.route_types(second, 2, PARAMS, options, ledger["taxonomy"])
        self.assertEqual(vlm.calls["TASK: consolidate"], 0)
        self.assertEqual({c["name"]: k for k, c in after["causes"].items()}, {c["name"]: k for k, c in ledger["causes"].items()})
        self.assertEqual(len(next(c for c in after["causes"].values() if c["name"] == "Colour confusion")["attempts"]), 2)
        advise.assert_called_once()   # round 2: the open cause has a trend, so the router asks the VLM
        self.assertIsNone(routing.previous_taxonomy({}))


class GenerateGroupTests(unittest.TestCase):
    """Phase 2: a failure type is made by SDG through the attribute groups its queries violate, which the report gives
    per type (``task_groups``) and the ledger keeps per round, where the router's round choice reads them."""

    def test_each_type_and_its_ledger_attempt_carry_the_attribute_groups_most_frequent_first(self):
        report, _ = run()
        colour = next(t for t in report["types"] if t["slice"] == "Colour confusion")
        self.assertEqual(colour["task_groups"], ["top=red"])
        ledger = routing.route_types(report, 1, PARAMS, {}, report[astra_discover.DISCOVER_KEY]["taxonomy"])
        attempts = {c["name"]: c["attempts"][-1] for c in ledger["causes"].values()}
        self.assertEqual(attempts["Colour confusion"]["task_groups"], ["top=red"])
        self.assertEqual(attempts["Suspected label error"]["task_groups"], ["shoes=black"])

    def test_an_attribute_group_attempt_has_no_task_groups(self):
        failure = {"slice": "top=red", "support": 10, "affected_count": 2, "affected_fraction": 0.2,
                   "vlm": {"decided": 2, "confirmed": 1, "confirm_rate": 0.5}}
        self.assertNotIn("task_groups", router.attempt_of(failure, 1))

    def test_the_harness_round_choice_generates_for_a_type_through_its_groups(self):
        """The real ledger of two rounds, read by KHAI's own round choice: a rule of its skill ``data-gear/route``."""
        from khai.harness.skills import SKILLS_ROOT
        from khai.harness.workflow.skill_code import SkillCode
        from khai.harness.workflow.skills import SkillFolders
        round_choice = SkillCode(SkillFolders(SKILLS_ROOT)).get("data-gear/route", "scripts/routing.py:round_choice")
        first, _ = run()
        taxonomy = first.pop(astra_discover.DISCOVER_KEY)["taxonomy"]
        ledger = routing.route_types(first, 1, PARAMS, {}, taxonomy)
        second, _ = run(taxonomy=taxonomy)
        second.pop(astra_discover.DISCOVER_KEY)
        advice = {key: {"action": "generate", "reason": "stalled"} for key in ledger["causes"]}
        with mock.patch.object(routing.AstraClient, "advise", return_value=advice):
            after = routing.route_types(second, 2, PARAMS, {"previous_ledger": ledger}, taxonomy)
        choice, failures = round_choice(second, after, {"top=red", "hat=yes"}, can_generate=True)
        self.assertEqual(choice["causes"], [{"cause": "RC-01", "name": "top=red", "failures": 8,
                                             "cause_name": "Colour confusion"}])
        self.assertEqual([f["slice"] for f in failures], ["Colour confusion"])   # the label-error type is not
        # generated for: it is a cause under review, and mining never had it (report["failures"])


class ClientTests(unittest.TestCase):
    def test_replies_are_cached_and_an_empty_reply_is_an_error_never_cached(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "cache.jsonl"
            client = discover.DiscoverClient(PARAMS, cache, api_key="")
            with mock.patch.object(client, "_post", return_value={"output_text": "hello"}) as post:
                self.assertEqual(client.ask("TASK: assign\nx", long=True), "hello")
                self.assertEqual(client.ask("TASK: assign\nx", long=True), "hello")
            self.assertEqual((post.call_count, client.calls_made, client.cache_hits), (1, 1, 1))
            self.assertEqual(post.call_args[0][0]["max_output_tokens"], PARAMS["text_max_output_tokens"])
            again = discover.DiscoverClient(PARAMS, cache, api_key="")
            with mock.patch.object(again, "_post", return_value={"output_text": ""}):
                self.assertEqual(again.ask("TASK: assign\nx", long=True), "hello")   # from the file
                with self.assertRaisesRegex(AstraError, "empty reply"):
                    again.ask("TASK: assign\ny", long=True)
            self.assertEqual(len(cache.read_text().splitlines()), 1)


class DroppedConnectionTests(unittest.TestCase):
    """Regression (round 8 of the astra-discover-recipe run): a describe call whose connection the endpoint dropped
    ended the whole analysis instead of being retried."""

    def test_a_dropped_connection_is_retried_and_the_reply_kept(self):
        client = discover.DiscoverClient(PARAMS, api_key="")
        replies = [http.client.RemoteDisconnected("closed"), ConnectionResetError(104, "reset"), {"output_text": "ok"}]
        with mock.patch.object(client, "_post", side_effect=replies), \
                mock.patch("khai_data_services.ops.methods.gap_analysis.astra.astra_client.time.sleep") as sleep:
            self.assertEqual(client.ask("TASK: assign\nx", long=True), "ok")
        self.assertEqual((sleep.call_count, client.calls_made), (2, 1))

    def test_a_describe_call_that_keeps_failing_is_one_failed_call_not_the_end_of_the_analysis(self):
        failing = {"top-3"}   # one sampled query whose connection drops on every retry

        def ask(client, prompt, images=(), long=False, what="", max_retries=0):
            if what.startswith("describe ") and what.split(" ", 1)[1] in failing:
                raise AstraError("Astra call failed after 5 retries: RemoteDisconnected: closed")
            return FakeVlm()(client, prompt, images, long, what)
        rows, predictions = dataset()
        method = registry.get(Module.GAP_ANALYSIS, Method.ASTRA_DISCOVER)(PARAMS)
        request = {"rows": rows, "predictions": predictions, "images": "/nowhere", "query_types": ["hard"], "taxonomy": None,
                   "identity": {"model": "m", "task_profile": "embedding.retrieval.v1", "protocol": "p"}}
        with mock.patch.object(discover.DiscoverClient, "ask", autospec=True, side_effect=ask), \
                mock.patch.object(discover, "sample_failures", side_effect=lambda records, n, seed: sorted(   # the failing
                    (r for r in records if r["failed"]), key=lambda r: r["sample_id"] in failing)):              # one is not first
            report = method.run(request, None)
        self.assertEqual((report["summary"]["failed_describe_calls"], report["summary"]["described"]), (1, 11))


# ---------------------------------------------------------------------------------------------------- the analyze flow
RETRIEVAL = tasks.get("embedding.retrieval.v1")
IMAGES = {"red": ([0, -1], [], [1, 0, 0, 0, 0]), "blue": ([1, -1], [], [0, 1, 0, 0, 0]), "white": ([-1, 1], [], [0, 0, 1, 0, 0]),
          "black": ([-1, 0], [], [0, 0, 0, 1, 0]), "hat": ([-1, -1], [1], [0, 0, 0, 0, 1])}


def vocabulary(folder):
    folder = Path(folder)
    (folder / "attribute_vocab.json").write_text(json.dumps({"attributes": ["top", "shoes"], "id_to_value": {
        "top": ["red", "blue", "not visible"], "shoes": ["black", "white"]}}))
    (folder / "accessory_vocab.json").write_text(json.dumps({"id_to_value": ["__unknown__", "hat"]}))
    return folder


def khai_rows():
    rows = [{"sample_id": f"img-{n}", "role": "gallery", "identity": f"id-{n}", "file_name": f"{n}.jpg", "image_attr_values": a,
             "image_accessory_ids": acc, "embedding": e} for n, (a, acc, e) in IMAGES.items()]
    queries = [("red", f"red top {n}", [0, -1], [], "blue" if n < 8 else "red") for n in range(12)]
    queries += [("black", f"black shoes {n}", [-1, 0], [], "white") for n in range(4)]
    queries += [("hat", f"a hat {n}", [-1, -1], [1], "hat") for n in range(8)]
    for n, (own, caption, text, acc, nearest) in enumerate(queries):
        rows.append({"sample_id": f"q-{n}", "role": "query", "identity": f"id-{own}", "file_name": f"q{n}.jpg", "caption": caption,
                     "query_type": "hard", "text_attr_values": text, "text_accessory_ids": acc, "embedding": IMAGES[nearest][2]})
    return rows


def pack():
    options = RETRIEVAL.options({"trace_depth": 10})
    analyzer = SimpleNamespace(model_id="m", pack=SimpleNamespace(manifest={"tasks": ["embedding.retrieval.v1"]}),
                               task=SimpleNamespace(protocol="p"), options=lambda overrides=None: dict(overrides or {}))
    choice = SimpleNamespace(name=Method.ASTRA_DISCOVER, params=PARAMS)
    evaluator = SimpleNamespace(
        predictions=lambda rows, images: [{"embedding": np.asarray(r["embedding"], dtype=np.float32)} for r in rows],
        measure=lambda rows, images, predictions: RETRIEVAL.score_all(rows, predictions, ScoringContext(options=options, resolved=resolved())),
        metrics=lambda measurements: RETRIEVAL.metrics(measurements))
    return SimpleNamespace(gap_analyzer=analyzer, resolved=SimpleNamespace(method=lambda module: choice), evaluator=evaluator)


class FlowTests(unittest.TestCase):
    def analyze(self, folder, output, **gap_options):
        manifest = Path(folder) / "rows.jsonl"
        write_jsonl(manifest, khai_rows())
        output.mkdir()
        job = {"dataset": {"manifest": str(manifest), "images": folder},
               "options": {"gap_options": {"vocab_dir": str(vocabulary(folder)), "query_types": ["hard"], **gap_options}}}
        with mock.patch.object(discover.DiscoverClient, "ask", autospec=True, side_effect=FakeVlm()):
            result = flows.analyze(pack(), job, output)
        return result, json.loads((output / flows.GAP_REPORT).read_text())

    def test_analyze_writes_the_report_descriptions_taxonomy_and_a_ledger_the_next_round_continues(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "round1"
            result, report = self.analyze(folder, first, round=1)
            self.assertEqual((result["count"], [f["slice"] for f in report["failures"]]), (12, ["Colour confusion"]))
            self.assertNotIn(astra_discover.DISCOVER_KEY, report)
            self.assertEqual(len((first / flows.DISCOVER_DESCRIPTIONS).read_text().splitlines()), 12)
            taxonomy = json.loads((first / flows.DISCOVER_TAXONOMY).read_text())
            ledger = json.loads((first / router.LEDGER_FILE).read_text())
            self.assertEqual((ledger["taxonomy"], ledger["latest_round"]), (taxonomy, 1))
            second = Path(folder) / "round2"
            with mock.patch.object(routing.AstraClient, "advise", return_value={}):
                _, again = self.analyze(folder, second, round=2, previous_ledger=str(first / router.LEDGER_FILE))
            self.assertTrue(again["summary"]["taxonomy_reused"])
            later = json.loads((second / router.LEDGER_FILE).read_text())
            self.assertEqual((later["latest_round"], later["taxonomy"]), (2, taxonomy))


if __name__ == "__main__":
    unittest.main()
