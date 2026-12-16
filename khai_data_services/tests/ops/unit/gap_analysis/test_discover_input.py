# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The router's input from the gap skill's discover mode: taxonomy.json + descriptions.jsonl + gap_report.json."""
import json
import tempfile
import unittest
from pathlib import Path

from khai_data_services.ops import routing
from khai_data_services.ops.methods.gap_analysis.astra import discover_input

TAXONOMY = {"model": "m", "types": [{"id": "T1", "name": "Suspected label error"}, {"id": "T2", "name": "Garment colour"}]}


def failure(type_id, name, count, estimated, causes, priority, action):
    return {"slice": name, "support": 100, "affected_count": count, "affected_fraction": count / 100, "priority_score": priority,
            "vlm_type": {"id": type_id, "estimated_failures": estimated, "causes": causes, "action": action}}


def raw(*failures, queries=1000, failing=300):
    return {"kind": "khai.gap-report", "analyzer": "gap_skill.discover:pas", "task": "pas", "sample_count": queries,
            "failures": list(failures), "summary": {"failing": failing}}


def rows(type_id, n):
    return [{"type": type_id, "card_id": f"{type_id}-{i}"} for i in range(n)]


COLOUR = failure("T2", "Garment colour", 40, 120, {"model_error": 38, "label_error": 0, "unclear": 2}, 110.0, "mine")
LABELS = failure("T1", "Suspected label error", 60, 180, {"model_error": 0, "label_error": 60, "unclear": 0}, 0.0, "review_labels")


class DiscoverInputTests(unittest.TestCase):
    def test_population_figures_not_sample_sizes_make_the_rates(self):
        report, set_aside = discover_input.report_of(raw(COLOUR, LABELS), TAXONOMY, rows("T2", 40) + rows("T1", 60))

        group, review = report["failures"]
        self.assertEqual((group["slice"], group["support"], group["affected_count"]), ("Garment colour", 1000, 120))
        self.assertNotIn("gap_action", group)
        self.assertEqual((review["slice"], review["gap_action"], review["affected_count"]), ("Suspected label error", "review_labels", 180))
        self.assertAlmostEqual(group["affected_fraction"], 0.12)
        self.assertAlmostEqual(group["affected_fraction"] * group["vlm"]["confirm_rate"], 0.11)   # priority_score / queries
        self.assertEqual(report["summary"], {"queries": 1000, "failed_queries": 300})
        self.assertEqual(set_aside, [])

    def test_a_type_outside_the_taxonomy_is_set_aside_not_a_cause(self):
        new = failure("NEW", "New (not in the reused taxonomy)", 1, 2, {"model_error": 0, "label_error": 0, "unclear": 1}, 0.0,
                      "check_visibility")
        report, set_aside = discover_input.report_of(raw(COLOUR, new), TAXONOMY, rows("T2", 40) + rows("NEW", 1))

        self.assertEqual([g["slice"] for g in report["failures"]], ["Garment colour"])
        self.assertEqual([(t["id"], t["action"]) for t in set_aside], [("NEW", "check_visibility")])

    def test_a_type_missing_from_the_taxonomy_or_renamed_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "not in the taxonomy"):
            discover_input.report_of(raw(failure("T9", "x", 1, 3, {"model_error": 1, "label_error": 0, "unclear": 0}, 3.0, "mine")),
                                     TAXONOMY, rows("T9", 1))
        renamed = {"types": [{"id": "T2", "name": "Colour"}]}
        with self.assertRaisesRegex(ValueError, "taxonomy"):
            discover_input.report_of(raw(COLOUR), renamed, rows("T2", 40))

    def test_descriptions_that_disagree_with_the_report_are_an_error(self):
        with self.assertRaisesRegex(ValueError, "descriptions"):
            discover_input.report_of(raw(COLOUR), TAXONOMY, rows("T2", 39))

    def test_a_report_of_another_analyzer_is_refused(self):
        other = {**raw(COLOUR), "analyzer": "astra_attribute"}
        with self.assertRaisesRegex(ValueError, "discover"):
            discover_input.report_of(other, TAXONOMY, [])

    def test_route_discover_builds_a_ledger_from_the_three_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "gap_report.json").write_text(json.dumps(raw(COLOUR, LABELS)))
            (folder / "taxonomy.json").write_text(json.dumps(TAXONOMY))
            (folder / "descriptions.jsonl").write_text("\n".join(json.dumps(r) for r in rows("T2", 40) + rows("T1", 60)))
            ledger = routing.route_discover(folder, 1, {"verify": True}, {})

        self.assertEqual([c["name"] for c in ledger["causes"].values()], ["Garment colour", "Suspected label error"])
        self.assertEqual(ledger["causes"]["RC-01"]["suggestion"]["source"], "first_round")
        review = ledger["causes"]["RC-02"]
        self.assertEqual((review["status"], review["suggestion"]["action"], review["suggestion"]["source"]),
                         ("review", "review_labels", "gap_skill"))
        self.assertEqual((ledger["summary"]["review"], ledger["summary"]["mine"]), (1, 1))
        self.assertEqual(ledger["set_aside"], {"round": 1, "types": []})


if __name__ == "__main__":
    unittest.main()
