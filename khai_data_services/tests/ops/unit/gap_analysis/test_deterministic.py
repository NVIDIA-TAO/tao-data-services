# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gap_analysis.task_metrics (deterministic): keyword groups, per-query metrics, group ranking, selection, report shape."""
import unittest
from unittest import mock

from khai.core.cv import defaults
from khai_data_services.ops.methods.gap_analysis.deterministic import groups, keywords
from khai_data_services.ops.methods.gap_analysis.deterministic.task_metrics import TaskMetrics


def query(n, dataset, caption, hit, qtype="hard"):
    """A query row and its prediction: the top-1 is right when ``hit``."""
    row = {"sample_id": f"{dataset}-{n}", "role": "query", "dataset": dataset, "query_type": qtype, "caption": caption,
           "file_name": f"{dataset}-{n}.jpg"}
    top = ["gt", "x"] if hit else ["x", "gt"]
    return row, {"top": top, "gt": ["gt"]}


def corpus():
    """CUHK is weak on shoes (1 of 10 right) and fine on tops (9 of 10); PA is perfect on both."""
    pairs = [query(n, "CUHK", f"a man in a red shirt {n}", n < 9) for n in range(10)]
    pairs += [query(n + 20, "CUHK", f"white sneakers {n}", n < 1) for n in range(10)]
    pairs += [query(n + 40, "PA", f"black shoes {n}", True) for n in range(10)]
    pairs += [({"sample_id": "g1", "role": "gallery", "file_name": "g.jpg"}, None)]
    return [r for r, _ in pairs], [p for _, p in pairs]


class KeywordTests(unittest.TestCase):
    def test_attributes_follow_the_concept_order(self):
        self.assertEqual(keywords.attributes("A woman in a red t-shirt and white sneakers"),
                         ["Color terms", "Top clothing", "Shoe terms", "Body/view/action"])
        self.assertEqual(keywords.attributes("nothing here"), [])

    def test_normalize_is_the_caption_identity(self):
        self.assertEqual(keywords.normalize("  Red,  T-Shirt! "), "red tshirt")


class MetricTests(unittest.TestCase):
    def test_query_metrics(self):
        self.assertEqual(groups.query_metrics(["a", "b"], ["a"]), {"Rank-1": 1.0, "Match@14": 1.0, "Zero@14": 0.0, "First@14": 1.0})
        miss = groups.query_metrics(["x", "y", "a"], ["a", "b"])
        self.assertEqual((miss["Rank-1"], miss["Match@14"], miss["Zero@14"], miss["First@14"]), (0.0, 0.5, 0.0, 3.0))
        self.assertEqual(groups.query_metrics(["x"], ["a"])["First@14"], 15.0)

    def test_failed_follows_the_metric(self):
        miss = groups.query_metrics(["x", "a"], ["a"])
        self.assertTrue(groups.is_failed("Rank-1", miss))
        self.assertFalse(groups.is_failed("Zero@14", miss))


class GroupTests(unittest.TestCase):
    def test_the_group_keeps_its_dataset_and_ranks_by_its_own_metric(self):
        rows, predictions = corpus()
        records, skipped = groups.query_records(rows, predictions, frozenset(), "Rank-1")
        self.assertEqual((len(records), skipped["not_a_query"]), (30, 1))
        ranked = groups.group_stats(records, "Rank-1")
        self.assertEqual(ranked[0]["label"], "CUHK / hard / Shoe terms")
        self.assertAlmostEqual(ranked[0]["metric_value"], 0.1)
        by_label = {g["label"]: g for g in ranked}
        self.assertAlmostEqual(by_label["PA / hard / Shoe terms"]["metric_value"], 1.0)   # not diluted by CUHK
        self.assertAlmostEqual(by_label["CUHK / hard / Top clothing"]["metric_value"], 0.9)

    def test_min_queries_and_topk(self):
        rows, predictions = corpus()
        ranked = groups.group_stats(groups.query_records(rows, predictions, frozenset(), "Rank-1")[0], "Rank-1")
        self.assertEqual(len(groups.weak_groups(ranked, 21, 0)), 0)
        self.assertEqual([g["label"] for g in groups.weak_groups(ranked, 1, 1)], ["CUHK / hard / Shoe terms"])

    def test_zero_at_14_ranks_the_high_values_first(self):
        records, _ = groups.query_records(*[corpus()[0], corpus()[1]], frozenset(), "Zero@14")
        self.assertEqual(groups.badness("Zero@14", 1.0), 1.0)
        self.assertEqual(groups.badness("Rank-1", 1.0), 0.0)
        self.assertTrue(groups.group_stats(records, "Zero@14"))

    def test_query_types_filter_and_missing_ranking(self):
        rows, predictions = corpus()
        predictions[0] = None
        records, skipped = groups.query_records(rows, predictions, frozenset({"easy"}), "Rank-1")
        self.assertEqual((records, skipped["not_a_query"]), ([], 31))
        records, skipped = groups.query_records(rows, predictions, frozenset(), "Rank-1")
        self.assertEqual((len(records), skipped["no_ranking"]), (29, 1))

    def test_selection_takes_failing_queries_of_the_weak_group_only(self):
        rows, predictions = corpus()
        records, _ = groups.query_records(rows, predictions, frozenset(), "Rank-1")
        weak = groups.weak_groups(groups.group_stats(records, "Rank-1"), 1, 1)
        chosen = groups.select_queries(records, weak, 0, groups.DEFAULTS)[weak[0]["key"]]
        self.assertEqual(len(chosen), 9)
        self.assertTrue(all(r["dataset"] == "CUHK" and r["failed"] and "Shoe terms" in r["attributes"] for r in chosen))
        capped = groups.select_queries(records, weak, 0, {**groups.DEFAULTS, "queries_per_slice": 3})[weak[0]["key"]]
        self.assertEqual(len(capped), 3)
        every = groups.select_queries(records, weak, 0, {**groups.DEFAULTS, "failed_only": False})[weak[0]["key"]]
        self.assertEqual(len(every), 10)

    def test_a_caption_is_mined_once(self):
        rows, predictions = corpus()
        rows += [dict(rows[10], sample_id="dup", dataset="CUHK")]
        predictions += [predictions[10]]
        records, skipped = groups.query_records(rows, predictions, frozenset(), "Rank-1")
        self.assertEqual(skipped["duplicate_query"], 1)

    def test_applies_needs_a_ranking_and_captions(self):
        ranked = {"evaluable": True, "top_ids": ["a"], "gt_ids": ["a"]}
        gallery = ({"role": "gallery"}, {"evaluable": False})
        self.assertTrue(groups.applies([{"caption": "red shirt"}, gallery[0]], [ranked, gallery[1]]))
        self.assertFalse(groups.applies([{"caption": ""}], [ranked]))                       # image query: no caption
        self.assertFalse(groups.applies([{"caption": "red"}, {"identity": "x"}], [ranked, ranked]))   # one query lacks it
        self.assertFalse(groups.applies([{"caption": "red"}], [{"evaluable": True, "top_ids": [], "gt_ids": []}]))   # no ranking
        self.assertFalse(groups.applies([], []))

    def test_measurement_predictions_need_a_ranking(self):
        with self.assertRaises(ValueError):
            groups.measurement_predictions([{"evaluable": True, "top_ids": []}])
        self.assertEqual(groups.measurement_predictions([{"evaluable": False}, {"evaluable": True, "top_ids": ["a"], "gt_ids": ["a"]}]),
                         [None, {"top": ["a"], "gt": ["a"]}])


# A Job's gap_analysis.task_metrics params are those of the core schema (minimum_support, hardness_threshold), which has
# no field for the deterministic knobs: the registry refuses them as params, and the method takes them from
# groups.DEFAULTS. So the method tests build it with the Job's default params and set the knobs there.
JOB_PARAMS = defaults.method_params("gap_analysis", "task_metrics")
KNOBS = {"min_num_queries": 5, "weak_attribute_topk": 2}


class MethodTests(unittest.TestCase):
    def report(self, **knobs):
        rows, predictions = corpus()
        with mock.patch.dict(groups.DEFAULTS, {**KNOBS, **knobs}):
            method = TaskMetrics(JOB_PARAMS)
            return method.run({"rows": rows, "predictions": predictions, "identity": {"model": "m", "task_profile": "t", "protocol": "p"}}, None)

    def test_report_shape_and_ranking(self):
        report = self.report()
        self.assertEqual((report["sample_count"], report["bad_sample_count"], report["minimum_support"]), (30, 10, 5))
        first = report["failures"][0]
        self.assertEqual((first["slice"], first["rank"], first["support"], first["affected_count"], len(first["sample_ids"])),
                         ("CUHK / hard / Shoe terms", 1, 10, 9, 9))
        self.assertGreater(first["priority_score"], report["failures"][1]["priority_score"])
        ids = {s["sample_id"] for s in report["samples"]}
        self.assertTrue(set(first["sample_ids"]) <= ids)
        self.assertEqual(report["summary"]["weak_groups"][0]["label"], "CUHK / hard / Shoe terms")

    def test_unknown_metric_and_no_group_are_refused(self):
        with self.assertRaisesRegex(ValueError, "metric_name must be one of"):
            self.report(metric_name="Recall")
        with self.assertRaisesRegex(ValueError, "No attribute group has min_num_queries queries"):
            self.report(min_num_queries=1000)


if __name__ == "__main__":
    unittest.main()
