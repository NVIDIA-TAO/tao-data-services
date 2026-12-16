# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The root-cause ledger of an Astra gap analysis: rounds are facts, causes and statuses are derived."""
import unittest

from khai_data_services.ops import routing
from khai_data_services.ops.methods.gap_analysis.astra import router


def failure(label, support, violations, decided, confirmed):
    """A report failure group as ``report_failures`` builds it."""
    return {"slice": label, "support": support, "affected_count": violations, "affected_fraction": violations / support,
            "vlm": {"decided": decided, "confirmed": confirmed, "confirm_rate": confirmed / decided if decided else 1.0}}


def report(*failures):
    return {"model": "m", "task_profile": "t", "protocol": "p", "failures": list(failures),
            "summary": {"queries": 100, "failed_queries": 40}}


GREY, SHIRT = "bottom color=grey", "top outer type=shirt"


class RouterTests(unittest.TestCase):
    def test_the_first_round_opens_a_cause_per_group_without_a_trend(self):
        result = router.build(report(failure(GREY, 10, 5, 5, 4), failure(SHIRT, 8, 4, 5, 4)), 1)

        self.assertEqual(result["summary"]["found"], 2)
        self.assertEqual([c["name"] for c in result["causes"].values()], [GREY, SHIRT])
        self.assertEqual(list(result["causes"]), ["RC-01", "RC-02"])
        grey = result["causes"]["RC-01"]
        self.assertEqual((grey["status"], grey["trend"]), ("open", None))
        self.assertAlmostEqual(grey["attempts"][0]["model_error_rate"], 0.4)   # 0.5 violations x 0.8 confirmed

    def test_the_trend_is_the_model_error_rate_against_the_round_before(self):
        one = router.build(report(failure(GREY, 10, 5, 5, 4)), 1)
        two = router.build(report(failure(GREY, 10, 5, 5, 2)), 2, one)

        trend = two["causes"]["RC-01"]["trend"]
        self.assertAlmostEqual(trend["change"], -0.2)
        self.assertAlmostEqual(trend["relative_change"], -0.5)
        self.assertEqual([entry["round"] for entry in two["rounds"]], [1, 2])

    RULE = {"min_decided": 3, "max_confirm_rate": 0.2}

    def two_rounds(self, evidence):
        one = router.build(report(failure(GREY, 10, 5, 5, 4), failure(SHIRT, 8, 4, 5, 4)), 1)
        return router.build(report(failure(SHIRT, 8, 4, 5, 4), failure("a=b", 9, 3, 5, 3)), 2, one, detailed=evidence,
                            rule=self.RULE)

    def verdicts(self, group, decided, confirmed):
        return [{"group": group, "a": True, "b": i >= confirmed, "cause": "model_error" if i < confirmed else "model_ok"}
                for i in range(decided)]

    def test_a_group_missing_from_the_latest_round_stays_open_unless_the_verdicts_prove_it_gone(self):
        two = self.two_rounds([])

        statuses = {key: (c["name"], c["status"]) for key, c in two["causes"].items()}
        self.assertEqual(statuses, {"RC-01": (GREY, "open"), "RC-02": (SHIRT, "open"), "RC-03": ("a=b", "open")})
        self.assertEqual((two["summary"]["found"], two["summary"]["fixed"], two["summary"]["open"]), (3, 0, 3))
        self.assertIsNone(two["causes"]["RC-01"]["checked_in_latest"])

    def test_a_group_with_enough_checked_claims_and_few_model_errors_is_fixed_and_keeps_its_id(self):
        two = self.two_rounds(self.verdicts(GREY, 5, 1))

        self.assertEqual(two["causes"]["RC-01"]["status"], "fixed")
        self.assertEqual(two["causes"]["RC-01"]["checked_in_latest"], {"decided": 5, "confirmed": 1})
        self.assertEqual((two["summary"]["fixed"], two["summary"]["open"]), (1, 2))

    def test_too_few_checked_claims_or_too_many_model_errors_leave_the_group_open(self):
        self.assertEqual(self.two_rounds(self.verdicts(GREY, 2, 0))["causes"]["RC-01"]["status"], "open")
        self.assertEqual(self.two_rounds(self.verdicts(GREY, 5, 2))["causes"]["RC-01"]["status"], "open")

    def test_without_a_rule_nothing_is_ever_fixed(self):
        one = router.build(report(failure(GREY, 10, 5, 5, 4)), 1)
        two = router.build(report(failure(SHIRT, 8, 4, 5, 4)), 2, one, detailed=self.verdicts(GREY, 9, 0))
        self.assertEqual(two["causes"]["RC-01"]["status"], "open")

    REDUCTION = {"min_reduction": 0.85}

    def rounds_of(self, *rates, rule=REDUCTION):
        """A group whose model-error rate is ``rates`` (one per round, as violations of 100 queries, all confirmed)."""
        ledger = None
        for n, rate in enumerate(rates, 1):
            ledger = router.build(report(failure(GREY, 100, rate, 5, 5)), n, ledger, rule=rule)
        return ledger["causes"]["RC-01"]

    def test_a_fall_of_more_than_the_reduction_since_the_baseline_makes_the_group_fixed(self):
        fixed = self.rounds_of(40, 5)       # 40% -> 5%: down 87.5%

        self.assertEqual((fixed["status"], fixed["fixed_by"], fixed["suggestion"]), ("fixed", "reduction", None))

    def test_a_smaller_fall_or_a_single_round_leaves_the_group_open(self):
        self.assertEqual(self.rounds_of(40, 7)["status"], "open")      # down 82.5%
        self.assertEqual(self.rounds_of(40, 20)["status"], "open")
        self.assertEqual(self.rounds_of(40)["status"], "open")
        self.assertNotIn("fixed_by", self.rounds_of(40, 20))

    def test_a_fixed_group_that_rises_again_is_open_again(self):
        self.assertEqual(self.rounds_of(40, 4, 4)["status"], "fixed")
        self.assertEqual(self.rounds_of(40, 4, 30)["status"], "open")

    def test_the_reduction_alone_is_a_rule_and_without_a_rule_nothing_is_fixed(self):
        self.assertEqual(self.rounds_of(40, 1, rule=None)["status"], "open")
        self.assertEqual(self.rounds_of(40, 1, rule={"min_reduction": 0.5})["status"], "fixed")

    def test_the_job_options_name_the_fixed_rule(self):
        self.assertIsNone(routing.fixed_rule({}))
        self.assertEqual(routing.fixed_rule({"fixed_min_reduction": 0.85}), {"min_reduction": 0.85})
        both = {"fixed_min_decided": 10, "fixed_max_confirm_rate": 0.1, "fixed_min_reduction": 0.85}
        self.assertEqual(routing.fixed_rule(both), {"min_decided": 10, "max_confirm_rate": 0.1, "min_reduction": 0.85})
        with self.assertRaises(ValueError):
            routing.fixed_rule({"fixed_min_decided": 10})

    def test_a_bad_rule_is_refused(self):
        for rule in ({"min_decided": 0, "max_confirm_rate": 0.2}, {"min_decided": 3, "max_confirm_rate": 2},
                     {"min_decided": 3}, {"min_reduction": 0}, {"min_reduction": 1.5}, {}, {"other": 1}):
            with self.assertRaises(ValueError):
                router.build(report(failure(GREY, 10, 5, 5, 4)), 1, rule=rule)

    def test_an_open_group_missing_from_the_latest_round_is_still_routed(self):
        one = router.build(report(failure(GREY, 10, 5, 5, 4), failure(SHIRT, 8, 4, 5, 4)), 1)
        two = router.build(report(failure(GREY, 10, 5, 5, 2), failure(SHIRT, 8, 4, 5, 4)), 2, one)
        inputs = router.advice_inputs(report(failure(SHIRT, 8, 4, 5, 4)), 3, two, rule=self.RULE)

        self.assertEqual({group["name"] for group in inputs["ask"].values()}, {GREY, SHIRT})   # both open, both have a trend

    def test_a_group_that_comes_back_is_open_again(self):
        one = router.build(report(failure(GREY, 10, 5, 5, 4)), 1)
        two = router.build(report(failure(SHIRT, 8, 4, 5, 4)), 2, one, detailed=self.verdicts(GREY, 5, 0), rule=self.RULE)
        three = router.build(report(failure(GREY, 10, 5, 5, 4)), 3, two, rule=self.RULE)

        self.assertEqual(two["causes"]["RC-01"]["status"], "fixed")
        self.assertEqual(three["causes"]["RC-01"]["status"], "open")
        self.assertEqual(len(three["causes"]["RC-01"]["attempts"]), 2)

    def test_rerunning_a_round_replaces_it_instead_of_appending(self):
        one = router.build(report(failure(GREY, 10, 5, 5, 4)), 1)
        two = router.build(report(failure(GREY, 10, 5, 5, 2)), 2, one)
        again = router.build(report(failure(GREY, 10, 5, 5, 3)), 2, two)

        self.assertEqual([entry["round"] for entry in again["rounds"]], [1, 2])
        self.assertEqual(len(again["causes"]["RC-01"]["attempts"]), 2)
        self.assertAlmostEqual(again["causes"]["RC-01"]["attempts"][-1]["model_error_rate"], 0.3)

    def test_without_the_vlm_the_rate_is_the_unverified_violation_rate(self):
        result = router.build(report(failure(GREY, 10, 5, 0, 0)), 1)

        attempt = result["causes"]["RC-01"]["attempts"][0]
        self.assertFalse(attempt["verified"])
        self.assertAlmostEqual(attempt["model_error_rate"], 0.5)

    def test_a_previous_ledger_of_another_schema_is_refused(self):
        with self.assertRaisesRegex(ValueError, "schema"):
            router.build(report(failure(GREY, 10, 5, 5, 4)), 2, {"schema_version": "khai.root-cause-ledger.v9", "rounds": []})

    def test_a_relative_change_from_a_zero_rate_is_unknown(self):
        one = router.build(report(failure(GREY, 10, 5, 5, 0)), 1)
        two = router.build(report(failure(GREY, 10, 5, 5, 2)), 2, one)

        self.assertIsNone(two["causes"]["RC-01"]["trend"]["relative_change"])


class EvidenceTests(unittest.TestCase):
    def rows(self):
        return [{"group": GREY, "a": True, "b": False, "cause": "model_error"},
                {"group": GREY, "a": True, "b": True, "cause": "model_ok"},
                {"group": GREY, "a": None, "b": True, "cause": None},
                {"group": SHIRT, "a": True, "b": False, "cause": "model_error"}]

    def test_the_vlm_counts_come_from_the_detailed_rows_without_the_undecided_ones(self):
        self.assertEqual(router.evidence_of(self.rows()),
                         {GREY: {"decided": 2, "confirmed": 1}, SHIRT: {"decided": 1, "confirmed": 1}})

    def test_an_attempt_takes_the_detailed_counts_over_the_reports(self):
        result = router.build(report(failure(GREY, 10, 5, 9, 9)), 1, detailed=self.rows())["causes"]["RC-01"]["attempts"][0]
        self.assertEqual((result["vlm_decided"], result["vlm_confirmed"], result["confirm_rate"]), (2, 1, 1.0))

    def test_a_group_without_detailed_rows_keeps_the_reports_counts(self):
        attempt = router.build(report(failure("a=b", 10, 5, 4, 2)), 1, detailed=self.rows())["causes"]["RC-01"]["attempts"][0]
        self.assertEqual((attempt["vlm_decided"], attempt["vlm_confirmed"]), (4, 2))

    def test_no_detailed_rows_gives_the_reports_ledger(self):
        one = report(failure(GREY, 10, 5, 5, 4))
        self.assertEqual(router.build(one, 1, detailed=[]), router.build(one, 1))


class SuggestionTests(unittest.TestCase):
    def two_rounds(self):
        one = router.build(report(failure(GREY, 10, 5, 5, 4), failure(SHIRT, 8, 4, 5, 4)), 1)
        return one, report(failure(GREY, 10, 5, 5, 2), failure(SHIRT, 8, 4, 5, 4), failure("a=b", 9, 3, 5, 3))

    def test_a_cause_with_one_round_is_suggested_mine_without_asking_the_vlm(self):
        inputs = router.advice_inputs(report(failure(GREY, 10, 5, 5, 4)), 1)

        self.assertEqual(inputs["ask"], {})
        result = router.build(report(failure(GREY, 10, 5, 5, 4)), 1, None, router.suggestions_of(inputs, {}))
        self.assertEqual(result["causes"]["RC-01"]["suggestion"]["action"], "mine")
        self.assertEqual(result["causes"]["RC-01"]["suggestion"]["source"], "first_round")
        self.assertEqual((result["summary"]["mine"], result["summary"]["generate"]), (1, 0))

    def test_only_causes_with_a_trend_are_put_to_the_vlm_with_their_rates(self):
        one, two = self.two_rounds()

        inputs = router.advice_inputs(two, 2, one)

        self.assertEqual(list(inputs["ask"]), ["RC-01", "RC-02"])
        self.assertEqual([round(rate, 2) for _, rate in inputs["ask"]["RC-01"]["rates"]], [0.4, 0.2])
        self.assertEqual(list(inputs["first"]), ["a=b"])   # new this round: nothing to compare with

    def test_the_vlms_answers_become_the_suggestions_and_are_counted(self):
        one, two = self.two_rounds()
        inputs = router.advice_inputs(two, 2, one)
        advice = {"RC-01": {"action": "mine", "reason": "fell by half"}, "RC-02": {"action": "generate", "reason": "flat"}}

        result = router.build(two, 2, one, router.suggestions_of(inputs, advice))

        self.assertEqual(result["causes"]["RC-02"]["suggestion"], {"action": "generate", "reason": "flat", "source": "vlm"})
        self.assertEqual((result["summary"]["mine"], result["summary"]["generate"], result["summary"]["unsuggested"]), (2, 1, 0))
        self.assertEqual(result["rounds"][-1]["suggestions"]["bottom color=grey"]["action"], "mine")   # kept per round

    def test_an_unusable_answer_has_no_action_and_a_fixed_cause_no_suggestion(self):
        one, two = self.two_rounds()
        inputs = router.advice_inputs(two, 2, one)

        result = router.build(two, 2, one, router.suggestions_of(inputs, {"RC-01": {"action": None, "reason": ""}}))

        self.assertEqual(result["causes"]["RC-01"]["suggestion"]["source"], "vlm_unusable")
        self.assertIsNone(result["causes"]["RC-01"]["suggestion"]["action"])
        self.assertIsNone(result["causes"]["RC-02"]["suggestion"])    # the VLM was not answered for it
        self.assertEqual((result["summary"]["unsuggested"], result["summary"]["mine"]), (2, 1))   # a=b: first round
        fixed = router.build(report(failure(SHIRT, 8, 4, 5, 4)), 2, one, {}, detailed=RouterTests.verdicts(None, GREY, 5, 0),
                             rule=RouterTests.RULE)
        self.assertEqual(fixed["causes"]["RC-01"]["status"], "fixed")
        self.assertIsNone(fixed["causes"]["RC-01"]["suggestion"])    # fixed: nothing to do


class PoolGateTests(unittest.TestCase):
    def history(self):
        one = router.build(report(failure(GREY, 10, 5, 5, 4), failure(SHIRT, 8, 4, 5, 4)), 1)
        return one, report(failure(GREY, 10, 5, 5, 4), failure(SHIRT, 8, 4, 5, 4))

    def test_below_the_threshold_every_open_cause_is_mine_and_the_vlm_is_not_asked(self):
        one, two = self.history()

        inputs = router.advice_inputs(two, 2, one, pool_used=0.31, min_pool_used=0.4)
        result = router.build(two, 2, one, router.suggestions_of(inputs, {}), 0.31)

        self.assertEqual(inputs["ask"], {})
        suggestion = result["causes"]["RC-01"]["suggestion"]
        self.assertEqual((suggestion["action"], suggestion["source"]), ("mine", "pool_below_threshold"))
        self.assertIn("31%", suggestion["reason"])
        self.assertEqual((result["summary"]["mine"], result["summary"]["generate"]), (2, 0))
        self.assertEqual(result["rounds"][-1]["pool_used"], 0.31)

    def test_at_or_above_the_threshold_the_vlm_is_asked(self):
        one, two = self.history()

        inputs = router.advice_inputs(two, 2, one, pool_used=0.4, min_pool_used=0.4)

        self.assertEqual(list(inputs["ask"]), ["RC-01", "RC-02"])

    def test_a_threshold_without_a_pool_share_is_an_error_never_an_open_gate(self):
        one, two = self.history()

        with self.assertRaisesRegex(ValueError, "pool_used"):
            router.advice_inputs(two, 2, one, min_pool_used=0.4)
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            router.advice_inputs(two, 2, one, pool_used=40, min_pool_used=0.4)

    def test_without_a_threshold_the_pool_share_changes_nothing(self):
        one, two = self.history()

        self.assertEqual(list(router.advice_inputs(two, 2, one, pool_used=0.1)["ask"]), ["RC-01", "RC-02"])

    def test_a_pool_share_outside_0_to_1_is_an_error_even_without_a_threshold(self):
        one, two = self.history()

        for share in (-0.1, 1.5, 40):
            with self.subTest(share), self.assertRaisesRegex(ValueError, "between 0 and 1"):
                router.advice_inputs(two, 2, one, pool_used=share)


class ReviewCauseTests(unittest.TestCase):
    """A group the gap analysis marks for a person (``gap_action``) is a cause nobody mines, generates or fixes."""

    @staticmethod
    def round_of(rate, action="review_labels"):
        group = failure("Suspected label error", 100, rate, 10, 0)
        return report({**group, "gap_action": action} if action else group)

    def test_it_is_a_review_cause_with_the_gap_actions_suggestion_and_no_vlm_question(self):
        one = router.build(self.round_of(40), 1)
        two = router.build(self.round_of(30), 2, one, rule={"min_reduction": 0.5})

        cause = two["causes"]["RC-01"]
        self.assertEqual((cause["status"], cause["suggestion"]["action"], cause["suggestion"]["source"]),
                         ("review", "review_labels", "gap_skill"))
        self.assertEqual((two["summary"]["review"], two["summary"]["open"], two["summary"]["mine"]), (1, 0, 0))
        self.assertEqual(router.advice_inputs(self.round_of(30), 2, one, rule={"min_reduction": 0.5})["ask"], {})

    def test_a_fall_in_its_rate_never_makes_it_fixed(self):
        one = router.build(self.round_of(40), 1)
        two = router.build(self.round_of(1), 2, one, rule={"min_reduction": 0.5})

        self.assertEqual(two["causes"]["RC-01"]["status"], "review")
        self.assertEqual(two["summary"]["fixed"], 0)

    def test_the_action_follows_the_latest_round_so_one_cause_can_move_between_roles(self):
        one = router.build(self.round_of(40, action=None), 1)
        two = router.build(self.round_of(30), 2, one)
        three = router.build(self.round_of(20, action=None), 3, two)

        self.assertEqual([c["status"] for c in (one["causes"]["RC-01"], two["causes"]["RC-01"], three["causes"]["RC-01"])],
                         ["open", "review", "open"])
        self.assertEqual(len(three["causes"]), 1)


if __name__ == "__main__":
    unittest.main()
