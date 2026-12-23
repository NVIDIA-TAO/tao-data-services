# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEFT loop's per-iteration record (``gear/report``): root causes, the action taken, its
effect on the metric - the cases of tao-khai's ``test_deft_report``, with the accumulate Job
under the mine step's id, and the record against the gear's ``result`` schema."""

from jsonschema import Draft202012Validator
from khai_data_services.gear.report import (
    RESULT_SCHEMA,
    Run,
    iteration_records,
)


def _query(sample_id, identity, nearest=None, ap=None):
    """An evaluable query: a hit at rank 1, or a miss whose nearest identity is ``nearest``."""
    hit = nearest is None
    return {
        "sample_id": sample_id,
        "identity": identity,
        "evaluable": True,
        "recall_at_1": hit,
        "nearest_identity": identity if hit else nearest,
        **({"average_precision": ap} if ap is not None else {}),
    }


ARTIFACTS = {
    "before": [
        {"sample_id": "gallery-1", "identity": "a", "evaluable": False},
        _query("q1", "a", "b"),
        _query("q2", "a", "b"),
        _query("q3", "c"),
    ],
    "after": [_query("q1", "a"), _query("q2", "a", "b"), _query("q3", "c")],
    "selection": {"matches": [{"similarity": 0.12}, {"similarity": 0.18}]},
}
RESULTS = {
    "baseline": {"metrics": {"retrieval_map": 0.80}, "predictions": {"key": "before"}},
    "i1_gap": {
        "failures": [
            {"kind": "retrieval.miss_at_1", "slice": None, "affected_count": 2, "support": 3},
            {"kind": "retrieval.miss_at_1", "slice": "identity=a", "affected_count": 2, "support": 2},
        ],
        "sample_count": 3,
        "gap_report": {
            "bad_sample_count": 2,
            "iteration": 1,
            "dataset": {"role": "proxy", "digest": "d" * 64},
        },
    },
    "i1_select": {
        "count": 2,
        "provenance": {
            "method": "failure-neighbors-uncertainty.v1",
            "policy": {"min_similarity": 0.1, "max_samples": 2},
            "query_sample_ids": ["q1", "q2"],
            "selection": {"key": "selection"},
        },
    },
    "i1_select_accumulate": {"count": 2},
    "i1_train": {"provenance": {"epochs": 1}},
    "i1_evaluate": {"metrics": {"retrieval_map": 0.85}, "predictions": {"key": "after"}},
    "i1_best": {"accepted": True},
    "i1_check": {"cause": "graph_completed", "reasons": ["round 1 was the last of 1"]},
}


def read(reference):
    return ARTIFACTS[reference["key"]]


def test_an_iteration_record_traces_root_causes_actions_and_their_effect():
    (record,) = iteration_records(Run(RESULTS, read))

    assert record["root_causes"] == {
        "iteration": 1,
        "dataset": {"role": "proxy", "digest": "d" * 64},
        "failures": [
            {"kind": "retrieval.miss_at_1", "failing": 2, "of": 3},
            {
                "kind": "retrieval.miss_at_1",
                "failing": 2,
                "of": 2,
                "id": None,
                "group": "identity=a",
                "examples": [],
                "group_map": {"before": None, "after": None, "of": 0},
            },
        ],
        "failed_queries": 2,
        "analyzed_queries": 3,
        "failed_map": {"before": None, "after": None},
        "grouped_queries": 2,
        "top_confusions": [{"identity": "a", "confused_with": "b", "count": 2}],
    }
    action = record["action"]
    assert (action["seeds"], action["selected"], action["training_rows"], action["epochs"]) == (2, 2, 2, 1)
    assert action["similarity"] == {"min": 0.12, "max": 0.18}
    effect = record["effect"]
    assert (effect["metric_before"], effect["metric_after"]) == (
        {"retrieval_map": 0.80},
        {"retrieval_map": 0.85},
    )
    assert (effect["miss_at_1_before"], effect["miss_at_1_after"]) == (
        {"missed": 2, "of": 3},
        {"missed": 1, "of": 3},
    )
    assert (effect["seeds_fixed"], effect["kept"]) == ({"fixed": 1, "of": 2}, True)
    assert (effect["map_change"], record["cost"]) == (  # no AP, no usage
        None,
        {"gpu_seconds": None, "execution_seconds": None},
    )


def test_decisions_outside_an_iteration_are_kept_as_iteration_zero():
    decisions = [
        {"point": "next_branch", "step": "baseline_check"},
        {"point": "routing", "step": "i1_route"},
    ]

    records = iteration_records(Run(RESULTS, read, decisions))

    assert [(r["iteration"], [d["point"] for d in r["decisions"]]) for r in records] == [
        (0, ["next_branch"]),
        (1, ["routing"]),
    ]


def test_a_later_iteration_starts_from_the_kept_evaluation_and_unreadable_artifacts_are_left_out():
    def unreadable(reference):
        raise OSError(f"cannot read {reference}")

    results = {
        **RESULTS,
        "i1_best": {"accepted": True, "evaluation": {"metrics": {"retrieval_map": 0.85}}},
        "i2_evaluate": {"metrics": {"retrieval_map": 0.9}, "predictions": {"key": "after"}},
    }
    first, second = iteration_records(Run(results, unreadable))
    assert (second["iteration"], second["effect"]["metric_before"]) == (2, {"retrieval_map": 0.85})
    assert second["action"]["seeds"] == 0 and second["action"]["training_rows"] is None
    assert first["effect"]["miss_at_1_before"] is None and first["action"]["similarity"] is None
    assert first["root_causes"]["top_confusions"] == []


def test_a_failure_group_carries_its_failed_searches_map_and_the_change_its_range_and_cost():
    gap = {
        "sample_count": 4,
        "gap_report": {"bad_sample_count": 2},
        "failures": [
            {
                "kind": "attribute.violation",
                "id": "failure_x",
                "slice": "bottom color=grey",
                "affected_count": 2,
                "support": 4,
                "sample_ids": ["q1", "q2"],
            }
        ],
    }
    artifacts = {
        **ARTIFACTS,
        "before": [
            _query("q1", "a", "b", 0.1),
            _query("q2", "a", "b", 0.3),
            _query("q3", "c", ap=1.0),
        ],
        "after": [
            _query("q1", "a", ap=0.5),
            _query("q2", "a", "b", 0.5),
            _query("q3", "c", ap=1.0),
        ],
    }
    results = {**RESULTS, "i1_gap": gap}
    usage = {"baseline": 60.0, "i1_select": 30.0, "i1_train": 90.0}

    (record,) = iteration_records(Run(results, lambda ref: artifacts[ref["key"]], (), usage))

    (group,) = record["root_causes"]["failures"]
    assert (group["id"], group["group"], group["examples"]) == (
        "failure_x",
        "bottom color=grey",
        ["q1", "q2"],
    )
    assert group["group_map"] == {"before": 0.2, "after": 0.5, "of": 2}
    assert record["root_causes"]["failed_map"] == {"before": 0.2, "after": 0.5}
    assert record["root_causes"]["grouped_queries"] == 2
    change = record["effect"]["map_change"]
    assert (round(change["change"], 6), change["of"]) == (0.2, 3)  # (0.4 + 0.2 + 0) / 3
    assert 0 < change["ci95"] <= 0.2 + 1e-9  # at most half the range of the differences (0 to 0.4)
    # the baseline is not round 1's; without execution times, the round's is unknown
    assert record["cost"] == {"gpu_seconds": 120.0, "execution_seconds": None}


def test_a_rounds_cost_keeps_the_time_its_gpu_jobs_ran_apart_from_their_gpu_seconds():
    usage = {"baseline": 80.0, "i1_select": 0.0, "i1_train": 800.0}  # training on 8 GPUs, selecting on none
    execution = {"baseline": 10.0, "i1_select": 0.0, "i1_train": 100.0}

    (record,) = iteration_records(Run(RESULTS, read, (), usage, execution=execution))

    assert record["cost"] == {"gpu_seconds": 800.0, "execution_seconds": 100.0}
    # A step with a Job that ended before its run time was kept: the round's is unknown, not undercounted.
    unknown = {**execution, "i1_train": None}
    (record,) = iteration_records(Run(RESULTS, read, (), usage, execution=unknown))
    assert record["cost"] == {"gpu_seconds": 800.0, "execution_seconds": None}


def test_capped_group_ids_and_mining_seeds_do_not_define_the_failure_population():
    gap = {
        "sample_count": 100,
        "gap_report": {"bad_sample_count": 40},
        "failures": [
            {
                "kind": "attribute.violation",
                "slice": color,
                "affected_count": count,
                "support": 60,
                "sample_ids": ["q1", "q2"],
            }
            for color, count in (("grey", 30), ("blue", 15))
        ],
    }
    (record,) = iteration_records(Run({**RESULTS, "i1_gap": gap}, read))
    causes = record["root_causes"]
    assert (causes["failed_queries"], causes["analyzed_queries"], record["action"]["seeds"]) == (40, 100, 2)
    assert causes["failures"][0]["failing"] == 30
    assert causes["grouped_queries"] is None

    gap["gap_report"]["threshold"] = 0.5
    (thresholded,) = iteration_records(Run({**RESULTS, "i1_gap": gap}, read))
    assert thresholded["root_causes"]["failed_queries"] is None


def test_the_records_are_the_gears_part_of_a_stage_result():
    decisions = [{"point": "next_branch", "step": "baseline_check"}]
    rounds = iteration_records(Run(RESULTS, read, decisions))
    Draft202012Validator.check_schema(RESULT_SCHEMA)
    Draft202012Validator(RESULT_SCHEMA).validate({"rounds": rounds})
    Draft202012Validator(RESULT_SCHEMA).validate({"rounds": []})
    assert not Draft202012Validator(RESULT_SCHEMA).is_valid({"rounds": [{"decisions": []}]})
