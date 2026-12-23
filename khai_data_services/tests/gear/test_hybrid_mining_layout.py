# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``hybrid_mining`` as the ``mine`` layout lays it out: the round's seeds (this gear's rule), the
bound model's ``score`` in its own image, this stack's selection from the score files, then the
accumulated selection. No Python builder of tao-khai lays this out, so the Jobs tao-khai's generic
builder makes are checked against the requests of the operations that run them (the model stack's
``score`` flow, this stack's ``select`` component) and against the recorded mining
(``tests/ops/fixtures/mining_golden``): fed the recorded score files, they select what the single
``mine`` Job selected.
"""

from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator
from khai.core.cv.schema.mining import MiningScoreRequest
from khai.core.cv.vocab import Answerer
from khai.core.cv.workflows.declarations import load_components
from khai.harness.cv.runner.engine import output_of
from khai.harness.cv.runner.engine.graph import resolve
from khai.op.decisions import Decision, decide
from khai.op.mining import QUERY_SAMPLE_IDS
from khai_data_services.gear.decisions import DECISIONS, seeds
from khai_data_services.gear.decisions.layouts import SCORE_REQUEST_SCHEMA
from khai_data_services.ops.select import ScoredSelector
from khai_data_services.ops.selections import AccumulatedSelection
from layout_support import lay_out, toy_plan
from mining_golden import HYBRID_CASES, recorded

GEAR = Path(__file__).resolve().parents[2] / "gear"
COMPONENTS = load_components(GEAR)
STEPS = yaml.safe_load((GEAR / "steps.yaml").read_text())
CASE = {"method": "hybrid_mining", "epochs": False, "answerer": Answerer.POLICY}
POLICY = {"top_k": 5, "max_samples": 100, "similarity_threshold": 0.0}
OPTIONS = {"policy": POLICY, "pool": "mining_pool", "query": "proxy", "heldout": ["benchmark"]}
SETTLED = {"iteration_settings": {"slot": "iteration_settings", "step": "route_settings"}}


def _mine(plan, number, gear_state):
    """Lay out round ``number``'s mine step on ``plan``; the four Jobs it added, by entry."""
    plan.round = number
    lay_out(plan, {"type": "mine", "id": f"i{number}_select", "options": dict(OPTIONS)}, gear_state)
    return dict(zip(("seeds", "score", "select", "accumulate"), plan.steps[-4:]))


def _decided(component, decision_input):
    registered = {name: Decision(component=name, **entry) for name, entry in DECISIONS.items()}
    call = {"component": component, "input": decision_input, "ask": False, "answer": None}
    return decide(call, registered)["decision"]


def test_three_rounds_lay_out_the_seeds_the_models_score_and_the_selection():
    """Each round adds four Jobs; the seeds and the selection exclude one list per earlier round,
    the score reads the seeds' lists and the selection reads this round's score files."""
    plan, gear_state = toy_plan(CASE), {}
    plan.slots["report"] = output_of("gap")
    for number in (1, 2, 3):
        jobs = _mine(plan, number, gear_state)
        own = f"i{number}_select"
        assert [job["id"] for job in jobs.values()] == [f"{own}_seeds", f"{own}_score", own, f"{own}_accumulate"]
        assert [job["component"] for job in jobs.values()] == [
            "data.mine.seeds",
            "score.toy-model",
            "select.annotated.mining-scores",
            "select.accumulated",
        ]
        earlier = [output_of(f"i{before}_select", "sample_ids") for before in range(1, number)]
        assert jobs["seeds"]["input"]["exclude"] == jobs["select"]["input"]["exclude"] == earlier
        options = jobs["score"]["input"]["options"]
        assert set(options) == {QUERY_SAMPLE_IDS, "policy", "exclude"}
        assert options[QUERY_SAMPLE_IDS] == output_of(f"{own}_seeds", "query_sample_ids")
        assert options["exclude"] == output_of(f"{own}_seeds", "exclude")
        assert options["policy"] == jobs["select"]["input"]["policy"]
        assert jobs["select"]["input"]["scores"] == output_of(f"{own}_score", "scores")
        assert plan.sources["mining_scores"] == f"{own}_score" and plan.sources["selection"] == own
        assert plan.trained == [*earlier, output_of(own, "sample_ids")]
        assert gear_state == {"selection_source": {"slot": "accumulated_selection", "step": f"{own}_accumulate"}}
    assert {"selection", "accumulated_selection", "mining_scores"} == set(STEPS["mine"]["gives"])
    assert set(plan.sources) == set(STEPS["mine"]["gives"])
    stops = {job["id"]: [stop["reason"] for stop in job.get("stop_if", [])] for job in plan.steps[-4:]}
    assert stops == {
        "i3_select_seeds": ["no_proxy_failures"],
        "i3_select_score": [],
        "i3_select": ["no_unused_training_candidates"],
        "i3_select_accumulate": [],
    }


def test_the_seeds_are_the_failures_samples_by_rank_and_the_mined_ids_each_once():
    report = {"failures": [{"sample_ids": ["q2", "q1"]}, {"sample_ids": ["q1", "q3"]}]}
    decision = _decided(seeds.COMPONENT, {"schema_version": 1, "report": report, "exclude": [["p1", "p2"], ["p3"]]})
    assert decision == {
        "schema_version": 1,
        "count": 3,
        "query_sample_ids": ["q2", "q1", "q3"],
        "exclude": ["p1", "p2", "p3"],
    }
    nothing = _decided(seeds.COMPONENT, {"schema_version": 1, "report": {"failures": []}, "exclude": []})
    assert (nothing["count"], nothing["query_sample_ids"], nothing["exclude"]) == (0, [], [])
    assert DECISIONS[seeds.COMPONENT]["point"] is None


def _recorded_plan(staged):
    """A plan on the recorded case's snapshots, in a round after one that mined the recorded
    ``exclude`` and after a route step that settled the recorded ``policy``; with the results of
    those earlier steps.
    """
    plan = toy_plan(CASE)
    plan.datasets.update(staged.datasets)
    plan.slots.update(checkpoint=staged.datasets["proxy"], report=output_of("gap"))
    plan.slots["iteration_settings"] = output_of("route_settings")
    plan.trained.append(output_of("i1_select", "sample_ids"))
    results = {
        "gap": staged.report,
        "route_settings": {"configuration": staged.request["policy"]},
        "i1_select": {"sample_ids": staged.request["exclude"]},
    }
    return plan, results


@pytest.mark.parametrize("case", HYBRID_CASES)
def test_the_laid_out_jobs_fit_their_operations_and_select_the_recorded_selection(tmp_path, case):
    """The Jobs of one round, run in order on the recorded files: each request fits the schema of
    what runs it, the score Job asks for exactly what was recorded (the same queries, policy and
    exclusions), and the selection from its files is the single ``mine`` Job's."""
    staged = recorded(case, tmp_path)
    plan, results = _recorded_plan(staged)
    jobs = _mine(plan, 2, dict(SETTLED))

    seeded = _decided(seeds.COMPONENT, resolve(jobs["seeds"]["input"], results))
    results[jobs["seeds"]["id"]] = seeded
    assert sorted(seeded["query_sample_ids"]) == staged.single["query_sample_ids"]

    score = resolve(jobs["score"]["input"], results)
    Draft202012Validator(SCORE_REQUEST_SCHEMA).validate(score)
    MiningScoreRequest.check(score)  # the same request against the shared class the model image declares
    assert (score["dataset"], score["pool"]) == (staged.datasets["proxy"], staged.datasets["mining_pool"])
    asked = {**score["options"], QUERY_SAMPLE_IDS: sorted(score["options"][QUERY_SAMPLE_IDS])}
    assert asked == {
        QUERY_SAMPLE_IDS: staged.single["query_sample_ids"],
        "policy": staged.request["policy"],
        "exclude": staged.request["exclude"],
    }
    results[jobs["score"]["id"]] = {"scores": staged.scores}

    select = resolve(jobs["select"]["input"], results)
    declared = COMPONENTS["select.annotated.mining-scores"]
    Draft202012Validator(declared["request"]).validate(select)
    selection = ScoredSelector().invoke_with_context(select, staged.context())
    Draft202012Validator(declared["result"]).validate(selection)
    results[jobs["select"]["id"]] = selection
    assert selection["sample_ids"] == [match["sample_id"] for match in staged.single["matches"]]
    assert staged.artifacts.read_json(selection["provenance"]["selection"]) == staged.single

    accumulate = resolve(jobs["accumulate"]["input"], results)
    Draft202012Validator(COMPONENTS["select.accumulated"]["request"]).validate(accumulate)
    assert AccumulatedSelection().invoke_with_context(accumulate, staged.context())["count"] == selection["count"]
