# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``route`` and ``mine`` layouts (``gear/decisions/layouts``) as pure rules: the build list
and the gear state each returns for the options and plan states that change it, the Jobs
tao-khai's generic builder makes of them, and that they record what tao-khai's Python builders
recorded for ``knn_embedding`` (``fixtures/coded_layouts.json``, recorded before the builders left
tao-khai), but for the differences ``layout_support.Expected`` names, and that the ``mine``
layout's ``prepare`` is the Job the Python precondition sent. ``hybrid_mining`` had no Python
builder to equal since the model's half and the selection run in two images:
``test_hybrid_mining_layout`` checks its Jobs."""

import json
from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator
from khai.core.cv.vocab import Answerer
from khai.core.cv.workflows.declarations import check_build
from khai.core.cv.workflows.steps import StepType
from khai.core.errors import ValidationError
from khai.harness.cv.runner.engine import output_of
from khai.op.decisions import Decision, DecisionCall, decide
from khai_data_services.gear.decisions import DECISIONS
from khai_data_services.gear.decisions.layouts import (
    MINE_COMPONENT,
    MINE_INPUT_SCHEMA,
    MINE_OUTPUT_SCHEMA,
    ROUTE_COMPONENT,
    ROUTE_INPUT_SCHEMA,
    layout_mine,
    layout_route,
)
from layout_support import (
    Expected,
    case_id,
    coded_layouts,
    described_methods,
    excluded,
    lay_out,
    layout_input,
    recorded,
    refused_records,
    toy_plan,
)

POLICY = {"embedding_space": "space.v1", "top_k": 5, "max_samples": 100, "similarity_threshold": 0.0, "chunk_size": 512}
KNN = {"embedding_roles": ["proxy", "mining_pool"], "methods": {"mining": {
    "default": "knn_embedding", "knn_embedding": {k: v for k, v in POLICY.items() if k != "embedding_space"}
}}}
HYBRID_PARAMS = described_methods()["mining.hybrid_mining"]["defaults"]
HYBRID = {"methods": {"mining": {"default": "hybrid_mining", "hybrid_mining": HYBRID_PARAMS}}}
REPORT = output_of("gap")
ROUTE = {"type": "route", "id": "route", "options": {"routed_kinds": None}}
MINE = {
    "type": "mine",
    "id": "select",
    "options": {"pool": "mining_pool", "query": "proxy", "heldout": ["benchmark"]},
}
SETTLED = {"slot": "iteration_settings", "step": "route_settings"}
DATASETS = {role: {"uri": f"file:///{role}"} for role in ("proxy", "mining_pool", "benchmark")}
EMBEDDINGS_CHECK = {
    "operation": "check_embeddings",
    "options": {"datasets": [{"uri": "file:///proxy"}, {"uri": "file:///mining_pool"}], "space": "space.v1"},
}


def request(step, **state):
    """A layout input of ``step`` with the least state: a model that takes no epoch count, two
    failure kinds, the staged datasets, the neighbour selector's site."""
    binding = {"failure_kinds": ["miss", "false_alarm"], "supports_epochs": False, "config": {}}
    least = {
        "binding": binding, "datasets": deepcopy(DATASETS), "defaults": deepcopy(KNN),
        "snapshots": {role: {"embedding_spaces": ["space.v1"]} for role in DATASETS},
    }
    return {
        "schema_version": 1,
        "step_id": step["id"],
        "options": deepcopy(step["options"]),
        "state": {**least, **deepcopy(state)},
    }


def registered():
    return {name: Decision(component=name, **entry) for name, entry in DECISIONS.items()}


def decided(component, layout_request):
    call = {"component": component, "input": layout_request, "ask": False, "answer": None}
    return decide(call, registered())["decision"]


# ---- route ---------------------------------------------------------------------------------------
def test_route_lays_out_the_settings_job_then_the_routing_job():
    layout = layout_route(request(ROUTE))
    settings, routing = layout["build"]
    assert settings == {
        "id": "settings",
        "component": "decide.iteration.settings",
        "request": {
            "schema_version": 1,
            "round": {"$state": "round"},
            "rounds": {"$state": "rounds"},
            "method": "knn_embedding",
            "configuration": POLICY,
            "previous": {"$slot": "iteration_settings", "optional": True},
            "evidence": {
                "report": {"$slot": "report"},
                "evaluation": {"$slot": "evaluation", "optional": True},
                "accepted": {"$slot": "accepted", "optional": True},
                "kept": {"$state": "kept"},
                "selected": {"$slot": "selection", "optional": True, "path": ["count"]},
            },
        },
        "give": {"iteration_settings": []},
    }
    fix = {
        "component_id": "select.annotated.embedding-neighbors",
        "version": "1.0.0",
        "configuration": {"$step": "settings", "path": ["configuration"]},
    }
    assert routing["component"] == "route.failures" and "id" not in routing
    assert routing["request"] == {
        "report": {"$slot": "report"},
        "rules": {"miss": fix, "false_alarm": fix},
        "paths": {"mine": fix},
        "enhancers": [{"id": "select.annotated.embedding-neighbors", "version": "1.0.0"}],
    }
    assert [stop["cause"] for stop in routing["stop_if"]] == ["routing_requires_review", "no_proxy_failures"]
    assert routing["give"] == {"routing": []}


def test_route_publishes_where_the_iterations_settings_are():
    layout = layout_route(request({**ROUTE, "id": "i2_route"}))
    assert layout["state"] == {"iteration_settings": {"slot": "iteration_settings", "step": "i2_route_settings"}}


def test_route_routes_only_the_chosen_kinds_and_refuses_an_unknown_one():
    chosen = {**ROUTE, "options": {**ROUTE["options"], "routed_kinds": ["miss"]}}
    assert list(layout_route(request(chosen))["build"][1]["request"]["rules"]) == ["miss"]
    none = {**ROUTE, "options": {**ROUTE["options"], "routed_kinds": []}}
    assert layout_route(request(none))["build"][1]["request"]["rules"] == {}
    unknown = {**ROUTE, "options": {**ROUTE["options"], "routed_kinds": ["blur"]}}
    with pytest.raises(ValidationError, match="does not report: \\['blur'\\]") as refused:
        layout_route(request(unknown))
    assert refused.value.code == "invalid_workflow"


def test_route_carries_only_kinds_to_the_routing_request_and_refuses_an_unknown_one():
    """``only_kinds``: the kinds the routing covers at all, named on the ``route.failures``
    request; the step leaves it out for every reported kind."""
    assert "only_kinds" not in layout_route(request(ROUTE))["build"][1]["request"]

    only = {**ROUTE, "options": {**ROUTE["options"], "only_kinds": ["miss"]}}
    routing = layout_route(request(only))["build"][1]["request"]
    assert routing["only_kinds"] == ["miss"]
    # routed_kinds still defaults to every kind the task reports; only_kinds filters the coverage
    assert list(routing["rules"]) == ["miss", "false_alarm"]

    unknown = {**ROUTE, "options": {**ROUTE["options"], "only_kinds": ["blur"]}}
    with pytest.raises(ValidationError, match="does not report: \\['blur'\\]") as refused:
        layout_route(request(unknown))
    assert refused.value.code == "invalid_workflow"


def test_route_asks_the_epochs_only_of_a_model_that_takes_them():
    assert "epochs" not in layout_route(request(ROUTE))["build"][0]["request"]
    binding = {"failure_kinds": ["miss"], "supports_epochs": True}
    settings = layout_route(request(ROUTE, binding=binding))["build"][0]["request"]
    assert settings["epochs"] == {"$setting": "epochs"}
    assert list(settings).index("epochs") == list(settings).index("configuration") + 1


def test_hybrid_route_completes_the_params_and_routes_to_the_selection_from_scores():
    settings, routing = layout_route(request(ROUTE, defaults=HYBRID))["build"]
    expected = {**HYBRID_PARAMS, "exploration_fraction": 0.0}
    assert settings["request"]["method"] == "hybrid_mining"
    assert settings["request"]["configuration"] == expected
    assert routing["request"]["paths"]["mine"]["component_id"] == "select.annotated.mining-scores"
    assert routing["request"]["enhancers"] == [{"id": "select.annotated.mining-scores", "version": "1.0.0"}]
    binding = {"failure_kinds": ["miss"], "supports_epochs": False, "config": {"scoring": {"prompts": ["a"]}}}
    explored = layout_route(request(ROUTE, defaults=HYBRID, binding=binding))["build"][0]["request"]
    assert explored["configuration"]["exploration_fraction"] == HYBRID_PARAMS["exploration_fraction"]


def test_hybrid_params_that_do_not_hold_together_refuse_the_workflow():
    broken = {"methods": {"mining": {"default": "hybrid_mining", "hybrid_mining": {**HYBRID_PARAMS, "min_similarity": 0.999}}}}
    with pytest.raises(ValidationError, match="similarities") as refused:
        layout_route(request(ROUTE, defaults=broken))
    assert (refused.value.code, list(refused.value.detail["path"])) == ("invalid_arguments", ["methods", "mining", "hybrid_mining"])
    undescribed = {"methods": {"mining": {"default": "hybrid_mining"}}}
    with pytest.raises(ValidationError) as refused:
        layout_mine(request(MINE, defaults=undescribed))
    assert refused.value.code == "unknown_method"


# ---- mine ----------------------------------------------------------------------------------------
def test_mine_lays_out_the_selector_then_the_accumulated_selection():
    layout = layout_mine(request(MINE))
    mine, accumulate = layout["build"]
    assert mine == {
        "component": "select.annotated.embedding-neighbors",
        "request": {
            "schema_version": 1,
            "report": {"$slot": "report"},
            "routing": {"$slot": "routing"},
            "proxy": {"$dataset": {"$option": "query"}},
            "pool": {"$dataset": {"$option": "pool"}},
            "heldout": [{"$dataset": "benchmark"}],
            "configuration": POLICY,
            "exclude": {"$state": "trained"},
        },
        "stop_if": [{"path": ["count"], "equals": 0, "cause": "no_unused_training_candidates"}],
        "give": {"selection": []},
        "record": {"trained": ["sample_ids"]},
    }
    assert accumulate == {
        "id": "accumulate",
        "component": "select.accumulated",
        "request": {
            "schema_version": 1,
            "previous": {"$slot": "accumulated_selection", "optional": True},
            "selection": {"$slot": "selection"},
        },
        "give": {"accumulated_selection": []},
    }


def test_mine_publishes_the_selection_source_for_the_train_step():
    layout = layout_mine(request({**MINE, "id": "i3_select"}))
    assert layout["state"] == {"selection_source": {"slot": "accumulated_selection", "step": "i3_select_accumulate"}}


def test_mine_uses_the_iterations_settings_once_a_route_step_settled_them():
    settled = layout_mine(request(MINE, iteration_settings=SETTLED))["build"][0]["request"]
    assert settled["configuration"] == {"$slot": "iteration_settings", "path": ["configuration"]}
    unsettled = layout_mine(request(MINE, iteration_settings=None))["build"][0]["request"]
    assert unsettled["configuration"] == POLICY


def test_mine_writes_one_dataset_per_heldout_role():
    several = {**MINE, "options": {**MINE["options"], "heldout": ["benchmark", "proxy"]}}
    assert layout_mine(request(several))["build"][0]["request"]["heldout"] == [
        {"$dataset": "benchmark"},
        {"$dataset": "proxy"},
    ]
    none = {**MINE, "options": {**MINE["options"], "heldout": []}}
    assert layout_mine(request(none))["build"][0]["request"]["heldout"] == []


def test_mine_holds_out_only_the_roles_staged():
    """A run without a benchmark still lays out: the optional held-out role the staging skipped
    holds nothing out (a missing one is skipped, not a missing-datasets refusal)."""
    staged = {"proxy": DATASETS["proxy"], "mining_pool": DATASETS["mining_pool"]}
    assert layout_mine(request(MINE, datasets=staged))["build"][0]["request"]["heldout"] == []
    assert layout_mine(request(MINE))["build"][0]["request"]["heldout"] == [
        {"$dataset": "benchmark"}
    ]


def test_hybrid_mine_lays_out_the_seeds_the_models_score_and_the_selection_from_its_files():
    settings = {"$slot": "iteration_settings", "path": ["configuration"]}
    layout = layout_mine(request(MINE, defaults=HYBRID, iteration_settings=SETTLED))
    seeds, score, select, accumulate = layout["build"]
    assert seeds == {
        "id": "seeds",
        "component": "data.mine.seeds",
        "request": {"schema_version": 1, "report": {"$slot": "report"}, "exclude": {"$state": "trained"}},
        "stop_if": [{"path": ["count"], "equals": 0, "cause": "no_proxy_failures"}],
    }
    assert score == {
        "id": "score",
        "capability": "score",
        "of": "bound_model",
        "request": {
            "schema_version": 1,
            "checkpoint": {"$slot": "checkpoint"},
            "dataset": {"$dataset": {"$option": "query"}},
            "pool": {"$dataset": {"$option": "pool"}},
            "options": {
                "query_sample_ids": {"$step": "seeds", "path": ["query_sample_ids"]},
                "policy": settings,
                "exclude": {"$step": "seeds", "path": ["exclude"]},
            },
        },
        "give": {"mining_scores": ["scores"]},
    }
    assert select == {
        "component": "select.annotated.mining-scores",
        "request": {
            "schema_version": 1,
            "report": {"$slot": "report"},
            "pool": {"$dataset": {"$option": "pool"}},
            "heldout": [{"$dataset": "benchmark"}],
            "policy": settings,
            "exclude": {"$state": "trained"},
            "scores": {"$step": "score", "path": ["scores"]},
        },
        "stop_if": [{"path": ["count"], "equals": 0, "cause": "no_unused_training_candidates"}],
        "give": {"selection": []},
        "record": {"trained": ["sample_ids"]},
    }
    assert accumulate == layout_mine(request(MINE))["build"][-1]
    assert layout["state"] == {"selection_source": {"slot": "accumulated_selection", "step": "select_accumulate"}}


def test_hybrid_mine_before_any_route_uses_the_resolved_method_parameters():
    _, score, select, _ = layout_mine(request(MINE, defaults=HYBRID))["build"]
    expected = {**HYBRID_PARAMS, "exploration_fraction": 0.0}
    assert score["request"]["options"]["policy"] == select["request"]["policy"] == expected


# ---- mine: the embeddings check the engine runs first -------------------------------------------
def test_knn_mine_prepares_the_embeddings_check_of_the_query_and_the_pool_snapshot():
    layout = layout_mine(request(MINE))
    assert layout["prepare"] == [EMBEDDINGS_CHECK]
    assert list(layout) == ["schema_version", "prepare", "build", "state"]
    swapped = {**MINE, "options": {**MINE["options"], "query": "benchmark", "pool": "proxy"}}
    assert layout_mine(request(swapped))["prepare"][0]["options"]["datasets"] == [
        {"uri": "file:///benchmark"},
        {"uri": "file:///proxy"},
    ]
    # the space is the workflow policy's, also once a route step settled the iteration's settings
    assert layout_mine(request(MINE, iteration_settings=SETTLED))["prepare"] == [EMBEDDINGS_CHECK]


def test_hybrid_mine_has_no_prepare_key_and_reads_no_dataset():
    layout = layout_mine(request(MINE, defaults=HYBRID))
    assert "prepare" not in layout
    unstaged = request(MINE, defaults=HYBRID)
    del unstaged["state"]["datasets"]
    assert layout_mine(unstaged) == layout
    assert decided(MINE_COMPONENT, unstaged) == layout
    assert "prepare" not in layout_route(request(ROUTE))


@pytest.mark.parametrize("method", ["knn_embedding", "hybrid_mining"])
def test_mine_prepares_the_job_the_python_precondition_sent(method):
    """tao-khai's ``prepare_mine`` on the same plan, through tao-khai's ``DatasetOperations``
    (recorded): the Job options it sent are the layout's ``prepare``, and it sent none for
    ``hybrid_mining``."""
    case = {"method": method, "epochs": False, "answerer": Answerer.POLICY, "kinds": None}
    theirs = coded_layouts()["prepare"][method]
    ours = decided(MINE_COMPONENT, layout_input(_plan(case), MINE, {}))
    assert ours.get("prepare", []) == theirs
    assert ("prepare" in ours, len(theirs)) == ((True, 1) if method == "knn_embedding" else (False, 0))
    Draft202012Validator(MINE_OUTPUT_SCHEMA).validate(ours)


@pytest.mark.parametrize("spaces", [[], ["space.v1", "other.v1"]])
def test_knn_mine_refuses_missing_or_ambiguous_artifact_identity(spaces):
    snapshots = {role: {"embedding_spaces": spaces} for role in ("proxy", "mining_pool")}
    with pytest.raises(ValidationError, match="one shared artifact space") as refused:
        decided(MINE_COMPONENT, request(MINE, snapshots=snapshots))
    assert refused.value.code == "invalid_arguments"
    assert "prepare" not in decided(MINE_COMPONENT, request(MINE, snapshots=snapshots, defaults=HYBRID))


def test_explicit_artifact_identity_is_checked_and_does_not_enter_method_parameters():
    snapshots = {role: {"embedding_spaces": ["space.v1", "other.v1"]} for role in ("proxy", "mining_pool")}
    selected = decided(MINE_COMPONENT, request(MINE, snapshots=snapshots, settings={"embedding_space": "other.v1"}))
    assert selected["prepare"][0]["options"]["space"] == "other.v1"
    assert selected["build"][0]["request"]["configuration"] == {**POLICY, "embedding_space": "other.v1"}
    with pytest.raises(ValidationError, match="not carried"):
        decided(MINE_COMPONENT, request(MINE, snapshots=snapshots, settings={"embedding_space": "absent"}))


def test_legacy_policy_step_options_are_refused_instead_of_silently_ignored():
    for component, step in ((ROUTE_COMPONENT, ROUTE), (MINE_COMPONENT, MINE)):
        legacy = {**step, "options": {**step["options"], "policy": POLICY}}
        with pytest.raises(ValidationError, match="Invalid input of decision"):
            decided(component, request(legacy))


def test_knn_mine_refuses_a_role_the_run_does_not_stage():
    unstaged = {**MINE, "options": {**MINE["options"], "pool": "extra_pool"}}
    with pytest.raises(ValidationError, match="pool role 'extra_pool'") as refused:
        layout_mine(request(unstaged))
    assert refused.value.code == "missing_datasets"


# ---- the decisions as registered -----------------------------------------------------------------
def test_the_layouts_are_registered_without_a_decision_point_and_never_ask():
    for component in (ROUTE_COMPONENT, MINE_COMPONENT):
        entry = DECISIONS[component]
        assert entry["point"] is None
        Draft202012Validator.check_schema(entry["input_schema"])
        Draft202012Validator.check_schema(entry["output_schema"])
    asking = {"component": ROUTE_COMPONENT, "input": request(ROUTE), "ask": True, "answer": None}
    assert set(decide(asking, registered())) == {"decision", "reason"}


def test_a_decide_job_checks_the_input_and_returns_the_layout():
    assert decided(ROUTE_COMPONENT, request(ROUTE)) == layout_route(request(ROUTE))
    assert decided(MINE_COMPONENT, request(MINE)) == layout_mine(request(MINE))
    assert decided(MINE_COMPONENT, request(MINE, defaults=HYBRID)) == layout_mine(request(MINE, defaults=HYBRID))
    with pytest.raises(ValidationError, match="Invalid input of decision data.route.layout"):
        decided(ROUTE_COMPONENT, request(ROUTE, binding={"supports_epochs": True}))
    with pytest.raises(ValidationError, match="Invalid input of decision data.mine.layout"):
        decided(MINE_COMPONENT, request({"id": "select", "options": {}}))


def test_the_input_schemas_require_only_what_the_layouts_read():
    def errors(schema, document):
        return [error.message for error in Draft202012Validator(schema).iter_errors(document)]

    least_route = {"schema_version": 1, "step_id": "r", "options": {}, "state": {
        "binding": {"failure_kinds": [], "supports_epochs": False}, "defaults": KNN, "snapshots": {}}}
    assert errors(ROUTE_INPUT_SCHEMA, least_route) == []
    # the neighbour selector's site: the embeddings check reads the two roles, their snapshots and the space
    checked = {"heldout": [], "query": "proxy", "pool": "mining_pool"}
    least_mine = {"schema_version": 1, "step_id": "m", "options": checked, "state": {
        "defaults": KNN, "datasets": {}, "snapshots": {}}}
    assert errors(MINE_INPUT_SCHEMA, least_mine) == []
    bare = {**least_mine, "options": {"heldout": []}, "state": {"defaults": KNN}}
    assert sorted(errors(MINE_INPUT_SCHEMA, bare)) == [
        "'datasets' is a required property",
        "'pool' is a required property",
        "'query' is a required property",
        "'snapshots' is a required property",
    ]
    assert errors(MINE_INPUT_SCHEMA, {**least_mine, "options": {**checked, "policy": {}}}) == [
        "Additional properties are not allowed ('policy' was unexpected)"
    ]
    rich = request(ROUTE, round=2, rounds=3, slots={"report": REPORT}, sources={}, model="m", kept=[])
    assert errors(ROUTE_INPUT_SCHEMA, rich) == []
    # hybrid_mining completes the params here: the policy and the binding's configuration are read
    hybrid = {**least_mine, "options": {"heldout": []}, "state": {"defaults": HYBRID}}
    assert len(errors(MINE_INPUT_SCHEMA, hybrid)) == 3
    assert errors(MINE_INPUT_SCHEMA, request(MINE, defaults=HYBRID)) == []


@pytest.mark.parametrize("defaults", [KNN, HYBRID], ids=["knn", "hybrid"])
def test_every_entry_stays_inside_tao_khais_build_grammar(defaults):
    """The lists pass the check tao-khai runs on a declared ``build`` list. The one thing the
    installed checker may not take yet is the selecting entry's ``record: trained``
    (``test_declarations.REFUSED`` lists it): without it the list passes, with it the checker
    names it."""
    options = {name: {"type": "object"} for name in ("policy", "routed_kinds", "pool", "query", "heldout")}
    for layout in (layout_route(request(ROUTE, defaults=defaults)), layout_mine(request(MINE, defaults=defaults))):
        refused = refused_records(layout["build"])
        assert refused in ([], [(len(layout["build"]) - 2, "trained")])
        taken = deepcopy(layout["build"])
        for index, name in refused:
            del taken[index]["record"][name]
        _grammar_check(options, taken)
        if refused:
            with pytest.raises(ValueError, match="record trained"):
                _grammar_check(options, layout["build"])


def _grammar_check(options, entries):
    declared = {"kind": "enhancer", "summary": "s", "options": options, "build": entries}
    check_build("laid_out", StepType.model_validate_json(json.dumps(declared)))


# ---- the Jobs the generic builder makes, against tao-khai's Python builders ----------------------
def _plan(case):
    """``toy_plan`` with the gap report's slot filled."""
    plan = toy_plan(case)
    plan.slots["report"] = deepcopy(REPORT)
    return plan


def _round(number, case):
    """The ``route`` and ``mine`` steps of round ``number``."""
    route = {**ROUTE, "id": f"i{number}_route", "options": {"routed_kinds": case["kinds"]}}
    mine = {**MINE, "id": f"i{number}_select", "options": deepcopy(MINE["options"])}
    return route, mine


def _kept(plan):
    """What a ``keep_best`` step records after the round's train and evaluate steps."""
    plan.kept.append(output_of(f"i{plan.round}_best", "accepted"))


CASES = [
    {"method": "knn_embedding", "epochs": epochs, "answerer": answerer, "kinds": kinds}
    for epochs in (False, True)
    for answerer in (Answerer.POLICY, Answerer.AGENT)
    for kinds in (None, ["miss"])
]


def _coded(record, earlier):
    """What the Python builders had recorded after the step of ``record``: its steps after the
    ``earlier`` ones (the steps of the records before it)."""
    whole = {name: deepcopy(record[name]) for name in ("steps", "slots", "sources", "trained", "kept")}
    whole["steps"] = [*deepcopy(earlier), *whole["steps"]]
    assert len(earlier) == record["known"]
    return whole


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_three_rounds_record_what_the_python_builders_recorded(case):
    """Round after round on one plan, the layouts resolved by the generic builder record the
    steps, slots, sources and run state tao-khai's ``route`` / ``mine`` / ``accumulated``
    recorded on theirs (``coded_layouts``), but for the differences ``Expected`` names; the gear
    state is the published pointers. The ids trained on are recorded by ``mine`` here and were by
    ``train`` there: every round's mining excludes the same lists."""
    records = iter(coded_layouts()["three_rounds"][case_id(case)])
    ours, theirs, gear_state, expected = _plan(case), [], {}, Expected()
    for number in (1, 2, 3):
        route, mine = _round(number, case)
        ours.round = number
        for step in (route, mine):
            record = next(records)
            assert record["step"] == step["id"]
            coded = _coded(record, theirs)
            theirs = coded["steps"]
            lay_out(ours, step, gear_state)
            assert recorded(ours) == expected.from_coded(coded, record["known"]), (step["id"], number)
        earlier = [output_of(f"i{before}_select", "sample_ids") for before in range(1, number)]
        was_excluded = next(step["input"]["exclude"] for step in theirs if step["id"] == mine["id"])
        assert excluded(ours, mine["id"]) == was_excluded == earlier
        assert ours.trained == coded["trained"] == [*earlier, output_of(mine["id"], "sample_ids")]
        assert gear_state == {
            "iteration_settings": {"slot": "iteration_settings", "step": f"i{number}_route_settings"},
            "selection_source": {"slot": "accumulated_selection", "step": f"i{number}_select_accumulate"},
        }
        _kept(ours)
    assert next(records, None) is None


def test_the_selecting_entry_records_the_rounds_new_ids_and_no_other_entry_does():
    """The record is the selecting entry's own ``sample_ids`` - the link the train builder records
    today. The accumulate entry's ids hold every earlier round's again, so it records nothing;
    neither do the seeds and the score entries of ``hybrid_mining``."""
    for defaults in (KNN, HYBRID):
        *helpers, mine, accumulate = layout_mine(request(MINE, defaults=defaults))["build"]
        assert mine["record"] == {"trained": ["sample_ids"]} and "id" not in mine
        assert all("record" not in entry and "id" in entry for entry in (*helpers, accumulate))
    assert all("record" not in entry for entry in layout_route(request(ROUTE))["build"])


def test_mine_before_any_route_uses_the_workflows_policy_like_the_python_builder():
    case = {"method": "knn_embedding", "epochs": False, "answerer": Answerer.POLICY, "kinds": None}
    ours, gear_state = _plan(case), {}
    ours.slots["routing"] = output_of("routed")
    lay_out(ours, MINE, gear_state)
    assert recorded(ours) == Expected().from_coded(_coded(coded_layouts()["mine_before_route"], []), 0)
    assert recorded(ours)["steps"][0]["input"]["configuration"] == POLICY


def test_the_layout_input_is_json_and_fits_the_input_schema():
    case = {"method": "hybrid_mining", "epochs": True, "answerer": Answerer.AGENT, "kinds": None}
    document = layout_input(_plan(case), ROUTE, {})
    assert json.loads(json.dumps(document)) == document
    Draft202012Validator(ROUTE_INPUT_SCHEMA).validate(document)
    assert layout_route(document) == decide_route(document)


def decide_route(document):
    call = DecisionCall(document, None, ask=False)
    return DECISIONS[ROUTE_COMPONENT]["decide"](call)["decision"]
