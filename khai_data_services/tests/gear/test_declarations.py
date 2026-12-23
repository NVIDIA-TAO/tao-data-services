# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gear's declarations (``gear/``: ``gear.yaml``, ``steps.yaml``, ``components.yaml``,
``workflows/``) are written as spec 5.4 says and validate with tao-khai's declaration checks;
tao-khai declares no catalog of its own, so each declared step type and workflow is checked on its
own (``build`` lists against the build grammar, workflows with ``check_workflow``). A key the
installed tao-khai checker does not know yet is listed in ``REFUSED`` and left out of what the
checker is given; the files keep it. A workflow file is named ``workflows/<id>.yaml`` there."""

import importlib.util
import json
import warnings
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from jsonschema import Draft202012Validator
from khai.core.cv.schema.workflow import Workflow
from khai.core.cv.vocab import COMPONENT_VERSION, Answerer, Role, StopCause, StopReason
from khai.core.cv.workflows.declarations import (
    Declarations,
    StepNames,
    check_layout,
    installed,
    load_components,
)
from khai.core.cv.workflows.engine import ENGINE_ENTRY
from khai.core.cv.workflows.steps import StepType, options
from khai.core.cv.workflows.steps import steps as step_catalog
from khai.core.cv.workflows.validate import check_workflow
from khai.harness.cv.runner import steps as engine_steps
from khai.harness.cv.runner.steps import StepPlan
from khai.op.decisions import DecisionCall
from khai.op.plugins import active as active_plugins
from khai_data_services.gear.decisions import DECISIONS
from khai_data_services.gear.decisions.layouts import (
    MINE_OUTPUT_SCHEMA,
    MINE_STOPS,
    ROUTE_OUTPUT_SCHEMA,
    ROUTE_STOPS,
    SEEDS_STOPS,
    layout_mine,
)
from khai_data_services.gear.names import STOP_CAUSES
from khai_data_services.ops.plugin import PLUGIN
from layout_support import refused_records

PACKAGE = Path(__file__).resolve().parents[2]
GEAR = PACKAGE / "gear"
FILES = ("gear.yaml", "steps.yaml", "components.yaml", "schemas.yaml")
POINTS = ("failure_modes", "iteration_settings", "routing")
WORKFLOW_FILES = ("workflows/deft.yaml", "workflows/deft_mining.yaml")
RESULT_COMPONENT = "data.result"
# Every key spec 5.4 adds to the declarations, as (file, path): a mapping key, a ``gives`` item,
# or the whole file (an empty path); and the workflows' ``result``: the decision that gives the
# gear's part of a stage result once the workflow's run has ended.
SPEC_KEYS = (
    ("gear.yaml", ("addresses",)),
    ("gear.yaml", ("state",)),
    ("gear.yaml", ("workflow",)),
    ("gear.yaml", ("defaults",)),
    ("gear.yaml", ("result",)),
    ("gear.yaml", ("guide",)),
    *(("gear.yaml", ("decisions", point, key)) for point in POINTS for key in ("answer", "guide")),
    ("steps.yaml", ("route", "layout")),
    ("steps.yaml", ("mine", "layout")),
    ("steps.yaml", ("route", "sections")),
    ("steps.yaml", ("mine", "sections")),
    ("steps.yaml", ("route", "gives", "iteration_settings")),
    ("steps.yaml", ("mine", "gives", "accumulated_selection")),
    ("steps.yaml", ("mine", "gives", "mining_scores")),
    ("components.yaml", ()),
    *((name, ("result",)) for name in WORKFLOW_FILES),
)
# What a layout returns that tao-khai may not take yet, as (component, path): into its build list,
# the mining entry's record of the ids trained on; into its decision, the ``prepare`` of the
# neighbour selector's mine layout (the embeddings check the engine runs before the entries).
MINE_PREPARE = ("data.mine.layout", ("prepare",))
LAYOUT_KEYS = (("data.mine.layout", (0, "record", "trained")), MINE_PREPARE)
# The spec keys tao-khai's checker refuses (``test_the_checker_refuses_only_the_listed_spec_keys``
# warns about each one it now takes, so a key leaves this list as tao-khai learns it).
REFUSED = frozenset()
# Option types tao-khai keeps for every gear (spec 5.4): the generic ones and the shared request
# types.
SHARED_TYPES = {"boolean", "integer", "number", "text", "texts", "object", "role", "roles", "slot", "deployment"}


def _yaml(path: Path):
    return yaml.safe_load(path.read_text()) or {}


def _files() -> dict:
    """The gear's three declaration files as the checks read them, by file name:
    ``components.yaml`` through ``load_components`` (its ``$defs`` expanded)."""
    return {name: (load_components(GEAR) if name == "components.yaml" else _yaml(GEAR / name))
            for name in FILES}


def _workflows() -> dict:
    return {path.stem: _yaml(path) for path in sorted((GEAR / "workflows").glob("*.yaml"))}


def _declared() -> dict:
    """Everything the gear declares, by file name: the three files and each workflow file."""
    workflows = {f"workflows/{workflow_id}.yaml": config for workflow_id, config in _workflows().items()}
    return {**_files(), **workflows}


def _without(files: dict, keys) -> dict:
    """``files`` without the spec ``keys``: a mapping key or a list item dropped, a whole file left
    out."""
    kept = deepcopy(files)
    for name, path in keys:
        if not path:
            kept.pop(name, None)
            continue
        node = kept[name]
        for part in path[:-1]:
            node = node[part]
        if isinstance(node, list):
            node.remove(path[-1])
        else:
            del node[path[-1]]
    return kept


def _document(files: dict) -> dict:
    """The declarations document of ``files`` (``_declared``): the gear's entry, as an image
    describes it."""
    workflows = {Path(name).stem: config for name, config in files.items() if name.startswith("workflows/")}
    entry = {"gear": files["gear.yaml"],
             "steps": {name: step for name, step in files["steps.yaml"].items() if name != "slots"},
             "slots": files["steps.yaml"].get("slots", {}), "workflows": workflows}
    if "components.yaml" in files:
        entry["components"] = files["components.yaml"]
    return {"gears": {files["gear.yaml"]["name"]: entry}}


def _checked(files: dict) -> Declarations:
    """``files`` through tao-khai's checks: the document's shape, then every step type (its option
    types, slots and build list) and every workflow's shape; ``ValueError`` when one refuses."""
    declarations = Declarations.model_validate(_document(files))
    with installed(declarations):
        step_catalog()
    for workflow_id, config in declarations.workflows().items():
        Workflow.check(config, f"workflow {workflow_id}")
    return declarations


def _refused() -> set:
    """The spec keys the installed tao-khai checker refuses: each one added alone to the files
    without any of them."""
    refused = set()
    for key in SPEC_KEYS:
        try:
            _checked(_without(_declared(), [other for other in SPEC_KEYS if other != key]))
        except ValueError:
            refused.add(key)
    return refused


def _refused_prepare(layout: dict) -> set:
    """``MINE_PREPARE`` when the installed checker of a layout decision (``check_layout``) takes
    ``layout`` only without its ``prepare``; ``layout`` holds no ``record`` the grammar refuses."""
    files = _files()
    names = StepNames(frozenset(files["steps.yaml"]["mine"]["options"]), frozenset(files["gear.yaml"]["state"]))
    try:
        with installed({"gears": {"data": {"preparations": _yaml(GEAR / "preparations.yaml")}}}):
            check_layout(layout, names)
    except ValueError:
        check_layout({key: part for key, part in layout.items() if key != "prepare"}, names)
        return {MINE_PREPARE}
    return set()


def _refused_layout_keys() -> set:
    """The ``LAYOUT_KEYS`` the installed tao-khai refuses of what the neighbour selector's mine
    layout returns: the ``record`` lists its build grammar does not take and, with those left
    out, the decision's ``prepare``."""
    site = {"methods": {"mining": {
        "default": "knn_embedding", "knn_embedding": {
            "top_k": 5, "max_samples": 100, "similarity_threshold": 0.3, "chunk_size": 512,
        },
    }}}
    checked = {"heldout": [], "query": "proxy", "pool": "mining_pool"}
    staged = {"proxy": {"uri": "file:///proxy"}, "mining_pool": {"uri": "file:///mining_pool"}}
    least = {"schema_version": 1, "step_id": "select", "options": checked, "state": {
        "defaults": site, "datasets": staged,
        "snapshots": {role: {"embedding_spaces": ["space.v1"]} for role in staged}}}
    layout = layout_mine(least)
    records = refused_records(layout["build"])
    for index, name in records:
        del layout["build"][index]["record"][name]
    return {("data.mine.layout", (index, "record", name)) for index, name in records} | _refused_prepare(layout)


def _declarations() -> Declarations:
    """The gear's declarations as the installed tao-khai checker takes them: the files without
    the spec keys it refuses."""
    return _checked(_without(_declared(), _refused()))

def _gear_step_types():
    """The step types this repo declares: the installed ones without the engine's own
    (``run_code``, ``evaluate_predictions`` — ``khai.core.cv.workflows.engine``), which every image
    runs and no gear declares."""
    return {name: entry for name, entry in _declarations().step_types().items()
            if name not in ENGINE_ENTRY["steps"]}



def _generator():
    """``scripts/make_declarations.py``, loaded from its file."""
    path = Path(__file__).resolve().parents[2] / "scripts" / "make_declarations.py"
    spec = importlib.util.spec_from_file_location("make_declarations", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_documents_validate():
    assert _declarations().gears


def test_the_checker_refuses_only_the_listed_spec_keys():
    """Without the spec keys the files pass; each key the checker refuses is in ``REFUSED``, and
    a listed key it takes by now is reported so the list shrinks."""
    assert _checked(_without(_declared(), SPEC_KEYS)).gears
    refused = _refused() | _refused_layout_keys()
    assert refused <= REFUSED, f"the checker refuses keys not listed: {sorted(refused - REFUSED)}"
    assert REFUSED <= set(SPEC_KEYS) | set(LAYOUT_KEYS)
    for name, path in sorted(REFUSED - refused, key=str):
        where = ".".join(str(part) for part in path) or "(the file)"
        warnings.warn(f"tao-khai takes {name} {where} now: drop it from REFUSED")


def test_the_generated_schemas_are_the_ones_the_code_gives():
    """``components.yaml``, the decisions' ``answer``, the ``result`` and the policy options'
    ``schema`` are what ``scripts/make_declarations.py`` generates."""
    assert _generator().documents() == _files()


# ---- gear.yaml (spec 5.4) ------------------------------------------------------------------------
def test_gear_yaml_says_what_the_gear_works_on_and_runs():
    gear = _files()["gear.yaml"]
    assert gear["addresses"] == ["task"]
    assert gear["workflow"] == "deft_mining" and gear["workflow"] in _workflows()
    assert gear["guide"].strip() and "rounds" in gear["guide"]
    assert PLUGIN.gear_root == GEAR


def _known_causes() -> set:
    """The stop causes a step of this gear may name: the engine's own and the gear's (``stops``)."""
    return {*StopCause.values(), *_files()["gear.yaml"]["stops"]}


def test_gear_yaml_gives_each_of_the_gears_stop_causes_a_contract_reason():
    """The gear's causes are its own text (``gear/names``); tao-khai reports the reason the
    gear declares for each and refuses an engine cause or an unknown reason there."""
    stops = _files()["gear.yaml"]["stops"]
    assert set(stops) == set(STOP_CAUSES)
    assert not set(stops) & set(StopCause.values())
    assert set(stops.values()) <= set(StopReason.values())
    assert _declarations().stop_reasons() == stops
    for layout_stops in (ROUTE_STOPS, MINE_STOPS, SEEDS_STOPS):
        assert {stop["cause"] for stop in layout_stops} <= set(stops)


def test_the_state_names_are_the_ones_the_layouts_set():
    gear = _files()["gear.yaml"]
    set_by_layouts = set(ROUTE_OUTPUT_SCHEMA["properties"]["state"]["properties"]) | set(
        MINE_OUTPUT_SCHEMA["properties"]["state"]["properties"]
    )
    assert set(gear["state"]) == set_by_layouts == {"iteration_settings", "selection_source"}
    assert len(gear["state"]) == len(set(gear["state"]))


def test_the_defaults_fit_their_schema():
    defaults = _files()["gear.yaml"]["defaults"]
    assert set(defaults) == {"values", "schema"}
    validator = Draft202012Validator(defaults["schema"])
    Draft202012Validator.check_schema(defaults["schema"])
    validator.validate(defaults["values"])
    assert defaults["values"] == {
        "budget_splits": {"teacher": 0.9, "reserve": 0.1},
        "embedding_roles": ["proxy", "mining_pool"],
    }
    assert sum(defaults["values"]["budget_splits"].values()) == 1
    assert "methods" not in defaults["values"]  # the engine fills the resolved method defaults
    assert not validator.is_valid({**defaults["values"], "embedding_roles": []})


def test_the_result_is_the_deft_rounds():
    result = _files()["gear.yaml"]["result"]
    Draft202012Validator.check_schema(result)
    assert set(result["properties"]) == {"rounds", "baseline"}
    Draft202012Validator(result).validate(
        {
            "rounds": [
                {
                    "iteration": 0,
                    "baseline": {
                        "value": 0.4,
                        "metric": "retrieval_map",
                        "evaluation": {"step": "baseline", "result": None},
                    },
                    "decisions": [],
                }
            ]
        }
    )


def test_each_decision_point_declares_its_answer_and_its_guide():
    declared = _files()["gear.yaml"]["decisions"]
    assert set(declared) == set(POINTS)
    for point, entry in declared.items():
        assert set(entry) == {"component", "summary", "answer", "guide"}, point
        Draft202012Validator.check_schema(entry["answer"])
        assert entry["guide"].strip() and DECISIONS[entry["component"]]["point"] == point


def test_a_recommendation_is_an_answer_under_the_declared_schema():
    """What each point recommends when it asks fits the ``answer`` ``gear.yaml`` declares."""
    declared = _files()["gear.yaml"]["decisions"]
    failure = {"id": "f1", "kind": "missed", "slice": None, "rank": 1, "sample_ids": ["a"]}
    policy = {"embedding_space": "s", "top_k": 5, "max_samples": 10, "similarity_threshold": 0.0, "chunk_size": 512}
    settings = {"schema_version": 1, "round": 1, "rounds": 2, "configuration": policy, "epochs": 3, "evidence": {}}
    inputs = {"failure_modes": {"report": {"failures": [failure]}}, "iteration_settings": settings}
    for point, request in inputs.items():
        entry = declared[point]
        asked = DECISIONS[entry["component"]]["decide"](DecisionCall(request, None, ask=True))["pending"]
        Draft202012Validator(entry["answer"]).validate(asked["recommendation"])
    routes = {"schema_version": 1, "routes": {"missed": "mine"}, "rationale": "the pool has similar samples"}
    Draft202012Validator(declared["routing"]["answer"]).validate(routes)


def test_the_deft_workflows_name_the_decision_that_gives_the_gears_result():
    """Each DEFT workflow names ``data.result``: a registered decision without a decision point,
    declared in ``components.yaml`` with the schemas the code gives."""
    assert {f"workflows/{workflow_id}.yaml" for workflow_id in _workflows()} == set(WORKFLOW_FILES)
    for workflow_id, config in _workflows().items():
        assert config["result"] == RESULT_COMPONENT, workflow_id
    registered = DECISIONS[RESULT_COMPONENT]
    assert registered["point"] is None
    declared = _files()["components.yaml"][RESULT_COMPONENT]
    assert declared["operation"] is None
    assert declared["result"] == json.loads(json.dumps(registered["output_schema"]))


# ---- components.yaml (spec 5.4) ------------------------------------------------------------------
def test_every_component_is_declared_whole():
    components = _files()["components.yaml"]
    for name, entry in components.items():
        extra = {"bound", "kind"} if entry.get("bound") else {"kind"} if name == "inspect.pool.remaining" else set()
        assert set(entry) == {"operation", "uses", "summary", "request", "result"} | extra, name
        assert set(entry["uses"]) == {"methods", "values"} and entry["summary"].strip(), name
        Draft202012Validator.check_schema(entry["request"])
        Draft202012Validator.check_schema(entry["result"])


def test_a_component_without_an_operation_is_a_registered_decision():
    components = _files()["components.yaml"]
    decided = {name for name, entry in components.items() if entry["operation"] is None}
    assert decided == set(DECISIONS)
    for name in decided:
        assert components[name]["request"] == json.loads(json.dumps(DECISIONS[name]["input_schema"]))
    worked = {name: entry["operation"] for name, entry in components.items() if entry["operation"]}
    assert worked == {
        "task.analyze": "analyze",
        "inspect.pool.remaining": "profile",
        "select.annotated.embedding-neighbors": "mine",
        "select.annotated.deterministic-v2": "mine",
        "select.annotated.mining-scores": "select",
        "select.accumulated": "mine",
    }
    assert all(operation in PLUGIN.operations for operation in worked.values())
    for selector in ("select.annotated.embedding-neighbors", "select.annotated.deterministic-v2",
                     "select.annotated.mining-scores"):
        assert components[selector]["uses"] == {"methods": ["mining"], "values": []}


def _named_components(entries) -> set:
    """The components a build list names by a literal id (a helper's ``prepare`` included)."""
    named = set()
    for entry in entries:
        for call in (entry, entry.get("prepare") or {}):
            if isinstance(call.get("component"), str):
                named.add(call["component"])
    return named


def test_the_steps_call_only_declared_or_engine_components():
    """A build list or a layout names the gear's own components (declared here), the engine's
    (the KPI checker and the pool check) or a reference the engine resolves."""
    engine = {"decide.branch.kpi-config", "inspect.pool.remaining"}
    declared = set(_files()["components.yaml"])
    steps = {name: step for name, step in _files()["steps.yaml"].items() if name != "slots"}
    named = set()
    for spec in steps.values():
        named |= _named_components(spec.get("build") or [])
        if "layout" in spec:
            named.add(spec["layout"])
            assert DECISIONS[spec["layout"]]["point"] is None
    for layout in (ROUTE_OUTPUT_SCHEMA, MINE_OUTPUT_SCHEMA):
        items = layout["properties"]["build"]["items"]
        assert items["required"] == ["request"]
        assert items["anyOf"] == [
            {"required": ["component"]},
            {"required": ["capability", "of"]},
        ]
    assert named - engine <= declared
    assert {"data.route.layout", "data.mine.layout"} <= named


# ---- steps.yaml (spec 5.4) -----------------------------------------------------------------------
def test_no_option_uses_a_named_type_of_one_gear():
    steps = _files()["steps.yaml"]
    for name, spec in steps.items():
        for option, declared in (spec.get("options") or {}).items():
            assert declared["type"] in SHARED_TYPES, f"{name}.{option}: {declared['type']}"
    for name in ("route", "mine"):
        assert "policy" not in steps[name]["options"]


def test_a_step_type_is_laid_out_by_a_build_list_or_a_layout_never_both():
    steps = _files()["steps.yaml"]
    assert {name for name, spec in steps.items() if "layout" in spec} == {"route", "mine"}
    assert not [name for name, spec in steps.items() if "layout" in spec and "build" in spec]
    assert steps["route"]["gives"] == ["routing", "iteration_settings"]
    assert steps["mine"]["gives"] == ["selection", "accumulated_selection", "mining_scores"]


def test_the_steps_needing_a_round_declare_the_round_section():
    """``route`` and ``mine`` stand in ``round`` only: the settings Job their layouts emit reads the
    iteration's ``round``, which its input schema bounds below by 1 — the checker refuses them
    elsewhere. Every other step stands in any part."""
    steps = _files()["steps.yaml"]
    for name, spec in steps.items():
        assert spec.get("sections") == (["round"] if name in {"route", "mine"} else None), name


def test_each_step_type_validates():
    """Every step type validates as a ``StepType`` and is filed under this gear's document
    (``data_gear``: none carries its own ``gear`` field)."""
    for name, (gear, spec) in _gear_step_types().items():
        StepType.model_validate_json(json.dumps({**spec, "gear": gear}))
        assert gear == "data_gear", name


def _gear_document(root: Path) -> dict:
    """One plug-in's ``capabilities.gears`` entry, read the way ``describe`` reads it: ``gear.yaml``
    when the image is a gear of its own (a second image of a gear ships ``steps.yaml`` only), its
    ``steps.yaml`` and its ``workflows/``."""
    gear = _yaml(root / "gear.yaml") if (root / "gear.yaml").is_file() else None
    workflows = {}
    folder = root / "workflows"
    if folder.is_dir():
        for path in sorted(folder.glob("*.yaml")):
            workflows[path.stem] = _yaml(path)
    steps = _yaml(root / "steps.yaml")
    return {
        "gear": gear,
        "steps": {name: step for name, step in steps.items() if name != "slots"},
        "slots": steps.get("slots", {}),
        "workflows": workflows,
    }


def _joined() -> Declarations:
    """This gear's declarations joined with the other installed stacks' ``gear/`` documents — the
    join the host's ``Offers`` reads off the describe documents (gears never import each other;
    they meet in the installed plug-ins). This repository's own ``gear/`` wins a name clash: it is
    the document under test."""
    gears = {}
    for plugin in active_plugins():
        if plugin.gear_root is not None:
            document = _gear_document(plugin.gear_root)
            name = (document["gear"] or {}).get("name") or plugin.name
            gears[name] = document
    gears.update(_declarations().gears)
    return Declarations.model_validate({"gears": gears})


def _step_names(node) -> set:
    """Every step type name a workflow config references, wherever it nests."""
    names = set()
    if isinstance(node, dict):
        if isinstance(node.get("step"), str):
            names.add(node["step"])
        for value in node.values():
            names |= _step_names(value)
    elif isinstance(node, list):
        for item in node:
            names |= _step_names(item)
    return names


def test_each_workflow_validates():
    """The full catalog check where every referenced step type is declared (every stack installed);
    a workflow naming a step of a gear that is not installed here gets the shape check alone — the
    joined catalog's rules are tao-khai's suites' check."""
    with installed(_joined()):
        catalog = step_catalog()
        for workflow_id, config in _declarations().workflows().items():
            if _step_names(config) <= set(catalog):
                check_workflow(deepcopy(config), f"workflow {workflow_id}")
            else:
                Workflow.check(config, workflow_id)


# ---- build lists (spec 5.4) ----------------------------------------------------------------------
# The step types whose Jobs ``steps.yaml`` lays out. Every other step type of this gear has no
# ``build`` list on purpose: ``augment``, ``generate``, ``auto_label`` and ``verify`` are not built
# (tao-khai fails ``not_implemented``); ``route`` and ``mine`` branch on the site's mining method
# and add or read the iteration's settings step, which a build template cannot say: each names
# its ``layout`` decision (``gear/decisions/layouts``, ``test_decision_layouts.py``).
BUILT = {"check_pool", "analyze", "check"}


def _build_lists():
    """``{step type: its build list}`` for the step types that declare one."""
    return {
        name: spec["build"]
        for name, (_, spec) in _gear_step_types().items()
        if spec.get("build") is not None
    }


def test_the_build_lists_are_the_expected_ones():
    assert set(_build_lists()) == BUILT


def test_each_build_list_stays_inside_the_build_grammar():
    """tao-khai refuses a list that uses a form or field outside its build grammar when the step
    catalog loads (``declarations.check_build``; the grammar's table is the docstring of
    ``khai.harness.cv.runner.steps.build``). Beyond that, a list gives only the slots its step type
    declares and stops with known causes."""
    with installed(_declarations()):
        catalog = step_catalog()
    for name, entries in _build_lists().items():
        assert entries and catalog[name].build is not None, name
        for entry in entries:
            for slot in entry.get("give", {}):
                assert slot in catalog[name].gives, f"{name} gives {slot}, not declared in gives"
            for stop in entry.get("stop_if", []):
                if "cause" in stop:
                    assert stop["cause"] in _known_causes(), name


def test_a_build_list_outside_the_grammar_is_refused():
    """The check above is tao-khai's: one unknown form in one of this gear's lists and the step
    catalog does not load."""
    document = _declarations().model_dump()
    (gear,) = document["gears"].values()
    name = min(BUILT)
    entry = {**gear["steps"][name]["build"][0], "request": {"field": {"$no_such_form": "x"}}}
    gear["steps"][name] = {**gear["steps"][name], "build": [entry]}
    refused = pytest.raises(ValueError, match=rf"{name} build entry 0: unknown form \{{\$no_such_form")
    with refused, installed(document):
        step_catalog()


def _plan(state):
    """A plan in a round with every dataset role and a toy binding, in ``state``: its ``slots``
    and any of ``kpi``, ``scoring``, ``answerer``, ``patience``, ``round``, ``rounds``, ``trained``
    and ``kept``."""
    binding = SimpleNamespace(
        model="toy-model",
        pack="packs/toy",
        config={"lr": 0.01},
        options={},
        spec=SimpleNamespace(analyzer="analyze.toy-model.referring", failure_kinds=("miss",)),
    )
    plan = StepPlan(
        None,
        binding,
        checkpoint={"uri": "file:///start.pth"},
        datasets={role: {"uri": f"file:///{role}"} for role in Role.values()},
        kpi=deepcopy(state.get("kpi")),
        scoring=deepcopy(state.get("scoring")),
        snapshots={},
        answerer=state.get("answerer", Answerer.POLICY),
        patience=state.get("patience", 1),
    )
    plan.part = "round"
    plan.round, plan.rounds = state.get("round", 0), state.get("rounds", 0)
    plan.slots.update(deepcopy(state.get("slots", {})))
    plan.trained = deepcopy(list(state.get("trained", ())))
    plan.kept = deepcopy(list(state.get("kept", ())))
    return plan


def _laid_out(builder, entry, state):
    """What ``builder`` records for step ``entry`` on a fresh plan in ``state``, as JSON data."""
    plan = _plan(state)
    builder(plan, entry.get("id", entry["step"]), options(entry))
    recorded = {"steps": plan.steps, "slots": plan.slots, "sources": plan.sources,
                "kept": plan.kept, "trained": plan.trained}
    return json.loads(json.dumps(recorded))


def _job(step_id, component, request, **more):
    """A step of the graph as ``StepPlan.add`` records it in a round."""
    return {"id": step_id, "component": component, "version": COMPONENT_VERSION, "input": request,
            **more, "part": "round"}


KPI = {
    "objectives": [{"task": "retrieval", "metric": "map", "direction": "maximize", "target": 0.9}]
}
SELECTED = {"$from": "i1_select", "path": ["sample_ids"]}
REQUEST = {"$from": "predict", "path": ["analysis_request"]}
EARLIER_REPORT = {"$from": "i1_gap", "path": []}
EVALUATION = {"$from": "i2_score", "path": []}
SELECTION = {"$from": "i2_mine", "path": [], "else": {"$from": "i1_mine", "path": []}}
KEPT = {"$from": "i1_best", "path": ["accepted"]}
DEPLOYMENT = {"device": "orin", "runtime": "trt"}
# The checker's stop rules: a verdict with one of these causes ends the run's loop with it.
BRANCH_STOPS = [
    {"path": ["cause"], "op": "eq", "value": cause, "reason": cause}
    for cause in ("kpi_target_reached", "budget_exhausted", "graph_completed",
                  "annotated_pool_exhausted", "no_improvement")
]
# (step entry, plan state, the Jobs the step adds, the slots and run state after it)
CASES = [
    (
        {"step": "check_pool", "id": "reuse"},
        {"trained": [SELECTED]},
        [
            _job(
                "reuse",
                "inspect.pool.remaining",
                {"schema_version": 1, "pool": {"uri": "file:///mining_pool"}, "exclude": [SELECTED]},
                stop_if=[{"path": ["count"], "op": "eq", "value": 0,
                          "reason": "annotated_pool_exhausted"}],
            )
        ],
        {},
    ),
    (
        {"step": "analyze", "id": "gap"},
        {"slots": {"analysis_request": REQUEST, "report": EARLIER_REPORT}},
        [_job("gap", "analyze.toy-model.referring", REQUEST)],
        {"slots": {"report": {"$from": "gap", "path": [], "else": EARLIER_REPORT}}},
    ),
    (  # after the baseline: nothing was selected yet, the policy answers
        {"step": "check"},
        {"slots": {"evaluation": EVALUATION}, "kpi": KPI, "rounds": 2},
        [
            _job(
                "check",
                "decide.branch.kpi-config",
                {"schema_version": 1, "evaluation": EVALUATION, "kpi": KPI,
                 "progress": {"round": 0, "rounds": 2, "kept": [], "patience": 1}, "ask": False},
                stop_if=BRANCH_STOPS,
            )
        ],
        {},
    ),
    (  # in a round: the latest selection's count, an asking answerer, a deployment
        {"step": "check", "id": "i2_check", "deployment": DEPLOYMENT},
        {"slots": {"evaluation": EVALUATION, "selection": SELECTION}, "kpi": KPI, "kept": [KEPT],
         "answerer": Answerer.AGENT, "patience": 2, "round": 2, "rounds": 3},
        [
            _job(
                "i2_check",
                "decide.branch.kpi-config",
                {"schema_version": 1, "evaluation": EVALUATION, "kpi": KPI,
                 "progress": {"round": 2, "rounds": 3, "kept": [KEPT], "patience": 2,
                              "selected": {"$from": "i2_mine", "path": ["count"]}},
                 "ask": True, "deployment": DEPLOYMENT},
                stop_if=BRANCH_STOPS,
            )
        ],
        {},
    ),
]


def test_each_build_list_lays_out_its_jobs():
    """The generic builder turns each ``build`` list into the expected Jobs, slots and run state.
    (tao-khai's Python builders, which this test also ran while tao-khai carried them, never
    covered a step type of ``BUILT``: there is no recorded builder to compare with.)"""
    assert {entry["step"] for entry, _, _, _ in CASES} == BUILT
    with installed(_declarations()):
        for entry, state, steps, after in CASES:
            name = entry["step"]
            built = engine_steps.builder(name)
            assert built.__module__ == "khai.harness.cv.runner.steps.build", name
            recorded = _laid_out(built, entry, state)
            assert recorded["steps"] == steps, name
            slots = after.get("slots", {})
            assert {slot: recorded["slots"][slot] for slot in slots} == slots, name
            assert recorded["kept"] == after.get("kept", state.get("kept", [])), name
