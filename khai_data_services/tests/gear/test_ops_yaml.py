# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ops.yaml's entries check out against the code: the schema, the component ids the catalog
knows, the operation each component runs as (for a component tao-khai ran as a Job of its own:
what its ``JOB_COMPONENTS`` held, ``fixtures/coded_layouts.json``), the request keys this gear's build
lists and layouts send (``gear/steps.yaml``, ``gear/decisions/layouts``), the dataset service the
``mine`` layout's ``prepare`` asks for, and — when khai.op is importable — the describe tables."""
import importlib.util
from pathlib import Path

import pytest
import yaml
from khai.core.cv.vocab import ComponentId, Operation
from khai.core.cv.workflows.declarations import load_components
from khai.op.container import describe
from khai_data_services.gear.decisions.layouts import layout_mine, layout_route
from khai_data_services.gear.names import OPERATIONS
from layout_support import coded_layouts, described_methods

PACKAGE = Path(__file__).resolve().parents[2]  # khai_data_services/
OPS = yaml.safe_load((PACKAGE / ".agents" / "skills" / "khai-data-gear" / "references" / "ops.yaml").read_text())["ops"]
PATTERNS = ("analyze.<model>.<task>",)
# the step types this gear declares (``gear/steps.yaml``): ``started_by`` names them; the builders
# are tao-khai's generic builder for the ``build``-list steps, so ``gear.STEPS`` is not the catalog
GEAR_STEPS = yaml.safe_load((PACKAGE / "gear" / "steps.yaml").read_text())
# the gear's own components (``gear/components.yaml``): name -> its operation, uses and schemas
GEAR_COMPONENTS = load_components(PACKAGE / "gear")


def test_every_entry_has_the_full_schema():
    for entry in OPS:
        for key in ("name", "summary", "stack", "started_by", "components", "inputs", "outputs", "methods"):
            assert key in entry, (entry.get("name"), key)
        assert entry["name"] in {*Operation.values(), *OPERATIONS}
        assert set(entry["started_by"]) <= set(GEAR_STEPS)


def test_every_component_is_a_catalog_id_or_the_documented_pattern():
    known = {member.value for member in ComponentId} | set(GEAR_COMPONENTS)
    for entry in OPS:
        for component in entry["components"]:
            assert component in known or component in PATTERNS, (entry["name"], component)


def test_every_component_runs_as_the_entry_operation():
    for entry in OPS:
        for component in entry["components"]:
            if component in GEAR_COMPONENTS:
                assert GEAR_COMPONENTS[component]["operation"] == entry["name"], (entry["name"], component)
            member = ComponentId(component) if component in {m.value for m in ComponentId} else None
            if member is None:
                continue
            assert coded_layouts()["job_components"][member.value] == entry["name"], (entry["name"], component)


def _layouts():
    """What the ``route`` and ``mine`` layouts return for either mining method."""
    hybrid = described_methods()["mining.hybrid_mining"]["defaults"]
    binding = {"failure_kinds": ["miss"], "supports_epochs": False, "config": {}}
    params = {"top_k": 5, "max_samples": 10, "similarity_threshold": 0.0, "chunk_size": 512}
    options = {"heldout": ["benchmark"], "query": "proxy", "pool": "mining_pool"}
    datasets = {role: {"uri": f"file:///{role}"} for role in ("proxy", "mining_pool")}
    laid_out = []
    for mining in ({"default": "knn_embedding", "knn_embedding": params},
                   {"default": "hybrid_mining", "hybrid_mining": hybrid},
                   {"default": "deterministic_v2", "deterministic_v2": {"neighbors_per_query": 2, "max_samples": 4}}):
        state = {
            "binding": binding, "datasets": datasets,
            "snapshots": {role: {"embedding_spaces": ["space.v1"]} for role in datasets},
            "defaults": {"embedding_roles": list(datasets), "methods": {"mining": mining}},
        }
        for step_id, layout in (("route", layout_route), ("select", layout_mine)):
            request = {"schema_version": 1, "step_id": step_id, "options": options, "state": state}
            laid_out.append(layout(request))
    return laid_out


def _laid_out_entries():
    """Every build entry this gear lays out: the declared ``build`` lists and what the layouts
    return."""
    entries = [entry for spec in GEAR_STEPS.values() for entry in spec.get("build") or []]
    return entries + [entry for layout in _layouts() for entry in layout["build"]]


def test_the_dataset_service_the_mine_layout_prepares_is_an_entry_with_its_options_as_inputs():
    """The ``prepare`` of the neighbour selector's mine layout names a dataset service, not a
    component: the entry of that operation is started by ``mine`` and lists the Job's options."""
    prepared = [job for layout in _layouts() for job in layout.get("prepare", [])]
    assert [job["operation"] for job in prepared] == ["check_embeddings"]
    entry = next(entry for entry in OPS if entry["name"] == prepared[0]["operation"])
    assert entry["started_by"] == ["mine"] and entry["components"] == []
    assert sorted(prepared[0]["options"]) == sorted(entry["inputs"])


def test_the_request_keys_the_gear_sends_are_inputs():
    """The fields a build list or a layout puts in a component's request are the inputs of the
    entry that lists the component (a request sent whole, as one reference, names no field)."""
    sent = {}
    for entry in _laid_out_entries():
        fields = {key for key in entry["request"] if not key.startswith("$")}
        if isinstance(entry.get("component"), str) and fields:
            sent.setdefault(entry["component"], set()).update(fields)
    listed = {component for entry in OPS for component in entry["components"]}
    assert listed & set(sent) == listed - set(PATTERNS)
    for entry in OPS:
        for component in set(entry["components"]) & set(sent):
            assert sent[component] <= set(entry["inputs"]), (entry["name"], component)


def _describe():
    if importlib.util.find_spec("khai.op") is None:
        return None
    return describe()


def test_the_entries_match_what_the_installed_stacks_describe():
    document = _describe()
    if document is None:
        pytest.skip("khai.op is not importable here")
    stacks = document["capabilities"]["stacks"]
    skipped = [entry["name"] for entry in OPS if entry["stack"] not in stacks]
    for entry in OPS:
        if entry["stack"] not in stacks:
            continue
        assert entry["name"] in document["operations"]
        assert entry["methods"] == stacks[entry["stack"]][entry["name"]]
    if skipped:
        pytest.skip(f"no installed stack for: {skipped}")
