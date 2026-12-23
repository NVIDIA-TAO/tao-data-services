# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``select.annotated.mining-scores``: the selection from saved mining scores as a ``select`` Job's
component. On the recorded score files it selects what the single ``mine`` Job selected, and it
refuses scores that were computed for another report, another reuse ledger or another pool.
"""

from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator
from khai_data_services.ops.plugin import PLUGIN, _components
from khai_data_services.ops.select import (
    SCORED_SELECTOR,
    ScoredSelector,
    scored_schemas,
)
from mining_golden import HYBRID_CASES, recorded


def request_of(staged, **changes):
    """The component's request for the recorded case, with ``changes`` on top."""
    request = {
        "schema_version": 1,
        "report": staged.report,
        "pool": staged.datasets["mining_pool"],
        "heldout": [staged.datasets["benchmark"]],
        "policy": staged.request["policy"],
        "exclude": [staged.request["exclude"]],
        "scores": staged.scores,
    }
    return {**request, **changes}


@pytest.mark.parametrize("case", HYBRID_CASES)
def test_the_component_selects_what_the_single_mine_job_selected(tmp_path, case):
    staged = recorded(case, tmp_path)
    request, (inputs, outputs) = request_of(staged), scored_schemas()
    Draft202012Validator(inputs).validate(request)

    selection = ScoredSelector().invoke_with_context(request, staged.context())

    Draft202012Validator(outputs).validate(selection)
    selected = [match["sample_id"] for match in staged.single["matches"]]
    assert selected and selection["sample_ids"] == selected and selection["count"] == len(selected)
    assert selection["pool"] == staged.datasets["mining_pool"]
    provenance = selection["provenance"]
    assert staged.artifacts.read_json(provenance["selection"]) == staged.single
    assert provenance["policy"] == staged.request["policy"]
    assert provenance["method"] == {"name": "hybrid_mining", "params": staged.request["policy"]}
    assert provenance["query_sample_ids"] == staged.single["query_sample_ids"]
    assert provenance["excluded_sample_ids"] == sorted(staged.request["exclude"])
    manifest = staged.artifacts.path(selection["training_manifest"]).read_text().splitlines()
    assert len(manifest) == len(selected)


def test_scores_of_another_report_or_another_reuse_ledger_are_refused(tmp_path):
    staged = recorded(HYBRID_CASES[0], tmp_path)
    other = deepcopy(staged.report)
    for failure in other["failures"]:
        failure["sample_ids"] = failure["sample_ids"][:1]
    with pytest.raises(ValueError, match="other failure queries"):
        ScoredSelector().invoke_with_context(request_of(staged, report=other), staged.context())
    scored = staged.single["matches"][0]["sample_id"]  # a pool sample the scorer did not skip
    unscreened = [staged.request["exclude"], [scored]]
    with pytest.raises(ValueError, match="without excluding every sample already trained on"):
        ScoredSelector().invoke_with_context(request_of(staged, exclude=unscreened), staged.context())
    with pytest.raises(ValueError, match="another mining pool"):
        ScoredSelector().invoke_with_context(request_of(staged, exclude=[["not-in-the-pool"]]), staged.context())


def test_a_heldout_pool_or_a_report_of_another_task_is_refused(tmp_path):
    staged = recorded(HYBRID_CASES[0], tmp_path)
    overlapping = [staged.datasets["mining_pool"]]
    with pytest.raises(ValueError, match="overlap"):
        ScoredSelector().invoke_with_context(request_of(staged, heldout=overlapping), staged.context())
    foreign = {**staged.report, "task_profile": "segmentation.referring.v1"}
    with pytest.raises(ValueError, match="task is not one the mining pool's format serves"):
        ScoredSelector().invoke_with_context(request_of(staged, report=foreign), staged.context())
    with pytest.raises(ValueError, match="policy overrides must name hybrid_mining parameters"):
        ScoredSelector().invoke_with_context(request_of(staged, policy={"top_k": 5}), staged.context())


def test_a_select_job_offers_the_component():
    assert "select" in PLUGIN.operations
    offered = [component.descriptor.id for component in _components({"operation": "select", "options": {}})]
    assert offered == [SCORED_SELECTOR] == [ScoredSelector.descriptor.id]
