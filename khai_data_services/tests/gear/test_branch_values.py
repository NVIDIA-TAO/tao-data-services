# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A run's outcome as this gear names it (``khai.core.cv.vocab.Branch``): what is still unmet
(``task_unmet``, ``system_unmet``) or ``stop``, never a gear. The installed tao-khai may still
carry the two earlier names (``data_gear``, ``model_gear``), so the tests read ``Branch`` and hold
with either set.
"""

import json
import re
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from khai.core.cv.vocab import Branch
from khai_data_services.gear.decisions.result import stage_result

PACKAGE = Path(__file__).resolve().parents[2]
PRESENT = {"task_unmet", "system_unmet", "stop"}
EARLIER = {"task_unmet": "data_gear", "system_unmet": "model_gear"}  # present name -> its earlier one
AS_A_BRANCH = re.compile(r"""["']?branch["']?\s*[:=]\s*["']?(data_gear|model_gear)\b""")
CASES = json.loads((Path(__file__).parent / "fixtures" / "result_cases.json").read_text())["cases"]
# Where the gear names a branch: its declarations, rules, guides and fixtures.
SOURCES = [
    *sorted((PACKAGE / "gear").rglob("*.yaml")),
    *sorted((PACKAGE / "gear").rglob("*.py")),
    *sorted((PACKAGE / ".agents" / "skills").rglob("*.md")),
    *sorted((PACKAGE / ".agents" / "skills").rglob("*.yaml")),
    *sorted((Path(__file__).parent / "fixtures").glob("*.json")),
]


def _branches(node) -> set:
    """Every ``branch`` value in a JSON document."""
    if isinstance(node, dict):
        own = {node["branch"]} if isinstance(node.get("branch"), str) else set()
        return own.union(*(_branches(value) for value in node.values()))
    if isinstance(node, list):
        return set().union(*(_branches(item) for item in node))
    return set()


def test_the_installed_branches_are_the_present_names_or_their_earlier_ones():
    installed = set(Branch.values())
    earlier = {EARLIER.get(name, name) for name in PRESENT}
    assert installed in (PRESENT, earlier)


def test_nothing_the_gear_holds_names_a_gear_as_a_branch():
    assert len(SOURCES) > 15
    for path in SOURCES:
        assert not AS_A_BRANCH.search(path.read_text()), path.relative_to(PACKAGE)
    assert _branches(CASES) == {"task_unmet", "stop"} <= PRESENT


def test_the_check_step_and_its_guides_name_what_is_unmet():
    summary = yaml.safe_load((PACKAGE / "gear" / "steps.yaml").read_text())["check"]["summary"]
    skill = (PACKAGE / ".agents" / "skills" / "khai-data-gear" / "SKILL.md").read_text()
    workflow = (PACKAGE / "gear" / "workflows" / "deft.yaml").read_text()
    for text in (summary, skill, workflow):
        assert "task_unmet" in text and "system_unmet" in text
        assert "model gear, stop" not in text and "model-gear revision" not in text


@pytest.mark.parametrize("branch", sorted(set(Branch.values()) | PRESENT))
def test_the_stage_result_is_the_same_whatever_the_checker_calls_the_branch(branch):
    """The history copies a check's cause and reasons, never its branch: the installed names, the
    present ones and the earlier ones give one result."""
    recorded = next(case for case in CASES if case["name"] == "a_run_that_reached_the_kpi")
    renamed = deepcopy(recorded["input"])
    for result in renamed["results"].values():
        if "branch" in result:
            result["branch"] = branch
    assert stage_result(renamed) == stage_result(recorded["input"])
