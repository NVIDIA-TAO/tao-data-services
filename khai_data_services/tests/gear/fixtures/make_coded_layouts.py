# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record what tao-khai's own data-gear rules gave before they left tao-khai:
``coded_layouts.json``, which the gear's suites compare the ``route`` and ``mine`` layouts and
``ops.yaml`` with now that tao-khai carries no rule of a gear.

Recorded once, from tao-khai commit ``COMMIT`` — the last that carries the rules
(``khai/harness/cv/runner/gears/data_gear/steps.py``, ``runner/compose.py`` ``JOB_COMPONENTS``).
It needs that tree's ``khai`` importable in place of the present one, this package, and
``tests/gear`` (the plans and the cases are the suites' own):

    PYTHONPATH=<tao-khai at COMMIT>:<tao-data-services>:tests/gear \\
        python tests/gear/fixtures/make_coded_layouts.py

That tree names the step library ``khai.harness.cv.runner.gears``; the suites' modules import it
by its present name, ``runner.steps``. So the old package is registered under the present name
before the suites' modules are imported (``_suites``): the one place the two trees meet.

The file holds ``recorded_from`` (the commit) and one member per rule:

* ``three_rounds``: for each case of ``test_decision_layouts.CASES`` (``layout_support.case_id``),
  what the Python builders recorded on one plan over three rounds, after each ``route`` and
  ``mine`` step: ``{"step", "known", "steps", "slots", "sources", "trained", "kept"}`` —
  ``known`` steps were on the plan before the step, ``steps`` are the ones it added. A ``mine``
  step is tao-khai's ``mine`` builder, then what its ``train`` builder added for the round (the
  accumulate step and the ids trained on), since the layouts' ``mine`` does both.
* ``mine_before_route``: the same for one ``mine`` step on a plan no ``route`` step ran on.
* ``prepare``: per mining method, the dataset-service Jobs the Python precondition
  ``prepare_mine`` sent, each as ``{"operation", "options"}``.
* ``job_components``: for each component ``ops.yaml`` names that tao-khai ran as a Job of its
  own, the operation its ``JOB_COMPONENTS`` ran it as.
"""

import json
import sys
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import yaml
from khai.core.cv.vocab import Answerer
from khai.harness.cv.runner import gears as step_library
from khai.harness.cv.runner.compose import JOB_COMPONENTS
from khai.harness.cv.runner.engine import output_of
from khai.harness.cv.runner.gears import build as step_builder
from khai.harness.cv.runner.gears.data_gear import steps as coded
from khai.harness.cv.runner.operations import DatasetOperations, OperationScope

COMMIT = "629fc44426fd93564b275dea576bf828d6fb3a0f"
OUTPUT = Path(__file__).with_name("coded_layouts.json")
OPS = Path(__file__).resolve().parents[3] / ".agents" / "skills" / "khai-data-gear" / "references" / "ops.yaml"
PRESENT_NAME = "khai.harness.cv.runner.steps"  # what ``runner.gears`` is named today


def _suites() -> tuple[ModuleType, ModuleType]:
    """The suites' support module and layout cases, imported on the old tree: its step library
    is registered under the present name first (see the module docstring).
    """
    sys.modules.setdefault(PRESENT_NAME, step_library)
    sys.modules.setdefault(f"{PRESENT_NAME}.build", step_builder)
    return import_module("layout_support"), import_module("test_decision_layouts")


SUPPORT, CASES = _suites()


class SentJobs:
    """A stand-in for the runner's operation client: it keeps the payload of every Job it is
    given, reads each snapshot bundle as one without files and answers an empty result.
    """

    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []
        self.cache = SimpleNamespace(read_json=lambda bundle: {"files": {}})

    def run(self, submission: Any, job: Any) -> SimpleNamespace:
        """Keep the Job's payload."""
        self.payloads.append(job.payload)
        return SimpleNamespace(document=lambda cache: {})


def _prepared(method: str) -> list[dict[str, Any]]:
    """The dataset-service Jobs ``prepare_mine`` sends for the mine step on a site of ``method``,
    through tao-khai's own ``DatasetOperations``, in the shape of a layout's ``prepare``.
    """
    case = {"method": method, "epochs": False, "answerer": Answerer.POLICY, "kinds": None}
    plan, client = SUPPORT.toy_plan(case), SentJobs()
    services = DatasetOperations(client, OperationScope("plan", 1, "run"))
    plan.runner = SimpleNamespace(operations=SimpleNamespace(datasets=lambda: services))
    coded.prepare_mine(plan, deepcopy(CASES.MINE["options"]))
    return [{"operation": job["operation"], "options": job["options"]} for job in client.payloads]


def _mined(plan: Any, step: dict[str, Any]) -> None:
    """tao-khai's ``mine`` builder, then what its ``train`` builder adds for the round: the
    accumulate step, and a link to the ids of the selection slot (the round's new samples).
    """
    coded.mine(plan, step["id"], deepcopy(step["options"]))
    coded.accumulated(plan, step["id"])
    selection = plan.slots["selection"]
    plan.trained.append(output_of(selection["$from"], *selection["path"], "sample_ids"))


def _after(plan: Any, step: dict[str, Any], known: int) -> dict[str, Any]:
    """What the plan holds after ``step``, its steps as the ones the step added."""
    recorded = SUPPORT.recorded(plan)
    return {"step": step["id"], "known": known, **recorded, "steps": recorded["steps"][known:]}


def _three_rounds(case: dict[str, Any]) -> list[dict[str, Any]]:
    """The record of one case: three rounds of ``route`` and ``mine`` on one plan."""
    plan, records = CASES._plan(case), []
    for number in (1, 2, 3):
        plan.round = number
        route, mine = CASES._round(number, case)
        known = len(plan.steps)
        coded.route(plan, route["id"], deepcopy(route["options"]))
        records.append(_after(plan, route, known))
        known = len(plan.steps)
        _mined(plan, mine)
        records.append(_after(plan, mine, known))
        CASES._kept(plan)
    return records


def _mine_before_route() -> dict[str, Any]:
    """One ``mine`` step on a plan whose routing is another step's and no ``route`` step ran."""
    case = {"method": "knn_embedding", "epochs": False, "answerer": Answerer.POLICY, "kinds": None}
    plan = CASES._plan(case)
    plan.slots["routing"] = output_of("routed")
    _mined(plan, CASES.MINE)
    return _after(plan, CASES.MINE, 0)


def _job_components() -> dict[str, str]:
    """The operation ``JOB_COMPONENTS`` held for each of its components ``ops.yaml`` names."""
    named = {component for entry in yaml.safe_load(OPS.read_text())["ops"] for component in entry["components"]}
    held = {str(getattr(component, "value", component)): entry[1].value for component, entry in JOB_COMPONENTS.items()}
    return {component: held[component] for component in sorted(named & set(held))}


def recorded() -> dict[str, Any]:
    """The file's document."""
    return {
        "recorded_from": {"tao-khai": COMMIT},
        "three_rounds": {SUPPORT.case_id(case): _three_rounds(case) for case in CASES.CASES},
        "mine_before_route": _mine_before_route(),
        "prepare": {method: _prepared(method) for method in ("knn_embedding", "hybrid_mining")},
        "job_components": _job_components(),
    }


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(recorded(), indent=1) + "\n")
