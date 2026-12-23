# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record what tao-khai's own result function of the DEFT workflows returns
(``khai/harness/cv/runner/gears/data_gear/result.py`` ``deft_result``), for the cases of tao-khai's
tests of it (``tests/harness/unit/test_gear_session_data.py``): ``result_cases.json``, which
``tests/gear/test_decision_result.py`` compares the gear's ``data.result`` decision with.

It needs a tao-khai checkout that still carries that function and those tests (the last commit
that does is ``629fc44``; the file was recorded once, before they left tao-khai): ``khai``, the
helpers of its harness suites and the gear packages its scripted site binds, all importable:

    T=<tao-khai>/khai/tests/harness
    PYTHONPATH=<tao-khai>:$T:$T/unit:<tao-pytorch>:<tao-data-services>:<tao-deploy> \\
        python tests/gear/fixtures/make_result_cases.py

Each case holds the decision's ``input`` as the engine builds it from the ended run - the stage,
the engine's default result parts (``run``), every step's result document (``results``) and the
steps in run order - with the two things the function also read: the gear decisions the session
recorded (``decisions``) and the JSON artifacts it opened (``documents``, by sha256). ``expected``
is what the function returned: the result parts, or ``{"no_result": <reason>}``. The scripted
site's folder is written as ``SITE`` in the URIs, and a checker result's ``branch`` under its
present name (``BRANCH_NAMES``; the function reads no branch).
"""

import contextlib
import json
import tempfile
from pathlib import Path
from typing import Any

import test_gear_session_data as theirs
from describe_fixtures import declarations as fixture_declarations
from gear_session_cases import ended, ended_run
from harness_session_support import ScriptedSite
from khai.core.cv.config import ConfigSpec, installed
from khai.core.cv.workflows.declarations import installed as install_declarations
from khai.harness.cv.gear_result import run_parts
from khai.harness.cv.gear_session import GearSessions
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.runner.gears import EndedRun, NoResult
from khai.harness.cv.runner.gears.common.decisions.checker import resolve_kpi
from khai.harness.cv.runner.gears.data_gear.result import deft_result
from khai.harness.cv.runner.results import ResultScope, run_result
from khai.harness.cv.runner.workflows import step_name

OUTPUT = Path(__file__).with_name("result_cases.json")
PARTS = ("metrics", "checkpoint", "report", "artifacts")
SITE = "/site"  # the scripted site's folder, as the recorded URIs name it
# vocab.Branch values under their earlier names -> the present ones
BRANCH_NAMES = {"data_gear": "task_unmet", "model_gear": "system_unmet"}
FAILED = (
    ("failed", "step i1_train failed: out of memory"),
    ("failed", None),
    ("needs_recovery", ""),
)


class Reads:
    """An artifact cache that remembers the JSON documents read through it, by sha256."""

    def __init__(self, cache: Any) -> None:
        self.cache, self.documents = cache, {}

    def read_json(self, reference: Any) -> Any:
        """The JSON value of ``reference``, remembered."""
        value = self.cache.read_json(reference)
        self.documents[reference["sha256"]] = value
        return value

    def __getattr__(self, name: str) -> Any:
        return getattr(self.cache, name)


def _steps(run: dict, workflow: Any) -> list[dict[str, Any]]:
    """The run's steps in run order: ``{"id", "step", "state"}``; ``step`` is the step type the
    workflow names for the id (null for a step the workflow does not name).
    """
    types = {step_name(step): step["step"] for step in workflow.steps()}
    listed = []
    for step in run["graph"]["steps"]:
        name = step["id"].split("_", 1)[1] if step["id"].startswith("i") and "_" in step["id"] else step["id"]
        kind = types.get(step["id"], types.get(name))
        listed.append({"id": step["id"], "step": kind, "state": run["steps"][step["id"]]["status"]})
    return listed


def _present(results: dict[str, Any]) -> dict[str, Any]:
    """``results`` with each checker result's ``branch`` under its present name."""
    named = {}
    for step_id, result in results.items():
        branch = result.get("branch") if isinstance(result, dict) else None
        named[step_id] = {**result, "branch": BRANCH_NAMES[branch]} if branch in BRANCH_NAMES else result
    return named


def _case(sessions: Any, name: str, scripted: tuple) -> dict[str, Any]:
    """One recorded case: ``scripted`` is ``(record, run, results)`` of an ended session."""
    record, run, results = scripted
    bound, context, spec = ended(sessions, run, results), sessions._site.context, record["spec"]
    reads = Reads(bound.runner.artifacts)
    bound.runner.artifacts = reads
    finished = EndedRun(record, run, bound.runner, lambda ended_run: run_parts(ended_run, bound, context))
    scope = ResultScope(spec, bound.binding.profile, resolve_kpi(bound.binding, spec["kpi"]), context.defaults)
    summary = run_result(results, run, scope)
    parts = {key: summary[key] for key in ("status", "stop_reason", "stop_cause")}
    try:
        expected = deft_result(finished)
        parts.update({key: finished.default()[key] for key in PARTS})
    except NoResult as none:
        expected = {"no_result": str(none)}
    workflow = resolve_workflow(record["job"]["workflow"], context.workflows)
    decide_input = {
        "schema_version": 1,
        "gear": record["job"]["gear"],
        "workflow": spec["workflow"],
        "settings": spec["settings"],
        "run": parts,
        "results": _present(results),
        "steps": _steps(run, workflow),
        "decisions": record.get("decisions", []),
        "documents": reads.documents,
    }
    return {"name": name, "input": decide_input, "expected": expected}


def _cases(sessions: Any) -> list[dict[str, Any]]:
    """The cases of tao-khai's tests of the DEFT result, by the test that states each."""
    site, steps = sessions._site, theirs.ROUND_STEPS
    reached = ended_run("stopped", "kpi_target_reached", steps)
    scripted = {
        "a_run_that_reached_the_kpi": (theirs._record(sessions), reached, theirs._round(site)),
        "the_rounds_with_the_decisions_answered_in_them": (
            theirs._record(sessions, decisions=theirs.ANSWERED),
            reached,
            theirs._round(site),
        ),
        "a_round_whose_candidate_was_not_kept": (
            theirs._record(sessions),
            ended_run("stopped", "no_improvement", steps),
            theirs._round(site, kept=False),
        ),
    }
    baseline = {"baseline": theirs._evaluation(site.providers.artifacts, site.start, theirs.BEFORE)}
    for status, reason in FAILED:
        name = f"a_run_that_did_not_succeed_{status}_{'no_reason' if not reason else 'with_reason'}"
        scripted[name] = (theirs._record(sessions), ended_run(status, reason, steps[:1]), baseline)
    return [_case(sessions, name, value) for name, value in scripted.items()]


def main() -> None:
    """Record the cases on a scripted site, with the fixture models and declarations the harness
    suites install.
    """
    with contextlib.ExitStack() as stack:
        stack.enter_context(installed(ConfigSpec(name="test", models="fixture_models")))
        stack.enter_context(install_declarations(fixture_declarations()))
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        cases = _cases(GearSessions(ScriptedSite(root / "gears"), "data_gear"))
        recorded = json.dumps({"cases": cases}, indent=1, sort_keys=True)
        for folder in (root.resolve(), root):
            recorded = recorded.replace(folder.as_posix(), SITE)
    OUTPUT.write_text(recorded + "\n")
    print(f"wrote {OUTPUT} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
