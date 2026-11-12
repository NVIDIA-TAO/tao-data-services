# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analysis as a Job component (``TaskAnalyzer``).

The ``analyze`` step runs this component: it applies the task's own GapAnalyzer (``khai_data_services.ops.tasks.<task>``,
resolved through ``Task.gap_analyzer``) to
the saved per-sample measurements of a ``predict`` step, so no model is loaded, and returns the failure report that
routing and mining consume (component contract ``analyzer``; the task-level part is the GapReport). The task owns
what a failure is; this module only runs it, checks identities and records provenance.
"""
from copy import deepcopy
import hashlib
from pathlib import Path
from types import SimpleNamespace

from khai.op.documents import SCHEMA_VERSION
from khai.core.cv.validation import digest
from khai.op.loader import validate
from khai.core.cv.schema import kind_schemas
from khai.core.cv.schema.reports import ANALYSIS_LIMITATIONS, RANKING_POLICY_ID
from khai.core.cv.vocab import ComponentKind
from khai.op import tasks
from khai_data_services.ops.components.gap_analyzer import Evidence
PACKAGE = Path(__file__).resolve().parent


def implementation_digest():
    """Identity of the installed ``khai_data_services.ops`` sources (every ``.py`` file of this package), recorded in each
    failure report.
    """
    return digest({p.relative_to(PACKAGE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(PACKAGE.rglob("*.py")) if "__pycache__" not in p.parts})


class TaskAnalyzer:
    """Analyzer component backed by the task's GapAnalyzer; ``analyzers.analyzer`` builds one per model, setting
    ``descriptor`` and ``model_id``.
    """

    descriptor = None
    model_id = None

    def invoke_with_context(self, request, context):
        """The failure report of ``request``'s records; the ranking params are the Job's (``context.resolved``).

        The request and the report are validated against the ``analyzer`` component contract; raises ValueError when
        the request's context is missing or names another protocol, or its records are not keyed by the task's sample
        identity.
        """
        inputs, outputs = kind_schemas(ComponentKind.ANALYZER)
        validate(inputs, request, "analysis request")
        task = tasks.get(request["task_profile"])
        if "context" not in request or request["context"]["protocol"] != task.protocol:
            raise ValueError(f"analysis requires proxy context and protocol {task.protocol}")
        rows = [record["row"] for record in request["records"]]
        measurements = [record["measurement"] for record in request["records"]]
        if [record["sample_id"] for record in request["records"]] != [task.sample_id(row) for row in rows]:
            raise ValueError("Analysis records must be keyed by the task's sample identity")
        # The analyzer needs only the pack's identity, options and the Job's decision values; no model is loaded.
        pack = SimpleNamespace(manifest={"id": self.model_id, "tasks": [task.id]}, config={}, model=None,
                               resolved=context.resolved)
        analyzer = task.gap_analyzer(pack)
        if "minimum_support" in request:
            analyzer.minimum_support = request["minimum_support"]
        report = analyzer.analyze(Evidence(rows, measurements), request.get("options"))
        failures = [{k: failure[k] for k in ("id", "kind", "slice", "support", "affected_count", "affected_fraction",
                                             "priority_score", "sample_ids", "rank")} for failure in report["failures"]]
        result = {"schema_version": SCHEMA_VERSION, "task_profile": task.id, "sample_count": report["sample_count"],
                  "context": deepcopy(request["context"]), "failures": failures, "hypotheses": [],
                  "gap_report": {k: v for k, v in report.items() if k not in {"samples", "failures"}},
                  "ranking_policy": {"id": RANKING_POLICY_ID, "minimum_support": report["minimum_support"],
                                     "description": report["ranking_policy"]},
                  "limitations": [*ANALYSIS_LIMITATIONS, *report["limitations"]],
                  "provenance": {"component_id": self.descriptor.id, "component_version": self.descriptor.version,
                                 "analyzer": report["analyzer"], "analyzer_version": report["analyzer_version"],
                                 "request_digest": digest(request), "implementation_digest": implementation_digest()}}
        validate(outputs, result, "failure report")
        return result
