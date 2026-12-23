# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analysis as a Job component (``TaskAnalyzer``).

The ``analyze`` step runs this component on the saved per-sample measurements of the round's evaluation (an
``evaluate`` result's analysis request, whose records are its context's dataset rows joined with its predictions;
a ``predict`` result's carries them inline), so no model is loaded, and returns the failure report that routing and
mining consume (component contract ``analyzer``; the task-level part is the GapReport), with the method's whole
report saved as ``provenance.report`` (the round's ``mine`` mines from it). The Job's gap-analysis method chooses
how failures are found:

- ``task_metrics``: when the measurements carry a ranking and the rows a caption, the deterministic method
  (keyword attribute groups ranked by the real metric of each query's own ranking); otherwise the task's own
  GapAnalyzer (``khai_data_services.ops.tasks.<task>``, resolved through ``Task.gap_analyzer``); the task owns what
  a failure is.
- ``astra_attribute``: the attribute groups PAS queries fail on, ranked by impact and verified by a VLM (Astra). Each
  query's ranking is its measurement's ``top_ids`` / ``gt_ids`` (the task scoring option ``trace_depth`` >= 1 when the
  model predicted); the attribute labels come from the model's ``gap_options.vocab_dir``; the VLM is shown the proxy
  images of the snapshot the request's context names (``AnalysisContext.snapshot``), staged with the Job.

- ``deterministic_v2``: the lowest-AP queries of each dataset and difficulty and their attribute confusions, scored with
  the evaluation's own vectors (``AnalysisContext.embeddings``); no model, no VLM.

This module only runs the method, checks identities and records provenance.
"""
import hashlib
from copy import deepcopy
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import numpy as np
from khai.core.cv.api import IMAGES_DIR
from khai.core.cv.api import digest
from khai.core.cv.api import ArtifactSchema
from khai.op.api import registry, tasks
from khai.op.api import read_rows
from khai.op.api import SCHEMA_VERSION
from khai.op.api import validate

from khai_data_services.contracts import (
    ANALYSIS_LIMITATIONS,
    RANKING_POLICY_ID,
    analyzer_schemas,
)
from khai_data_services.ops.components.gap_analyzer import Evidence
from khai_data_services.ops.methods.gap_analysis.astra import pas_trace
from khai_data_services.ops.methods.gap_analysis.astra.astra_attribute import VERDICTS_DETAILED_KEY
from khai_data_services.ops.methods.gap_analysis.deterministic import (
    groups as deterministic_groups,
)
from khai_data_services.ops.modules import Module
from khai_data_services.ops.tasks import known_vectors

PACKAGE = Path(__file__).resolve().parent
ASTRA_RANKING_POLICY_ID = "astra-attribute.v1"
DETERMINISTIC_RANKING_POLICY_ID = "task-metrics.rank1-groups.v1"
DETERMINISTIC_V2_RANKING_POLICY_ID = "deterministic-v2.confusion-groups.v1"
ASTRA_VERDICTS = "astra_verdicts.jsonl"   # the VLM verdict cache of one analysis, in the Job's workspace


def gap_analyzer(task, model_id, resolved):
    """The task's GapAnalyzer for ``model_id``'s saved measurements. It needs only the model's identity and the
    Job's decision values (``resolved``): no model is loaded and no pack configuration is read.
    """
    pack = SimpleNamespace(manifest={"id": model_id, "tasks": [task.id]}, config={}, model=None, resolved=resolved)
    return task.gap_analyzer(pack)


def implementation_digest():
    """Identity of the installed ``khai_data_services.ops`` sources (every ``.py`` file of this package), recorded in each
    failure report.
    """
    return digest({p.relative_to(PACKAGE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(PACKAGE.rglob("*.py")) if "__pycache__" not in p.parts})


def snapshot_images(context, snapshot, file_names, folder):
    """``folder`` holding a link to each staged image of the ``snapshot`` bundle named in ``file_names`` (at its path
    under the bundle's images folder), verified by the Job's artifacts. Raises ValueError for a name that escapes the
    folder or that the snapshot lacks.
    """
    files = context.artifacts.read_json(snapshot)["files"]
    for name in sorted(set(file_names)):
        relative = PurePosixPath(name)
        if not name or relative.is_absolute() or ".." in relative.parts or str(relative) != name:
            raise ValueError(f"Image path {name!r} must be a canonical path inside the snapshot's images")
        image = files.get(f"{IMAGES_DIR}/{name}")
        if image is None:
            raise ValueError(f"The proxy snapshot has no image {name}")
        target = Path(folder) / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(context.artifacts.path(image))
    return Path(folder)


def deterministic_report(request, task, model_id, measurements, rows, choice):
    """The gap report of ``gap_analysis.task_metrics`` run deterministically: weak keyword attribute groups ranked by the
    real per-query metric of the measurements' ranking. Raises ValueError when the measurements carry no ranking.
    """
    gap_options = request.get("options") or {}
    deterministic = {"rows": rows, "predictions": deterministic_groups.measurement_predictions(measurements),
                     "query_types": gap_options.get("query_types", ()),
                     "identity": {"model": model_id, "task_profile": task.id, "protocol": task.protocol}}
    return registry.get(Module.GAP_ANALYSIS, choice.name)(choice.params).run(deterministic, None)


def analysis_records(request, context, task):
    """The request's records: as given, else its context's dataset rows joined with the context's predictions (the
    evaluation's per-row measurements, in dataset order). Raises ValueError when they do not cover each other."""
    if request.get("records") is not None:
        return request["records"]
    proxy = request["context"]
    rows = read_rows(context.artifacts.path(proxy["dataset"]))
    measurements = context.artifacts.read_json(proxy["predictions"])
    if len(rows) != len(measurements):
        raise ValueError("The analysis context's predictions do not cover its dataset")
    return [{"sample_id": task.sample_id(row), "row": row, "measurement": measurement}
            for row, measurement in zip(rows, measurements)]


def deterministic_v2_report(request, context, model_id, task, rows):
    """The gap report of ``gap_analysis.deterministic_v2`` on ``rows``, scored with the vectors of the evaluation the
    request is about (its context's ``embeddings``, one per row), so no model is loaded. Raises ValueError when the
    context names no embeddings or they do not cover the rows."""
    proxy = request["context"]
    if proxy.get("embeddings") is None:
        raise ValueError("gap_analysis.deterministic_v2 scores the proxy with the evaluation's embeddings, but the "
                         "analysis context names none: evaluate with a model image that saves them")
    vectors = np.load(context.artifacts.path(proxy["embeddings"]), allow_pickle=False)
    if len(vectors) != len(rows):
        raise ValueError(f"The proxy embeddings hold {len(vectors)} vectors for {len(rows)} rows")
    choice = context.resolved.method(Module.GAP_ANALYSIS)
    deterministic = {"rows": rows, "images": None, "vocab_dir": choice.params.get("vocab_dir"),
                     "encode": known_vectors({task.sample_id(row): vector for row, vector in zip(rows, vectors)}),
                     "identity": {"model": model_id, "task_profile": task.id, "protocol": task.protocol}}
    return registry.get(Module.GAP_ANALYSIS, choice.name)(choice.params).run(deterministic, None)


VOCAB_FILES = ("attribute_vocab.json", "accessory_vocab.json")


def astra_vocab(request, context, vocab_dir):
    """The folder of the attribute/accessory vocabularies: the astra method's ``vocab_dir`` param when
    set (it wins), else the two ``*_vocab.json`` files the analysed dataset's snapshot holds beside
    its manifest, staged under the workspace. Raises ValueError naming both sources when neither has
    them."""
    if vocab_dir:
        return Path(vocab_dir)
    snapshot = request["context"].get("snapshot")
    files = context.artifacts.read_json(snapshot)["files"] if snapshot else {}
    folder, missing = context.workspace / "vocab", []
    for name in VOCAB_FILES:
        reference = files.get(name)
        if reference is None:
            missing.append(name)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).symlink_to(context.artifacts.path(reference))
    if missing:
        raise ValueError("gap_analysis.astra_attribute needs the attribute/accessory vocabularies: set the "
                         "method's vocab_dir param or snapshot the dataset with attribute_vocab.json and "
                         f"accessory_vocab.json beside its manifest ({' and '.join(missing)} not in the snapshot)")
    return folder


def astra_report(request, context, task, model_id, rows, measurements, choice):
    """The gap report of ``gap_analysis.astra_attribute`` (``choice``) on the request's records (see the module docstring).
    Raises ValueError when neither ``astra_vocab`` source has the vocabularies, the measurements carry no ranking, or the
    VLM is to verify while the context names no proxy snapshot.
    """
    gap_options = request.get("options") or {}
    pas = pas_trace.pas_rows(
        rows, pas_trace.Vocabulary(astra_vocab(request, context, choice.params.get("vocab_dir")))
    )
    predictions = pas_trace.measurement_predictions(measurements)
    folder = context.workspace / IMAGES_DIR
    if choice.params["verify"]:
        snapshot = request["context"].get("snapshot")
        if snapshot is None:
            raise ValueError("gap_analysis.astra_attribute shows the VLM the proxy images, but the analysis context names "
                             "no snapshot: predict with a model image that sends it, or set verify to false")
        snapshot_images(context, snapshot, [row["file_name"] for row in pas if row["attributes"]], folder)
    astra = {"rows": pas, "predictions": predictions, "images": str(folder),
             "query_types": gap_options.get("query_types", ()), "round": gap_options.get("round", 1),
             "seed_cache": gap_options.get("seed_cache"), "cache_path": context.workspace / ASTRA_VERDICTS,
             "identity": {"model": model_id, "task_profile": task.id, "protocol": task.protocol}}
    return registry.get(Module.GAP_ANALYSIS, choice.name)(choice.params).run(astra, None)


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
        inputs, outputs = analyzer_schemas()
        validate(inputs, request, "analysis request")
        task = tasks.get(request["task_profile"])
        if "context" not in request or request["context"]["protocol"] != task.protocol:
            raise ValueError(f"analysis requires proxy context and protocol {task.protocol}")
        records = analysis_records(request, context, task)
        rows = [record["row"] for record in records]
        measurements = [record["measurement"] for record in records]
        if [record["sample_id"] for record in records] != [task.sample_id(row) for row in rows]:
            raise ValueError("Analysis records must be keyed by the task's sample identity")
        choice = context.resolved.method(Module.GAP_ANALYSIS)
        detailed = None   # astra's per-claim VLM rows: an object of their own, never a field of the report
        if choice.name == "deterministic_v2":
            report = deterministic_v2_report(request, context, self.model_id, task, rows)
            policy = {"id": DETERMINISTIC_V2_RANKING_POLICY_ID}
        elif choice.name == "astra_attribute":
            report = astra_report(request, context, task, self.model_id, rows, measurements, choice)
            detailed = report.pop(VERDICTS_DETAILED_KEY, [])
            policy = {"id": ASTRA_RANKING_POLICY_ID, "minimum_support": choice.params["minimum_support"]}
        elif choice.name == "task_metrics" and deterministic_groups.applies(rows, measurements):
            report = deterministic_report(request, task, self.model_id, measurements, rows, choice)
            policy = {"id": DETERMINISTIC_RANKING_POLICY_ID, "minimum_support": report["minimum_support"]}
        else:
            analyzer = gap_analyzer(task, self.model_id, context.resolved)
            if "minimum_support" in request:
                analyzer.minimum_support = request["minimum_support"]
            report = analyzer.analyze(Evidence(rows, measurements), request.get("options"))
            policy = {"id": RANKING_POLICY_ID, "minimum_support": report["minimum_support"]}
        report["iteration"] = request.get("iteration")
        dataset = request["context"].get("dataset") or {}
        report["dataset"] = {"role": request["context"].get("dataset_role"), "digest": dataset.get("sha256")}
        failures = [{k: failure[k] for k in ("id", "kind", "slice", "support", "affected_count", "affected_fraction",
                                             "priority_score", "sample_ids", "rank")} for failure in report["failures"]]
        result = {"schema_version": SCHEMA_VERSION, "task_profile": task.id, "sample_count": report["sample_count"],
                  "context": deepcopy(request["context"]), "failures": failures, "hypotheses": [],
                  "gap_report": {k: v for k, v in report.items() if k not in {"samples", "failures", "gaps"}},
                  "ranking_policy": {**policy, "description": report["ranking_policy"]},
                  "limitations": [*ANALYSIS_LIMITATIONS, *report["limitations"]],
                  "provenance": {"component_id": self.descriptor.id, "component_version": self.descriptor.version,
                                 "analyzer": report["analyzer"], "analyzer_version": report["analyzer_version"],
                                 "request_digest": digest(request), "implementation_digest": implementation_digest()}}
        if context.artifacts is not None:  # in a Job: the method's whole report, which the round's mine mines from
            result["provenance"]["report"] = context.artifacts.put_json(report, ArtifactSchema.JSON)
            if detailed is not None:
                result["provenance"]["verdicts_detailed"] = context.artifacts.put_json(detailed, ArtifactSchema.JSON)
        validate(outputs, result, "failure report")
        return result
