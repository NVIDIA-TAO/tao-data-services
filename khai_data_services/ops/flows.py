# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The data stack's operations on saved files: ``analyze``, ``mine`` and ``pseudo_label``.

Each is a service (the Job's ``options`` and its artifacts): it reads what a model stack's Jobs saved and the
dataset snapshots, so no model is loaded and none of a model stack's code is imported.

| Operation        | reads (``options``)                                                    | written by the model stack's |
|------------------|------------------------------------------------------------------------|------------------------------|
| ``analyze``      | ``dataset``, ``measurements``, ``model``, ``task_profiles``            | ``predict``                  |
| ``mine``         | ``report``, ``pool``, ``methods``, ``exclude`` and ``embeddings``      | ``embed`` (proxy and pool)   |
|                  | (``knn_embedding``) or ``scores`` (``hybrid_mining``: ``select``)      | ``score``                    |
| ``pseudo_label`` | ``dataset``, ``predictions``, ``task_profiles``                        | ``infer``                    |

``analyze`` answers ``{count, report}`` (the gap report as an object); ``mine`` answers what ``select`` answers
(``{count, sample_ids, pool, training_manifest, selection}``); ``pseudo_label`` answers ``{count, rows}``.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from khai.core.cv.api import ArtifactSchema, Role
from khai_data_services.contracts import ANALYZE, MINE, PSEUDO_LABEL
from khai.op.api import tasks
from khai.op.api import read_jsonl
from khai.op.api import dataset_index
from khai.op.api import SCHEMA_VERSION
from khai.op.api import EmbeddingFiles, read_embeddings
from khai.op.api import Resolved

from khai_data_services.ops.analysis import gap_analyzer
from khai_data_services.ops.components.gap_analyzer import Evidence, GapAnalyzer
from khai_data_services.ops.labeling import SCORE_THRESHOLD
from khai_data_services.ops.methods.mining import neighbors
from khai_data_services.ops.modules import Module
from khai_data_services.ops.select import select_service, training_manifest

__all__ = ["analyze", "mine", "pseudo_label"]

Options = Mapping[str, Any]
Row = Mapping[str, Any]

EMBEDDING_SETS = ("queries", "pool")           # ``options.embeddings``: the proxy's and the pool's embeddings
EMBEDDING_FILES = ("vectors", "sample_ids")    # the references each of them holds


@dataclass(frozen=True)
class Embedded:
    """The embeddings a ``mine`` Job names: their space and the proxy's and the pool's unit vectors by sample id."""

    space: str
    queries: Mapping[str, np.ndarray]
    pool: Mapping[str, np.ndarray]


def _require(options: Options, operation: str, keys: Sequence[str]) -> None:
    """``ValueError`` unless ``options`` has every one of ``keys``."""
    for key in keys:
        if key not in options:
            raise ValueError(f"{operation} requires options.{key}")


def _task(options: Options, operation: str) -> Any:
    """The one task ``options.task_profiles`` names; ``ValueError`` unless it names exactly one."""
    profiles = options.get("task_profiles")
    if not isinstance(profiles, list) or len(profiles) != 1:
        raise ValueError(f"{operation} requires options.task_profiles with the data's one task profile")
    return tasks.get(profiles[0])


def _measurements(rows: Mapping[str, Row], measurements: Any) -> list[Mapping[str, Any]]:
    """``measurements`` checked against the dataset: ``ValueError`` unless there is one per row, in dataset order."""
    if not isinstance(measurements, list) or len(measurements) != len(rows):
        raise ValueError("Saved measurements do not cover the dataset exactly")
    for key, measurement in zip(rows, measurements):
        if "sample_id" in measurement and measurement["sample_id"] != key:
            raise ValueError("Saved measurements are not in dataset order")
    return measurements


def analyze(options: Options, artifacts: Any) -> dict[str, Any]:
    """``analyze``: the gap report of the ``dataset`` snapshot from the per-sample ``measurements`` a ``predict``
    Job saved for ``model``; ``gap_options`` are the analysis options. ``ValueError`` when an option is missing
    or the measurements do not cover the dataset in its order.
    """
    _require(options, ANALYZE, ("dataset", "measurements", "model"))
    task = _task(options, ANALYZE)
    rows = dataset_index(artifacts, options["dataset"])[1]
    measurements = _measurements(rows, artifacts.read_json(options["measurements"]))
    analyzer = gap_analyzer(task, options["model"], Resolved(options))
    report = analyzer.analyze(Evidence(rows.values(), measurements), options.get("gap_options"))
    return {"schema_version": SCHEMA_VERSION, "task_profile": task.id, "count": report["bad_sample_count"],
            "report": artifacts.put_json(report, ArtifactSchema.JSON)}


def _vectors(references: Any, artifacts: Any) -> dict[str, np.ndarray]:
    """The unit vectors of one embeddings entry (``{vectors, sample_ids}`` references)."""
    if not isinstance(references, Mapping) or set(references) != set(EMBEDDING_FILES):
        raise ValueError(f"mine embeddings hold the references {', '.join(EMBEDDING_FILES)}")
    return read_embeddings(EmbeddingFiles(*(artifacts.path(references[name]) for name in EMBEDDING_FILES)))


def _embedded(options: Options, artifacts: Any) -> Embedded:
    """The embeddings ``options.embeddings`` names (``{space, queries, pool}``). ``ValueError`` when an entry is
    missing or the policy pins another embedding space.
    """
    named = options["embeddings"]
    if not isinstance(named, Mapping) or set(named) != {"space", *EMBEDDING_SETS}:
        raise ValueError(f"mine requires options.embeddings with space, {' and '.join(EMBEDDING_SETS)}")
    if options.get("artifact_space", named["space"]) != named["space"]:
        raise ValueError("embedding_space must match the pinned artifact context")
    return Embedded(named["space"], *(_vectors(named[name], artifacts) for name in EMBEDDING_SETS))


def _candidates(embedded: Embedded, pool: Mapping[str, Row], excluded: set[str]) -> dict[str, np.ndarray]:
    """The vectors of the pool rows that are not excluded. ``ValueError`` when the embeddings name a sample
    outside the pool or miss one of those rows.
    """
    if set(embedded.pool) - set(pool):
        raise ValueError("Pool embeddings name samples outside the mining pool")
    available = [key for key in pool if key not in excluded]
    if set(available) - set(embedded.pool):
        raise ValueError("Pool embeddings do not cover every unused pool sample")
    return {key: embedded.pool[key] for key in available}


def _neighbor_selection(options: Options, artifacts: Any) -> dict[str, Any]:
    """Unchanged pool rows nearest to the report's failing proxy samples, with the match provenance:
    ``{embedding_space, query_sample_ids, excluded_sample_ids, matches, rows}``. Mines with the Job's mining
    method, with its complete host-resolved parameters.
    """
    failing = set(GapAnalyzer.bad_sample_ids(artifacts.read_json(options["report"])))
    pool = dataset_index(artifacts, options["pool"], Role.MINING_POOL)[1]
    excluded = set(options.get("exclude", ()))
    if excluded - set(pool):
        raise ValueError("Excluded samples reference another mining pool")
    embedded = _embedded(options, artifacts)
    if failing - set(embedded.queries):
        raise ValueError("Failure queries are absent from the proxy embeddings")
    queries = {key: embedded.queries[key] for key in sorted(failing)}
    candidates = _candidates(embedded, pool, excluded)
    choice = Resolved(options).method(Module.MINING)
    matches = neighbors(choice, queries, candidates) if queries and candidates else []
    return {"embedding_space": embedded.space, "query_sample_ids": sorted(failing),
            "excluded_sample_ids": sorted(excluded), "matches": matches,
            "rows": [pool[match["sample_id"]] for match in matches]}


def mine(options: Options, artifacts: Any) -> dict[str, Any]:
    """``mine``: the selection of the ``pool`` snapshot by the Job's mining method, read from files.
    ``hybrid_mining`` reads the mining ``scores`` (``select``); every other method reads the gap ``report`` and
    the proxy's and the pool's ``embeddings``. Scientific parameters come only from ``methods``.
    ``exclude`` lists pool sample ids to skip.
    """
    if Resolved(options).method(Module.MINING).name == "hybrid_mining":
        return select_service(options, artifacts)
    if "policy" in options:
        raise ValueError("mine uses options.methods.mining, not options.policy")
    _require(options, MINE, ("report", "pool", "embeddings"))
    selection = _neighbor_selection(options, artifacts)
    rows = selection.pop("rows")
    ids = [match["sample_id"] for match in selection["matches"]]
    return {"schema_version": SCHEMA_VERSION, "count": len(ids), "sample_ids": ids, "pool": options["pool"],
            "training_manifest": training_manifest(rows, artifacts),
            "selection": artifacts.put_json({**selection, "method": options["methods"][Module.MINING]}, ArtifactSchema.JSON)}


def _commits(prediction: Mapping[str, Any]) -> bool:
    """Whether a saved prediction commits to a target: a "no target" guess teaches nothing new, so it is not
    turned into a label.
    """
    return not prediction.get("no_target")


def _predictions(task: Any, rows: Mapping[str, Row], saved: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """``saved`` (an ``infer`` Job's rows: each sample's identity and its serialized prediction) checked against
    the dataset: ``ValueError`` unless there is one per row, in dataset order.
    """
    if len(saved) != len(rows):
        raise ValueError("Saved predictions do not cover the dataset exactly")
    for row, prediction in zip(rows.values(), saved):
        if any(prediction.get(key) != value for key, value in task.describe(row).items()):
            raise ValueError("Saved predictions are not in dataset order")
    return list(saved)


def pseudo_label(options: Options, artifacts: Any) -> dict[str, Any]:
    """``pseudo_label``: the ``dataset`` rows labelled by the task from the ``predictions`` an ``infer`` Job
    saved, as annotation rows; a prediction needs the Job's auto-labeling ``min_confidence`` and must commit
    to a target (``_commits``). ``ValueError`` when an option is missing or the predictions do not cover the
    dataset in its order.
    """
    _require(options, PSEUDO_LABEL, ("dataset", "predictions"))
    task = _task(options, PSEUDO_LABEL)
    rows = dataset_index(artifacts, options["dataset"])[1]
    predictions = _predictions(task, rows, read_jsonl(artifacts.path(options["predictions"])))
    confidence = Resolved(options).method(Module.AUTO_LABELING).params["min_confidence"]
    labelling = {SCORE_THRESHOLD: confidence}
    labeled = [task.to_label(row, prediction, labelling)
               for row, prediction in zip(rows.values(), predictions) if _commits(prediction)]
    return {"schema_version": SCHEMA_VERSION, "task_profile": task.id, "count": len(labeled),
            "rows": training_manifest(labeled, artifacts)}
