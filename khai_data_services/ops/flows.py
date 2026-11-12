# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The data stack's native flows: ``analyze``, ``embed``, ``mine`` and ``pseudo_label`` on a bound pack
(``khai.op.plugins``' dispatch table points at them). ``MINE_POLICY`` is the job
mining-policy fields a ``mine`` job needs.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from khai.core.cv.schema import SelectionPolicy
from khai.core.cv.validation import atomic_json
from khai.core.cv.vocab import Method, Module
from khai_data_services.ops.components.data_enhancer import MiningRequest, RowSet
from khai.op.components.data import read_rows, write_jsonl
from khai_data_services.ops.components.gap_analyzer import Evidence
from khai.op.flows import (EMBEDDINGS, GAP_REPORT, LABELED, MEASUREMENTS, SAMPLE_IDS,
                                SELECTED, SELECTION, require)

__all__ = ["MINE_POLICY", "analyze", "embed", "mine", "pseudo_label"]


class ModelPack(Protocol):
    """The pack a data-stack flow runs on: type only (the flows touch ``resolved`` and ``data_enhancer``;
    the concrete class is the model stack's ``ModelPack``)."""

    resolved: Any
    data_enhancer: Any



Job = Mapping[str, Any]
Flow = Callable[[ModelPack, Job, Path], dict[str, Any]]

# The mining policy fields a ``mine`` job needs (its embedding space defaults to the model's own); they override the
# job's mining method params (``options.methods.mining``).
# The mining policy fields a ``mine`` job needs (its embedding space defaults to the model's own); they override the
# job's mining method params (``options.methods.mining``).
MINE_POLICY = tuple(name for name in SelectionPolicy.model_fields if name != "embedding_space")

def _analysis(pack: ModelPack, job: Job) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """``(rows, measurements, gap report)`` of the job's dataset."""
    rows, images = read_rows(job["dataset"]["manifest"]), job["dataset"]["images"]
    predictions = pack.evaluator.predictions(rows, images)
    measurements = pack.evaluator.measure(rows, images, predictions)
    report = pack.gap_analyzer.analyze(Evidence(rows, measurements, predictions), job.get("options", {}).get("gap_options"))
    return rows, measurements, report


def analyze(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """Measurements, metrics and the gap report of the dataset."""
    require(job, "dataset")
    _, measurements, report = _analysis(pack, job)
    atomic_json(output / MEASUREMENTS, measurements)
    atomic_json(output / GAP_REPORT, report)
    return {"measurements": MEASUREMENTS, "report": GAP_REPORT, "metrics": pack.evaluator.metrics(measurements),
            "count": report["bad_sample_count"]}


def embed(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """Unit embeddings of the dataset in the model's space (``OutputFile.EMBEDDINGS`` + ``SAMPLE_IDS``)."""
    require(job, "dataset")
    vectors = pack.data_enhancer.embed(read_rows(job["dataset"]["manifest"]), job["dataset"]["images"])
    ids = list(vectors)
    np.save(output / EMBEDDINGS, np.stack([vectors[key] for key in ids]).astype(np.float32), allow_pickle=False)
    atomic_json(output / SAMPLE_IDS, ids)
    return {"embeddings": EMBEDDINGS, "sample_ids": SAMPLE_IDS,
            "embedding_space": pack.data_enhancer.embedding_space(), "count": len(ids)}


def mine(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """Mine from evaluator failures using the resolved method and optional policy overrides.

    Legacy KNN requires every ``MINE_POLICY`` field; hybrid params are already
    resolved in the job. ``options.exclude`` lists pool sample IDs to skip.
    """
    require(job, "dataset", "pool")
    options = job.get("options", {})
    choice = pack.resolved.method(Module.MINING)
    policy = options.get("policy", {})
    if choice.name == Method.HYBRID_MINING:
        if not isinstance(policy, dict) or set(policy) - set(choice.params):
            raise ValueError("Hybrid mining policy overrides must name hybrid_mining parameters")
    elif not isinstance(policy, dict) or any(key not in policy for key in MINE_POLICY):
        raise ValueError("mine requires options.policy with top_k, max_samples and similarity_threshold")
    proxy, _, report = _analysis(pack, job)
    pool = read_rows(job["pool"]["manifest"])
    selection = pack.data_enhancer.mine(MiningRequest(report, RowSet(proxy, job["dataset"]["images"]),
                                                      RowSet(pool, job["pool"]["images"]), policy, options.get("exclude", ())))
    atomic_json(output / GAP_REPORT, report)
    write_jsonl(output / SELECTED, selection.pop("rows"))
    atomic_json(output / SELECTION, {**selection, "policy": policy})
    return {"report": GAP_REPORT, "selection": SELECTION, "rows": SELECTED,
            "embedding_space": selection["embedding_space"], "count": len(selection["matches"])}


def pseudo_label(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """Accepted predictions of the dataset written as annotation rows."""
    require(job, "dataset")
    labeled = pack.data_enhancer.pseudo_label(read_rows(job["dataset"]["manifest"]), job["dataset"]["images"])
    write_jsonl(output / LABELED, labeled)
    return {"rows": LABELED, "count": len(labeled)}
