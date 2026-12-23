# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A recorded ``hybrid_mining`` case (``fixtures/mining_golden/hybrid_*``) staged for a step graph's
Jobs: the role snapshots, the gap analysis the task's analyzer component makes of the recorded
measurements, the references of the recorded score files and the Job's decision values.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.vocab import ArtifactSchema
from khai.op import tasks
from khai.op.datasets import DatasetKind
from khai.op.jobs.jobs import JobArtifacts, JobContext
from khai.op.resolved import Resolved
from khai_data_services.ops.analyzers import analyzer
from khai_data_services.ops.services import snapshot_dataset

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "mining_golden"
HYBRID_CASES = ("hybrid_retrieve", "hybrid_explore")
FORMAT, TASK, MODEL = "retrieval.identities", "embedding.retrieval.v1", "siglip2-pas"
SCORES = {"document": "mining_scores.json", "candidates": "candidate_embeddings.npy", "queries": "query_embeddings.npy"}
ROLES = ("proxy", "mining_pool")
HELDOUT_ROWS = [{"sample_id": f"held-{index}", "file_name": f"held-{index}.png", "identity": "held"} for index in (0, 1)]


@dataclass(frozen=True)
class Recorded:
    """One recorded case, staged: the Job's artifacts and workspace, the snapshot references by role
    (``benchmark``: two rows of its own), the gap ``report``, the ``scores`` references, the recorded
    ``request`` (``policy``, ``exclude``), the ``single`` Job's selection and the decision ``values``.
    """

    artifacts: JobArtifacts
    workspace: Path
    datasets: dict[str, Any]
    report: dict[str, Any]
    scores: dict[str, Any]
    request: dict[str, Any]
    single: dict[str, Any]
    values: dict[str, Any]

    def context(self) -> JobContext:
        """The context of a Job that carries the recorded decision values."""
        return JobContext(self.artifacts, self.workspace, resolved=Resolved(self.values["options"]))


def _snapshot(artifacts: JobArtifacts, rows: list, directory: Path) -> dict[str, Any]:
    """``rows`` as a snapshot of the role ``directory`` is named after; the images are stand-ins."""
    (directory / "images").mkdir(parents=True)
    for row in rows:
        (directory / "images" / row["file_name"]).write_text(f"image of sample {row['sample_id']}")
    (directory / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return snapshot_dataset(artifacts, directory, DatasetKind(directory.name, FORMAT))


def _analysis(staged: Recorded, rows: list, measurements: list) -> dict[str, Any]:
    """The gap analysis of the proxy ``rows`` from their recorded ``measurements``, as the
    ``analyze`` step's component returns it.
    """
    task, proxy = tasks.get(TASK), staged.datasets["proxy"]
    records = [
        {"sample_id": task.sample_id(row), "row": row, "measurement": measurement}
        for row, measurement in zip(rows, measurements)
    ]
    evaluated = {"dataset_role": "proxy", "checkpoint": proxy, "dataset": proxy, "predictions": proxy, "protocol": task.protocol}
    request = {"schema_version": 1, "task_profile": TASK, "records": records, "context": evaluated}
    return analyzer(TASK, MODEL).invoke_with_context(request, staged.context())


def recorded(case: str, root: Path) -> Recorded:
    """The recorded ``case`` staged under ``root``."""
    record = GOLDEN / case
    read = {name: json.loads((record / f"{name}.json").read_text()) for name in ("values", "measurements", "request", "single_job_selection")}
    rows = {role: [json.loads(line) for line in (record / f"{role}.jsonl").read_text().splitlines()] for role in ROLES}
    artifacts = JobArtifacts(root / "inputs", root / "outputs")
    datasets = {role: _snapshot(artifacts, rows[role], root / role) for role in ROLES}
    datasets["benchmark"] = _snapshot(artifacts, HELDOUT_ROWS, root / "benchmark")
    scores = {key: artifacts.put_file(record / "score" / name, ArtifactSchema.DATASET_FILE) for key, name in SCORES.items()}
    (root / "workspace").mkdir()
    staged = Recorded(artifacts, root / "workspace", datasets, {}, scores, read["request"], read["single_job_selection"], read["values"])
    report = _analysis(staged, rows["proxy"], read["measurements"])
    return Recorded(artifacts, staged.workspace, datasets, report, scores, staged.request, staged.single, staged.values)
