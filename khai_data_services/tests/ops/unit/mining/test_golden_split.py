# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``analyze`` then ``mine`` on the files a model stack saved select what the single ``mine`` Job selected when
it ran the model and the selection in one process (``fixtures/mining_golden``): the same samples, the same order.
"""

import json
from pathlib import Path

import pytest
from khai.core.cv.vocab import ArtifactSchema
from khai.op.datasets import DatasetKind
from khai.op.jobs.jobs import JobArtifacts
from khai_data_services.ops import flows
from khai_data_services.ops.components.gap_analyzer import GapAnalyzer
from khai_data_services.ops.services import snapshot_dataset

GOLDEN = Path(__file__).resolve().parents[2] / "fixtures" / "mining_golden"
FORMAT, TASK, MODEL = "retrieval.identities", "embedding.retrieval.v1", "siglip2-pas"
EMBEDDINGS = {"vectors": "embeddings.npy", "sample_ids": "sample_ids.json"}
SCORES = {"document": "mining_scores.json", "candidates": "candidate_embeddings.npy", "queries": "query_embeddings.npy"}


def snapshot(artifacts, rows, directory):
    """The recorded rows as a snapshot of the role ``directory`` is named after; the images are stand-ins (the
    selection never opens one)."""
    (directory / "images").mkdir(parents=True)
    for row in rows:
        (directory / "images" / row["file_name"]).write_text(f"image of sample {row['sample_id']}")
    (directory / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return snapshot_dataset(artifacts, directory, DatasetKind(directory.name, FORMAT))


def references(artifacts, directory, names):
    return {key: artifacts.put_file(directory / name, ArtifactSchema.DATASET_FILE) for key, name in names.items()}


def recorded_files(artifacts, record, request):
    """The ``mine`` options that name the recorded model files: the embeddings or the mining scores."""
    if (record / "score").is_dir():
        return {"scores": references(artifacts, record / "score", SCORES)}
    return {"embeddings": {"space": request["space"],
                           "queries": references(artifacts, record / "embed-proxy", EMBEDDINGS),
                           "pool": references(artifacts, record / "embed-pool", EMBEDDINGS)}}


@pytest.mark.parametrize("case", ["knn_embedding", "hybrid_explore", "hybrid_retrieve"])
def test_the_split_path_selects_what_the_single_mine_job_selected(tmp_path, case):
    record = GOLDEN / case
    read = {name: json.loads((record / f"{name}.json").read_text())
            for name in ("values", "measurements", "request", "single_job_selection")}
    rows = {role: [json.loads(line) for line in (record / f"{role}.jsonl").read_text().splitlines()]
            for role in ("proxy", "mining_pool")}
    artifacts = JobArtifacts(tmp_path / "inputs", tmp_path / "outputs")
    datasets = {role: snapshot(artifacts, rows[role], tmp_path / role) for role in rows}
    decisions = read["values"]["options"]
    analysis = flows.analyze({**decisions, "task_profiles": [TASK], "model": MODEL, "dataset": datasets["proxy"],
                              "measurements": artifacts.put_json(read["measurements"], ArtifactSchema.PREDICTIONS)},
                             artifacts)
    single = read["single_job_selection"]
    failing = sorted(set(GapAnalyzer.bad_sample_ids(artifacts.read_json(analysis["report"]))))
    assert failing == single["query_sample_ids"]
    settings = {"policy": read["request"]["policy"]}
    if case == "knn_embedding":
        # Keep the historical golden; translate only its old request/provenance representation.
        params = dict(read["request"]["policy"])
        space = params.pop("embedding_space", None)
        chosen = decisions["methods"]["mining"]
        assert set(params) <= chosen["params"].keys()
        chosen["params"].update(params)
        settings = {"artifact_space": space} if space else {}
        single = {key: value for key, value in single.items() if key != "policy"}
        single["method"] = chosen
    mined = flows.mine({**decisions, "report": analysis["report"], "pool": datasets["mining_pool"],
                        **settings, "exclude": read["request"]["exclude"],
                        **recorded_files(artifacts, record, read["request"])}, artifacts)
    selected = [match["sample_id"] for match in single["matches"]]
    assert selected and mined["sample_ids"] == selected                     # same ids, same order
    assert artifacts.read_json(mined["selection"]) == single                 # and the same record
    by_id = {row["sample_id"]: row for row in rows["mining_pool"]}
    manifest = artifacts.path(mined["training_manifest"]).read_text().splitlines()
    assert [json.loads(line) for line in manifest] == [by_id[key] for key in selected]
