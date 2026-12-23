# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``select.annotated.deterministic-v2`` mines PAS pool pairs from the round's analysis: the saved gap report
(``report.provenance.report``), the routed seeds and the embedding files — the evaluation's proxy vectors and
the ``embed`` Job's pool-caption vectors — never a model."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from khai.core.cv.validation import digest
from khai.core.cv.vocab import ArtifactSchema
from khai.op.datasets import DatasetKind
from khai.op.jobs.jobs import JobArtifacts, JobContext
from khai_data_services.contracts import RoutingStatus
from khai_data_services.ops.mining import DeterministicV2Selector
from khai_data_services.ops.services import snapshot_dataset
from support import resolved

FORMAT, TASK, MODEL = "retrieval.identities", "embedding.retrieval.v1", "siglip2-pas"


def _row(key, identity, caption, color):
    return {"sample_id": key, "file_name": f"{key}.png", "identity": identity, "dataset": "A",
            "query_type": "easy", "caption": caption, "image_attr_values": [color],
            "text_attr_values": [color], "image_accessory_ids": [], "text_accessory_ids": []}


PROXY = [_row("p1", "a", "black", 1), _row("p2", "b", "blue", 2)]
POOL = [_row("t1", "c", "black cotton", 1), _row("t2", "d", "blue cotton", 2),
        _row("t3", "e", "black cotton", 1), _row("t4", "f", "red cotton", 3)]
HELDOUT = [{"sample_id": "h1", "file_name": "h1.png", "identity": "h"}]


def _snapshot(artifacts, rows, directory):
    (directory / "images").mkdir(parents=True)
    for row in rows:
        (directory / "images" / row["file_name"]).write_text(f"image of {row['sample_id']}")
    (directory / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return snapshot_dataset(artifacts, directory, DatasetKind(directory.name, FORMAT))


@pytest.fixture
def staged(tmp_path):
    artifacts = JobArtifacts(tmp_path / "inputs", tmp_path / "outputs")
    datasets = {role: _snapshot(artifacts, rows, tmp_path / role)
                for role, rows in (("proxy", PROXY), ("mining_pool", POOL), ("benchmark", HELDOUT))}
    proxy_bundle = artifacts.read_json(datasets["proxy"])
    report = {"schema_version": 1, "task_profile": TASK,
              "context": {"dataset": proxy_bundle["files"][proxy_bundle["manifest"]], "protocol": "retrieval.v2",
                          "dataset_role": "proxy"},
              "failures": [{"failure_id": "f1", "kind": "attribute_confusion"}]}
    vectors = np.tile(np.eye(4, dtype=np.float32)[0], (len(POOL), 1))
    vectors[1] = [0, 1, 0, 0]
    npy = tmp_path / "pool.npy"
    np.save(npy, vectors)
    pool_embeddings = artifacts.put_file(npy, ArtifactSchema.EMBEDDINGS)
    pool_ids = artifacts.put_json([row["sample_id"] for row in POOL], ArtifactSchema.JSON)
    context = JobContext(artifacts, tmp_path / "workspace", resolved=resolved(
        {"methods": {"mining": {"default": "deterministic_v2",
                                "deterministic_v2": {"neighbors_per_query": 2, "max_samples": 4}}}}))
    context.workspace.mkdir(exist_ok=True)
    gap_report = {"options": {"gap_fraction": 0.5, "max_gap_queries": 4, "evidence_depth": 2}, "gaps": []}
    report["provenance"] = {"report": artifacts.put_json(gap_report, ArtifactSchema.JSON)}
    routing = {"task_profile": TASK, "status": RoutingStatus.PROPOSED,
               "report_digest": __import__("khai.core.cv.validation", fromlist=["digest"]).digest(report),
               "decisions": [{"failure_id": "f1", "component": {"component_id": "select.annotated.deterministic-v2",
                                                              "version": 1},
                              "query_sample_ids": ["p1"]}]}
    request = {"schema_version": 1, "report": report, "routing": routing,
               "proxy": datasets["proxy"], "pool": datasets["mining_pool"], "heldout": [datasets["benchmark"]],
               "configuration": {"neighbors_per_query": 2, "max_samples": 4}, "exclude": [], "model": MODEL,
               "pool_embeddings": pool_embeddings, "pool_sample_ids": pool_ids}
    return SimpleNamespace(artifacts=artifacts, context=context, request=request, gap_report=gap_report)


def test_the_selector_needs_the_saved_gap_report(staged):
    report = {**staged.request["report"], "provenance": {}}
    routing = {**staged.request["routing"], "report_digest": digest(report)}
    request = {**staged.request, "report": report, "routing": routing}
    with pytest.raises(ValueError, match="provenance.report"):
        DeterministicV2Selector((TASK,)).invoke_with_context(request, staged.context)


def test_the_selector_checks_the_embedding_inputs(staged):
    request = {**staged.request, "pool_sample_ids": staged.artifacts.put_json(["p1"], ArtifactSchema.JSON)}
    with pytest.raises(ValueError, match="cover the mining pool"):
        DeterministicV2Selector((TASK,)).invoke_with_context(request, staged.context)


def test_the_selector_checks_the_proxy_embeddings_cover_the_rows(staged, tmp_path):
    npy = tmp_path / "proxy.npy"
    np.save(npy, np.asarray([[1, 0, 0, 0]], dtype=np.float32))
    request = {**staged.request, "embeddings": staged.artifacts.put_file(npy, ArtifactSchema.EMBEDDINGS)}
    with pytest.raises(ValueError, match="hold 1 vectors for 2 rows"):
        DeterministicV2Selector((TASK,)).invoke_with_context(request, staged.context)


def test_the_selector_mines_only_with_the_resolved_method(staged):
    context = JobContext(staged.artifacts, staged.context.workspace, resolved=resolved(
        {"methods": {"mining": {"default": "knn_embedding"}}}))
    with pytest.raises(ValueError, match="not knn_embedding"):
        DeterministicV2Selector((TASK,)).invoke_with_context(staged.request, context)
