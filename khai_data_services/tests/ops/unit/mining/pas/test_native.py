# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The registered ``deterministic_v2`` methods on the task's native path: the gap report's confusion groups, the
mined pairs, mining from a saved gap report without scoring the proxy again (nor encoding its captions when the
evaluation's proxy vectors are given), no pair cap, the gap report from known vectors, the analyze Job reading the
evaluation's records and vectors without a model, and the task lookup."""
import json

import numpy as np
import pytest
from khai.core.cv.vocab import ArtifactSchema
from khai.op import registry, tasks
from khai.op.jobs.jobs import JobArtifacts, JobContext

from khai_data_services.ops.analyzers import analyzer
from khai_data_services.ops.modules import Module
from khai_data_services.ops.tasks import deterministic_v2, known_vectors
from khai_data_services.ops.tasks.embedding.retrieval.pas import native
from khai_data_services.ops.tasks.embedding.retrieval.pas.native import CONFUSION_KIND
from support import resolved

GAP = {"gap_fraction": 1.0, "max_gap_queries": 10, "evidence_depth": 20}
MINING = {"neighbors_per_query": 2, "max_samples": 4}
TASK = "embedding.retrieval.v1"
IDENTITY = {"model": "siglip2-pas", "task_profile": TASK, "protocol": tasks.get(TASK).protocol}


def _vocab_dir(tmp_path, pas_case):
    (tmp_path / "attribute_vocab.json").write_text(json.dumps(pas_case.vocab))
    return str(tmp_path)


def _report(rows, encode, vocab_dir, params=GAP):
    """The registered ``gap_analysis.deterministic_v2`` report of ``rows``."""
    request = {"rows": rows, "images": None, "encode": encode, "vocab_dir": vocab_dir, "identity": IDENTITY}
    return registry.get(Module.GAP_ANALYSIS, "deterministic_v2")(dict(params)).run(request, None)


def _select(pas_case, encode, vocab_dir, *, params=MINING, gap_report=None, proxy_vectors=None):
    """The registered ``mining.deterministic_v2`` ``(gap report, selection)`` of the pool."""
    request = {"proxy": pas_case.proxy, "pool": pas_case.pool, "proxy_images": None, "pool_images": None,
               "encode": encode, "exclude": ["prior"], "gap_report": gap_report, "proxy_vectors": proxy_vectors,
               "gap_params": dict(GAP), "vocab_dir": vocab_dir, "identity": IDENTITY}
    return native.select(request, dict(params))


def test_the_gap_report_groups_the_gaps_by_confusion(tmp_path, pas_case):
    report = _report(pas_case.proxy, pas_case.encode, _vocab_dir(tmp_path, pas_case))
    assert report["kind"] == "khai.gap-report" and report["model"] == "siglip2-pas"
    assert report["bad_sample_count"] == 1 and report["gaps"][0]["ap"] == .5
    [failure] = report["failures"]
    assert (failure["kind"], failure["slice"], failure["sample_ids"]) == (
        CONFUSION_KIND, "top color: black -> blue", ["p1"])
    assert (failure["rank"], failure["affected_fraction"], failure["priority_score"]) == (1, 1.0, .5)


def test_a_failure_counts_the_proxy_rows_of_its_queries_as_the_router_checks_them(tmp_path, pas_case):
    # the failing caption has a second query row (same image): the group's counts are in rows, like its sample_ids
    proxy = [*pas_case.proxy, dict(pas_case.proxy[0], sample_id="p1b", role="query")]
    report = _report(proxy, pas_case.encode, _vocab_dir(tmp_path, pas_case))
    [failure] = report["failures"]
    assert failure["sample_ids"] == ["p1", "p1b"]
    assert (failure["support"], failure["affected_count"], failure["affected_fraction"]) == (2, 2, 1.0)
    assert failure["support"] <= report["sample_count"]


def test_mining_selects_positive_and_contrast_pairs(tmp_path, pas_case):
    report, selection = _select(pas_case, pas_case.encode, _vocab_dir(tmp_path, pas_case))
    assert [row["sample_id"] for row in selection["rows"]] == ["t1", "t2"]
    assert {link["side"] for link in selection["deft_links"]} == {"positive", "contrast"}
    assert report["failures"][0]["kind"] == CONFUSION_KIND


def test_a_saved_gap_report_is_mined_without_scoring_the_proxy_again(tmp_path, pas_case):
    vocab_dir = _vocab_dir(tmp_path, pas_case)
    saved = _report(pas_case.proxy, pas_case.encode, vocab_dir)

    def captions_only(rows, root):
        assert all("text" in row for row in rows), "the proxy images are not encoded again"
        return pas_case.encode(rows, root)

    _, selection = _select(pas_case, captions_only, vocab_dir, gap_report=saved)
    assert [row["sample_id"] for row in selection["rows"]] == ["t1", "t2"]


def test_with_the_evaluations_proxy_vectors_only_the_pool_captions_are_encoded(tmp_path, pas_case):
    vocab_dir = _vocab_dir(tmp_path, pas_case)
    saved = _report(pas_case.proxy, pas_case.encode, vocab_dir)
    vectors = pas_case.encode(
        [{"sample_id": row["sample_id"], "text": row["caption"]} for row in pas_case.proxy], None)
    encoded = []

    def recording(rows, root):
        encoded.extend(row.get("text") for row in rows)
        return pas_case.encode(rows, root)

    _, selection = _select(pas_case, recording, vocab_dir, gap_report=saved, proxy_vectors=vectors)
    assert [row["sample_id"] for row in selection["rows"]] == ["t1", "t2"]
    assert not {row["caption"] for row in pas_case.proxy} & set(encoded)   # only pool captions were encoded
    without = {"p2": vectors["p2"]}   # the gap query p1's vector is missing
    with pytest.raises(ValueError, match="proxy embeddings lack 1 gap queries"):
        _select(pas_case, pas_case.encode, vocab_dir, gap_report=saved, proxy_vectors=without)


def test_without_a_cap_every_eligible_pair_is_mined(tmp_path, pas_case):
    _, selection = _select(pas_case, pas_case.encode, _vocab_dir(tmp_path, pas_case),
                           params={**MINING, "max_samples": None})
    assert [row["sample_id"] for row in selection["rows"]] == ["t1", "t2"]
    assert selection["summary"]["pair_budget"] is None


def test_the_gap_report_from_known_vectors_equals_the_encoders(tmp_path, pas_case):
    """The proxy as the evaluation scores it: query rows (their caption's vector) and gallery rows (their image's)."""
    vocab_dir = _vocab_dir(tmp_path, pas_case)
    queries = [{**row, "role": "query"} for row in pas_case.proxy]
    gallery = [{**row, "role": "gallery", "sample_id": "g-" + row["sample_id"]} for row in pas_case.proxy]
    rows = gallery + queries
    texts = pas_case.encode([{"sample_id": r["sample_id"], "text": r["caption"]} for r in queries], None)
    pixels = pas_case.encode([{"sample_id": r["sample_id"], "file_name": r["file_name"]} for r in gallery], None)
    assert _report(rows, known_vectors({**texts, **pixels}), vocab_dir)["gaps"] == \
        _report(rows, pas_case.encode, vocab_dir)["gaps"] != []
    with pytest.raises(ValueError, match="lack 2 rows, e.g. g-p1"):   # the gallery images' vectors are missing
        _report(rows, known_vectors(texts), vocab_dir)


def test_the_analyze_job_reads_the_evaluations_records_and_vectors_without_a_model(tmp_path, pas_case):
    """The task analyzer runs ``deterministic_v2`` on an evaluation's analysis request: records by reference (its
    dataset rows and per-row predictions) and its proxy embeddings; it saves the method's report for mine."""
    vocab_dir = _vocab_dir(tmp_path, pas_case)
    queries = [{**row, "role": "query"} for row in pas_case.proxy]
    gallery = [{**row, "role": "gallery", "sample_id": "g-" + row["sample_id"]} for row in pas_case.proxy]
    rows = gallery + queries
    texts = pas_case.encode([{"sample_id": r["sample_id"], "text": r["caption"]} for r in queries], None)
    pixels = pas_case.encode([{"sample_id": r["sample_id"], "file_name": r["file_name"]} for r in gallery], None)
    artifacts = JobArtifacts(tmp_path / "inputs", tmp_path / "outputs")
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    np.save(tmp_path / "embeddings.npy",
            np.stack([{**texts, **pixels}[row["sample_id"]] for row in rows]))
    measurements = [{"sample_id": row["sample_id"], "identity": row["sample_id"], "evaluable": False}
                    for row in rows]
    context = {"dataset_role": "proxy", "checkpoint": artifacts.put_json({}, ArtifactSchema.JSON),
               "dataset": artifacts.put_file(data, ArtifactSchema.DATASET_FILE),
               "predictions": artifacts.put_json(measurements, ArtifactSchema.PREDICTIONS),
               "protocol": IDENTITY["protocol"],
               "embeddings": artifacts.put_file(tmp_path / "embeddings.npy", ArtifactSchema.EMBEDDINGS)}
    request = {"schema_version": 1, "task_profile": TASK, "options": {}, "context": context,
               "iteration": 2}
    values = resolved({"methods": {"gap_analysis": {"default": "deterministic_v2",
                                                  "deterministic_v2": {**dict(GAP), "vocab_dir": vocab_dir}}}})
    job = JobContext(artifacts, tmp_path, resolved=values)
    report = analyzer(TASK, "siglip2-pas").invoke_with_context(request, job)
    [failure] = report["failures"]
    assert (failure["slice"], failure["sample_ids"]) == ("top color: black -> blue", ["p1"])
    assert report["ranking_policy"]["id"] == "deterministic-v2.confusion-groups.v1"
    saved = artifacts.read_json(report["provenance"]["report"])
    assert saved["gaps"] == _report(pas_case.proxy, pas_case.encode, vocab_dir)["gaps"]
    # the stored report carries the round it analyzed and the evaluated dataset's identity
    assert saved["iteration"] == 2 and report["gap_report"]["iteration"] == 2
    dataset = {"role": "proxy", "digest": context["dataset"]["sha256"]}
    assert saved["dataset"] == dataset and report["gap_report"]["dataset"] == dataset
    without = {**request, "context": {key: value for key, value in context.items() if key != "embeddings"}}
    with pytest.raises(ValueError, match="names none"):
        analyzer(TASK, "siglip2-pas").invoke_with_context(without, job)


def test_each_task_package_says_which_data_it_handles(pas_case):
    assert deterministic_v2(TASK, pas_case.proxy) is native
    plain = [{"sample_id": "q1", "caption": "a person", "identity": "7"}]
    for task, rows in ((TASK, plain), ("detection.boxes.v1", pas_case.proxy)):
        with pytest.raises(ValueError, match="no implementation"):
            deterministic_v2(task, rows)
