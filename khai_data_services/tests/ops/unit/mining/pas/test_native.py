# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The registered ``deterministic_v2`` methods, alone and through the native mine operation: the gap report's confusion
groups, the mined pairs, mining from a saved gap report without scoring the proxy again (nor encoding its captions when
the evaluation's proxy vectors are given), no pair cap, the gap report from known vectors, and the task lookup."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("khai", reason="native mine integration needs the pinned Khai operation runtime")

from khai.core.cv.vocab import ArtifactSchema, Method, Module
from khai.op import registry
from khai.op.flows import GAP_REPORT, SELECTED, SELECTION
from khai.op.jobs import JobArtifacts, JobContext
from khai.op.resolved import MethodChoice
from khai.op.tasks.base import task_profile_of
from khai_data_services.ops.analyzers import analyzer
from khai_data_services.ops.flows import mine
from khai_data_services.ops.tasks import deterministic_v2, known_vectors
from khai_data_services.ops.tasks.embedding.retrieval.pas import native
from khai_data_services.ops.tasks.embedding.retrieval.pas.native import CONFUSION_KIND
from support import resolved

GAP = {"gap_fraction": 1.0, "max_gap_queries": 10, "evidence_depth": 20}
MINING = {"neighbors_per_query": 2, "max_samples": 4}
PROTOCOL = task_profile_of("khai.op.tasks.embedding.retrieval.evaluation").protocol   # the task's scoring protocol
IDENTITY = {"model": "siglip2-pas", "task_profile": "embedding.retrieval.v1", "protocol": PROTOCOL}


def manifest(rows, root):
    root.mkdir()
    path = root / "annotations.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return {"manifest": str(path), "images": str(root)}


@pytest.fixture
def run(tmp_path, pas_case):
    """The job, the pack and the output folder of one ``deterministic_v2`` mine (``encode``: the pack's encoder)."""
    (tmp_path / "attribute_vocab.json").write_text(json.dumps(pas_case.vocab))
    job = {"dataset": manifest(pas_case.proxy, tmp_path / "validation"),
           "pool": manifest(pas_case.pool, tmp_path / "training"),
           "options": {"gap_options": {"vocab_dir": str(tmp_path)}, "exclude": ["prior"], "policy": dict(MINING)}}
    choices = {Module.MINING: MethodChoice(Method.DETERMINISTIC_V2, dict(MINING)),
               Module.GAP_ANALYSIS: MethodChoice(Method.DETERMINISTIC_V2, dict(GAP))}

    def pack(encode=pas_case.encode):
        analyzer = SimpleNamespace(options=lambda given: dict(given or {}), model_id="siglip2-pas",
                                   pack=SimpleNamespace(manifest={"tasks": ["embedding.retrieval.v1"]}),
                                   task=SimpleNamespace(protocol=PROTOCOL))
        enhancer = SimpleNamespace(embed=encode, embedding_space=lambda: "siglip2.joint")
        return SimpleNamespace(resolved=SimpleNamespace(method=lambda module: choices[Module(module)]),
                               data_enhancer=enhancer, gap_analyzer=analyzer)

    return SimpleNamespace(job=job, pack=pack, output=tmp_path)


def gap_report(run, pas_case):
    """The registered ``gap_analysis.deterministic_v2`` report of the proxy."""
    request = {"rows": pas_case.proxy, "images": run.output / "validation", "encode": pas_case.encode,
               "vocab_dir": str(run.output), "identity": IDENTITY}
    return registry.get(Module.GAP_ANALYSIS, Method.DETERMINISTIC_V2)(dict(GAP)).run(request, None)


def selected(output):
    return [json.loads(line)["sample_id"] for line in (output / SELECTED).read_text().splitlines()]


def test_the_gap_report_groups_the_gaps_by_confusion(run, pas_case):
    report = gap_report(run, pas_case)
    assert report["kind"] == "khai.gap-report" and report["model"] == "siglip2-pas"
    assert report["bad_sample_count"] == 1 and report["gaps"][0]["ap"] == .5
    [failure] = report["failures"]
    assert (failure["kind"], failure["slice"], failure["sample_ids"]) == (CONFUSION_KIND, "top color: black -> blue",
                                                                          ["p1"])
    assert (failure["rank"], failure["affected_fraction"], failure["priority_score"]) == (1, 1.0, .5)


def test_a_failure_counts_the_proxy_rows_of_its_queries_as_the_router_checks_them(run, pas_case):
    # the failing caption has a second query row (same image): the group's counts are in rows, like its sample_ids
    proxy = [*pas_case.proxy, dict(pas_case.proxy[0], sample_id="p1b", role="query")]
    request = {"rows": proxy, "images": run.output / "validation", "encode": pas_case.encode,
               "vocab_dir": str(run.output), "identity": IDENTITY}
    report = registry.get(Module.GAP_ANALYSIS, Method.DETERMINISTIC_V2)(dict(GAP)).run(request, None)
    [failure] = report["failures"]
    assert failure["sample_ids"] == ["p1", "p1b"]
    assert (failure["support"], failure["affected_count"], failure["affected_fraction"]) == (2, 2, 1.0)
    assert failure["support"] <= report["sample_count"]


def test_mining_selects_positive_and_contrast_pairs(run):
    result = mine(run.pack(), run.job, run.output)
    selection = json.loads((run.output / SELECTION).read_text())
    assert selected(run.output) == ["t1", "t2"]
    assert result["count"] == 2 == len(selection["matches"])
    assert selection["policy"] == {**MINING, "method": Method.DETERMINISTIC_V2, "device": "cpu"}
    assert {link["side"] for link in selection["deft_links"]} == {"positive", "contrast"}
    assert json.loads((run.output / GAP_REPORT).read_text())["failures"][0]["kind"] == CONFUSION_KIND


def test_a_saved_gap_report_is_mined_without_scoring_the_proxy_again(run, pas_case, tmp_path):
    saved = tmp_path / "saved.json"
    saved.write_text(json.dumps(gap_report(run, pas_case)))

    def captions_only(rows, root):
        assert all("text" in row for row in rows), "the proxy images are not encoded again"
        return pas_case.encode(rows, root)

    job = {**run.job, "options": {**run.job["options"], "gap_report": str(saved)}}
    mine(run.pack(captions_only), job, run.output)
    assert selected(run.output) == ["t1", "t2"]


def test_with_the_evaluations_proxy_vectors_only_the_pool_captions_are_encoded(run, pas_case, tmp_path):
    saved = tmp_path / "saved.json"
    saved.write_text(json.dumps(gap_report(run, pas_case)))
    vectors = pas_case.encode([{"sample_id": row["sample_id"], "text": row["caption"]} for row in pas_case.proxy], None)
    np.save(tmp_path / "proxy.npy", np.stack([vectors[row["sample_id"]] for row in pas_case.proxy]))
    encoded = []

    def recording(rows, root):
        encoded.extend(row.get("text") for row in rows)
        return pas_case.encode(rows, root)

    options = {**run.job["options"], "gap_report": str(saved), "proxy_embeddings": str(tmp_path / "proxy.npy")}
    mine(run.pack(recording), {**run.job, "options": options}, run.output)
    assert selected(run.output) == ["t1", "t2"]
    assert not {row["caption"] for row in pas_case.proxy} & set(encoded)   # only pool captions were encoded
    np.save(tmp_path / "proxy.npy", np.stack([vectors["p1"]]))
    with pytest.raises(ValueError, match="1 vectors for 2 proxy rows"):
        mine(run.pack(), {**run.job, "options": options}, run.output)


def test_without_a_cap_every_eligible_pair_is_mined(run):
    uncapped = {**MINING, "max_samples": None}
    job = {**run.job, "options": {**run.job["options"], "policy": uncapped}}
    mine(run.pack(), job, run.output)
    assert selected(run.output) == ["t1", "t2"]
    assert json.loads((run.output / SELECTION).read_text())["summary"]["pair_budget"] is None


def test_the_gap_report_from_known_vectors_equals_the_encoders(run, pas_case):
    """The proxy as the evaluation scores it: query rows (their caption's vector) and gallery rows (their image's)."""
    queries = [{**row, "role": "query"} for row in pas_case.proxy]
    gallery = [{**row, "role": "gallery", "sample_id": "g-" + row["sample_id"]} for row in pas_case.proxy]
    rows = gallery + queries
    texts = pas_case.encode([{"sample_id": r["sample_id"], "text": r["caption"]} for r in queries], None)
    pixels = pas_case.encode([{"sample_id": r["sample_id"], "file_name": r["file_name"]} for r in gallery], None)

    def report(encode):
        request = {"rows": rows, "images": None, "encode": encode, "vocab_dir": str(run.output), "identity": IDENTITY}
        return registry.get(Module.GAP_ANALYSIS, Method.DETERMINISTIC_V2)(dict(GAP)).run(request, None)

    assert report(known_vectors({**texts, **pixels}))["gaps"] == report(pas_case.encode)["gaps"] != []
    with pytest.raises(ValueError, match="lack 2 rows, e.g. g-p1"):   # the gallery images' vectors are missing
        report(known_vectors(texts))


def test_the_analyze_job_reads_the_evaluations_records_and_vectors_without_a_model(run, pas_case, tmp_path):
    """The task analyzer runs ``deterministic_v2`` on an evaluation's analysis request: records by reference (its
    dataset rows and per-row predictions) and its proxy embeddings; it saves the method's report for mine."""
    queries = [{**row, "role": "query"} for row in pas_case.proxy]
    gallery = [{**row, "role": "gallery", "sample_id": "g-" + row["sample_id"]} for row in pas_case.proxy]
    rows = gallery + queries
    texts = pas_case.encode([{"sample_id": r["sample_id"], "text": r["caption"]} for r in queries], None)
    pixels = pas_case.encode([{"sample_id": r["sample_id"], "file_name": r["file_name"]} for r in gallery], None)
    artifacts = JobArtifacts(tmp_path / "inputs", tmp_path / "outputs")
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    np.save(tmp_path / "embeddings.npy", np.stack([{**texts, **pixels}[row["sample_id"]] for row in rows]))
    measurements = [{"sample_id": row["sample_id"], "identity": row["sample_id"], "evaluable": False} for row in rows]
    context = {"dataset_role": "proxy", "checkpoint": artifacts.put_json({}, ArtifactSchema.JSON),
               "dataset": artifacts.put_file(data, ArtifactSchema.DATASET_FILE),
               "predictions": artifacts.put_json(measurements, ArtifactSchema.PREDICTIONS),
               "protocol": IDENTITY["protocol"],
               "embeddings": artifacts.put_file(tmp_path / "embeddings.npy", ArtifactSchema.EMBEDDINGS)}
    request = {"schema_version": 1, "task_profile": IDENTITY["task_profile"], "options": {"vocab_dir": str(run.output)},
               "context": context}
    values = resolved({"methods": {"gap_analysis": {"default": "deterministic_v2", "deterministic_v2": dict(GAP)}}})
    job = JobContext(artifacts, tmp_path, resolved=values)
    report = analyzer(IDENTITY["task_profile"], "siglip2-pas").invoke_with_context(request, job)
    [failure] = report["failures"]
    assert (failure["slice"], failure["sample_ids"]) == ("top color: black -> blue", ["p1"])
    assert report["ranking_policy"]["id"] == "deterministic-v2.confusion-groups.v1"
    saved = artifacts.read_json(report["provenance"]["report"])
    assert saved["gaps"] == gap_report(run, pas_case)["gaps"]
    without = {**request, "context": {k: v for k, v in context.items() if k != "embeddings"}}
    with pytest.raises(ValueError, match="names none"):
        analyzer(IDENTITY["task_profile"], "siglip2-pas").invoke_with_context(without, job)


def test_mining_policy_keys_must_be_the_methods(run):
    job = {**run.job, "options": {**run.job["options"], "policy": {"top_k": 2}}}
    with pytest.raises(ValueError, match="policy keys"):
        mine(run.pack(), job, run.output)


def test_each_task_package_says_which_data_it_handles(pas_case):
    assert deterministic_v2("embedding.retrieval.v1", pas_case.proxy) is native
    plain = [{"sample_id": "q1", "caption": "a person", "identity": "7"}]
    for task, rows in (("embedding.retrieval.v1", plain), ("detection.boxes.v1", pas_case.proxy)):
        with pytest.raises(ValueError, match="no implementation"):
            deterministic_v2(task, rows)
