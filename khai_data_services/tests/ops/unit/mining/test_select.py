# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``select`` picks from mining scores read from files exactly what the in-memory path picks.

The batches are synthetic (float32 unit embeddings and float64 uncertainties, as a model's scorer
produces them): no model and no model stack code is needed.
"""

import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from khai.core.cv.schema.mining import Exclusions, PredictionEvidence, SampleIdentity
from khai.core.cv.vocab import ArtifactSchema
from khai.op import container, plugins, registry
from khai.op.jobs.jobs import JobArtifacts
from khai.op.mining import (
    MiningBatch,
    MiningSample,
    ScoreFiles,
    read_scores,
    write_scores,
)
from khai.op.resolved import MethodChoice
from khai_data_services.contracts import MiningResult
from khai_data_services.ops.methods.mining.hybrid import HybridMining
from khai_data_services.ops.methods.mining.params import HybridMiningParams
from khai_data_services.ops.select import SelectionRequest, select
from support import REFERRING, job_values, mgd_datasets

SPACE, MODEL, CONTEXT = "siglip2:sha256:model:preprocessing", "sha256:model", "sha256:context"


def policy(**changes):
    values = {
        "max_samples": 12,
        "neighbors_per_query": 3,
        "candidate_multiplier": 4,
        "min_similarity": 0.3,
        "hard_min_similarity": -0.2,
        "similarity_step": 0.1,
        "duplicate_similarity": 0.999,
        "exploration_fraction": 0.4,
        "diversity_weight": 0.3,
        "chunk_size": 7,
    }
    return HybridMiningParams(**(values | changes)).model_dump(mode="json")


def unit_float32(rng, count):
    """``count`` float32 unit rows, normalized in float32 as the model's encoder does."""
    values = rng.normal(size=(count, 16)).astype(np.float32)
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def evidence(uncertainty):
    return PredictionEvidence(uncertainty=uncertainty, model_id=MODEL, context_id=CONTEXT,
                              diagnostics={"color": {"entropy": uncertainty, "highest_scoring_concept": "red"}})


def synthetic_batch(seed, explore=True):
    """Forty scored pool samples (some sharing an acquisition unit) and four failure queries."""
    rng = np.random.default_rng(seed)
    uncertainties = rng.uniform(size=40)   # float64: a float32 file would change them
    candidates = [
        MiningSample(SampleIdentity(sample_id=f"pool-{index:02}", acquisition_unit_id=f"unit-{index % 30}",
                                    content_sha256=f"{index:064x}"),
                     vector, SPACE, evidence(float(uncertainties[index])) if explore else None)
        for index, vector in enumerate(unit_float32(rng, 40))
    ]
    queries = [MiningSample(SampleIdentity(sample_id=f"query-{index}", acquisition_unit_id=f"proxy-{index}",
                                           content_sha256=f"{1000 + index:064x}"), vector, SPACE)
               for index, vector in enumerate(unit_float32(rng, 4))]
    exclusions = Exclusions(sample_ids=frozenset({"pool-03", "trained-elsewhere"}),
                            acquisition_unit_ids=frozenset({"unit-7"}), content_sha256s=frozenset({f"{11:064x}"}))
    identities = (MODEL, CONTEXT) if explore else (None, None)
    return MiningBatch(candidates, queries, SPACE, *identities, exclusions)


def through_files(batch, directory):
    """``batch`` after its file form: written, then read back."""
    files = ScoreFiles.inside(directory)
    write_scores(batch, files)
    return read_scores(files)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("explore", [True, False])
def test_selection_from_files_equals_the_in_memory_selection(tmp_path, seed, explore):
    """Same ids, same order, same scores, same evidence, same audit summary."""
    batch = synthetic_batch(seed, explore)
    params = policy(exploration_fraction=0.4 if explore else 0)
    in_memory = HybridMining(params).select(batch)
    from_files = HybridMining(params).select(through_files(batch, tmp_path))
    assert in_memory.matches, "the fixture must select something"
    assert [match.sample_id for match in from_files.matches] == [match.sample_id for match in in_memory.matches]
    assert from_files.matches == in_memory.matches
    assert from_files.evidence == in_memory.evidence
    assert from_files.summary == in_memory.summary
    assert from_files == in_memory
    if explore:
        assert {match.reason for match in in_memory.matches} == {"failure_neighbor", "uncertainty_exploration"}
        assert set(in_memory.evidence) == {match.sample_id for match in in_memory.matches}


def test_selection_from_files_is_independent_of_the_written_order(tmp_path):
    batch = synthetic_batch(5)
    params = policy()
    reordered = replace(batch, candidates=batch.candidates[::-1], queries=batch.queries[::-1])
    assert HybridMining(params).select(through_files(reordered, tmp_path)) == HybridMining(params).select(batch)


def test_registered_method_runs_the_loaded_file_form(tmp_path):
    """``run`` takes what ``read_scores`` returns; its JSON result is the in-memory selection's."""
    batch = synthetic_batch(4)
    params = policy()
    method = registry.get("mining", "hybrid_mining")(params)
    result = method.run({"batch": through_files(batch, tmp_path)}, None)
    MiningResult.check(result)
    assert result == HybridMining(params).select(batch).model_dump(mode="json")


def test_uncertainty_keeps_the_bits_that_decide_a_ranking(tmp_path):
    """Two pool samples whose uncertainties differ only below float32 precision: the larger one wins in
    memory, and from the files too (a float32 round trip would tie them and pick the other by id)."""
    lower = 0.7
    higher = float(np.nextafter(lower, 1))
    assert np.float32(lower) == np.float32(higher) and higher > lower
    vectors = np.eye(16, dtype=np.float32)
    candidates = [MiningSample(SampleIdentity(sample_id="a-lower"), vectors[0], SPACE, evidence(lower)),
                  MiningSample(SampleIdentity(sample_id="b-higher"), vectors[1], SPACE, evidence(higher))]
    batch = MiningBatch(candidates, [], SPACE, MODEL, CONTEXT)
    params = policy(max_samples=1, exploration_fraction=1.0, diversity_weight=0.0)
    in_memory = HybridMining(params).select(batch)
    from_files = HybridMining(params).select(through_files(batch, tmp_path))
    assert [match.sample_id for match in in_memory.matches] == ["b-higher"]
    assert from_files == in_memory
    assert from_files.matches[0].uncertainty.hex() == higher.hex()


def pool_rows(batch):
    """The pool manifest the scores came from: every scored sample and the rows the scorer screened out."""
    scored = {sample.identity.sample_id: {"sample_id": sample.identity.sample_id, "file_name": f"{index}.png"}
              for index, sample in enumerate(batch.candidates)}
    return {**scored, "pool-screened": {"sample_id": "pool-screened", "file_name": "screened.png"}}


def test_select_records_what_the_combined_path_recorded(tmp_path):
    """The selection record: the method's result, the pool counts added to its summary, the embedding
    space, the query and excluded ids and the chosen pool rows, unchanged."""
    batch = synthetic_batch(6)
    pool = pool_rows(batch)
    params = policy()
    expected = HybridMining(params).select(batch)
    choice = MethodChoice("hybrid_mining", params)
    selection = select(SelectionRequest(through_files(batch, tmp_path), pool, choice), lambda: None)
    assert selection["matches"] == expected.model_dump(mode="json")["matches"]
    assert selection["evidence"] == expected.model_dump(mode="json")["evidence"]
    assert selection["summary"] == {**expected.model_dump(mode="json")["summary"],
                                    "input_pool": len(pool), "excluded": 1}
    assert selection["embedding_space"] == SPACE
    assert selection["query_sample_ids"] == ["query-0", "query-1", "query-2", "query-3"]
    assert selection["excluded_sample_ids"] == ["pool-03", "trained-elsewhere"]
    assert selection["rows"] == [pool[match.sample_id] for match in expected.matches]
    MiningResult.check({key: selection[key] for key in ("schema_version", "matches", "summary", "evidence")})


def test_select_refuses_another_method_and_scores_of_another_pool(tmp_path):
    batch = synthetic_batch(7)
    pool = pool_rows(batch)
    hybrid = MethodChoice("hybrid_mining", policy())
    with pytest.raises(ValueError, match="the Job's mining method is knn_embedding"):
        select(SelectionRequest(batch, pool, MethodChoice("knn_embedding", {})), lambda: None)
    del pool["pool-00"]
    with pytest.raises(ValueError, match="outside the mining pool"):
        select(SelectionRequest(batch, pool, hybrid), lambda: None)


def test_select_propagates_cancellation():
    def cancel():
        raise InterruptedError("stop")

    batch = synthetic_batch(8)
    choice = MethodChoice("hybrid_mining", policy())
    with pytest.raises(InterruptedError):
        select(SelectionRequest(batch, pool_rows(batch), choice), cancel)


def snapshot_scores(datasets, artifacts):
    """Scores over the fixture pool snapshot's two samples, for one failure query."""
    pool = artifacts.read_json(datasets["mining_pool"])
    rows = [json.loads(line) for line in artifacts.path(pool["files"][pool["manifest"]]).read_text().splitlines()]
    vectors = np.eye(4, dtype=np.float32)
    candidates = [MiningSample(SampleIdentity(sample_id=REFERRING.sample_id(row)), vector, SPACE, evidence(score))
                  for row, vector, score in zip(rows, vectors[1:3], (0.25, 0.75), strict=True)]
    return MiningBatch(candidates, [MiningSample(SampleIdentity(sample_id="failing"), vectors[0], SPACE)],
                       SPACE, MODEL, CONTEXT), rows


def select_options(datasets, references):
    values = job_values({"methods": {"mining": {"default": "hybrid_mining", "hybrid_mining": {
        "max_samples": 1, "exploration_fraction": 1.0, "diversity_weight": 0.0}}}})
    return {**values["options"], "scores": references, "pool": datasets["mining_pool"],
            "policy": {"duplicate_similarity": 1.0}}


@pytest.fixture
def staged(tmp_path):
    """The fixture snapshots and the three score files as artifacts: ``(artifacts, datasets, rows, references)``."""
    artifacts = JobArtifacts(tmp_path / "inputs", tmp_path / "outputs")
    datasets = mgd_datasets(artifacts, tmp_path / "data")
    batch, rows = snapshot_scores(datasets, artifacts)
    files = ScoreFiles.inside(tmp_path / "scores")
    write_scores(batch, files)
    references = {"document": artifacts.put_file(files.document, ArtifactSchema.MINING_SCORES),
                  "candidates": artifacts.put_file(files.candidates, ArtifactSchema.MINING_EMBEDDINGS),
                  "queries": artifacts.put_file(files.queries, ArtifactSchema.MINING_EMBEDDINGS)}
    return artifacts, datasets, rows, references


def test_select_is_a_model_free_operation_of_the_data_stack(staged):
    """The data plug-in offers ``select`` as a service; it answers the chosen pool rows as a training manifest
    and the selection record."""
    artifacts, datasets, rows, references = staged
    data = next(plugin for plugin in plugins.active() if plugin.name == "data")
    assert "select" in data.operations
    service = plugins.registries().services["select"]
    result = service(select_options(datasets, references), artifacts)
    chosen = REFERRING.sample_id(rows[1])   # the more uncertain of the two
    assert (result["count"], result["sample_ids"], result["pool"]) == (1, [chosen], datasets["mining_pool"])
    assert result["training_manifest"]["schema"] == ArtifactSchema.TRAINING_SAMPLES
    assert [json.loads(line) for line in artifacts.path(result["training_manifest"]).read_text().splitlines()] == [rows[1]]
    record = artifacts.read_json(result["selection"])
    assert record["policy"] == {"duplicate_similarity": 1.0}
    assert record["summary"]["policy"]["duplicate_similarity"] == 1.0
    assert (record["summary"]["input_pool"], record["summary"]["excluded"]) == (2, 0)
    assert record["query_sample_ids"] == ["failing"] and record["embedding_space"] == SPACE
    assert list(record["evidence"]) == [chosen] and "rows" not in record


def test_select_runs_as_a_job_without_a_pack(staged, tmp_path):
    """``khai-op run`` executes a ``select`` Job from its options and staged artifacts: no pack, no checkpoint."""
    artifacts, datasets, rows, references = staged
    job = {"contract_version": 1, "operation": "select", "model": "", "pack": "", "checkpoint": "", "config": {},
           "output": ".", "options": select_options(datasets, references)}
    paths = container.JobPaths(tmp_path / "job.json", artifacts.root, tmp_path / "job-outputs")
    result, _ = container.execute(job, paths, ())
    report = json.loads((paths.outputs / result["report"]).read_text())
    assert result["operation"] == "select" and report["sample_ids"] == [REFERRING.sample_id(rows[1])]


def test_select_service_refuses_incomplete_or_foreign_options(staged):
    artifacts, datasets, _, references = staged
    service = plugins.registries().services["select"]
    options = select_options(datasets, references)
    with pytest.raises(ValueError, match="must name hybrid_mining parameters"):
        service({**options, "policy": {"top_k": 3}}, artifacts)
    with pytest.raises(ValueError, match="options.scores with the references document, candidates, queries"):
        service({**options, "scores": {"document": references["document"]}}, artifacts)
    with pytest.raises(ValueError, match="options.pool"):
        service({key: value for key, value in options.items() if key != "pool"}, artifacts)
    with pytest.raises(ValueError, match="mining_pool dataset snapshot"):
        service({**options, "pool": datasets["proxy"]}, artifacts)
    swapped = {**references, "candidates": references["queries"]}
    with pytest.raises(ValueError, match="differ from the scores document"):
        service({**options, "scores": swapped}, artifacts)


def test_select_loads_no_model_framework_and_no_model_stack():
    completed = subprocess.run(
        [sys.executable, "-c", """
import sys
import khai_data_services.ops.select
import khai.op.mining
assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
assert not any(name == 'khai_pytorch' or name.startswith('khai_pytorch.') for name in sys.modules)
"""],
        capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
