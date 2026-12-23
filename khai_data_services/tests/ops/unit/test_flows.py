# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``analyze``, ``mine`` and ``pseudo_label`` answer from the files a model stack saved (measurements,
embeddings, mining scores, predictions): no model, no pack and no model stack code.
"""

import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from khai.core.cv.api import ValidationError
from khai.core.cv.schema.mining import PredictionEvidence, SampleIdentity
from khai.core.cv.vocab import ArtifactSchema
from khai.op import container, plugins, tasks
from khai.op.datasets import DatasetKind, dataset_index
from khai.op.embeddings import EmbeddingFiles, write_embeddings
from khai.op.jobs.jobs import JobArtifacts
from khai.op.mining import MiningBatch, MiningSample, ScoreFiles, write_scores
from khai.op.vectors import unit
from khai_data_services.contracts import GapReport
from khai_data_services.gear.names import ANALYZE, MINE, PSEUDO_LABEL
from khai_data_services.ops import flows
from khai_data_services.ops.analysis import gap_analyzer
from khai_data_services.ops.components.gap_analyzer import Evidence
from khai_data_services.ops.methods.auto_labeling.model_pseudo_label import (
    ModelPseudoLabel,
)
from khai_data_services.ops.methods.mining import select_neighbors
from khai_data_services.ops.select import select_service
from khai_data_services.ops.services import snapshot_dataset
from support import REFERRING, job_values, mgd_datasets, resolved, scored

MODEL, SPACE = "probe-model", "probe-model.text.v1"
POLICY = {"top_k": 5, "max_samples": 5, "similarity_threshold": 0.9}
EXACT = np.array([[False, True], [True, True]])   # the fixture region: every pixel but (0, 0)


@pytest.fixture
def staged(tmp_path):
    """The fixture snapshots as artifacts and their rows by sample id: ``(artifacts, datasets, proxy, pool)``."""
    artifacts = JobArtifacts(tmp_path / "inputs", tmp_path / "outputs")
    datasets = mgd_datasets(artifacts, tmp_path / "data")
    proxy = dataset_index(artifacts, datasets["proxy"])[1]
    pool = dataset_index(artifacts, datasets["mining_pool"])[1]
    return artifacts, datasets, proxy, pool


def options(**values):
    """A Job's ``options``: the host-resolved decision values and the operation's own ``values``."""
    return {**job_values()["options"], "task_profiles": [REFERRING.id], **values}


def saved_measurements(artifacts, rows):
    """What ``predict`` saves for the proxy: the first expression is a false absence, the second an exact mask."""
    predictions = [{"no_target": True}, {"mask": EXACT}]
    measurements = scored("flows.proxy", list(rows.values()), predictions)
    return measurements, artifacts.put_json(measurements, ArtifactSchema.PREDICTIONS)


def gap_report(staged):
    """The ``analyze`` result and its report for the fixture proxy."""
    artifacts, datasets, proxy, _ = staged
    _, reference = saved_measurements(artifacts, proxy)
    result = flows.analyze(options(dataset=datasets["proxy"], measurements=reference, model=MODEL), artifacts)
    return result, artifacts.read_json(result["report"])


def test_analyze_reports_the_gaps_of_saved_measurements(staged):
    artifacts, _, proxy, _ = staged
    measurements, _ = saved_measurements(artifacts, proxy)
    result, report = gap_report(staged)
    expected = gap_analyzer(REFERRING, MODEL, resolved()).analyze(Evidence(proxy.values(), measurements))
    assert report == json.loads(json.dumps(expected))
    assert (result["count"], result["task_profile"]) == (1, REFERRING.id)
    assert (report["model"], report["bad_sample_count"]) == (MODEL, 1)
    assert {failure["kind"] for failure in report["failures"]} == {"referring.false_absence"}
    GapReport.check(report)  # the written report is the document the gear's contract describes


def test_analyze_refuses_measurements_that_do_not_cover_the_dataset(staged):
    artifacts, datasets, proxy, _ = staged
    measurements, reference = saved_measurements(artifacts, proxy)
    values = options(dataset=datasets["proxy"], measurements=reference, model=MODEL)
    for missing in ("dataset", "measurements", "model"):
        with pytest.raises(ValueError, match=f"analyze requires options.{missing}"):
            flows.analyze({key: value for key, value in values.items() if key != missing}, artifacts)
    with pytest.raises(ValueError, match="one task profile"):
        flows.analyze({**values, "task_profiles": []}, artifacts)
    with pytest.raises(ValueError, match="do not cover the dataset"):
        flows.analyze({**values, "measurements": artifacts.put_json(measurements[:1])}, artifacts)
    named = [{**measurement, "sample_id": key} for key, measurement in zip(proxy, measurements)]
    with pytest.raises(ValueError, match="not in dataset order"):
        flows.analyze({**values, "measurements": artifacts.put_json(named[::-1])}, artifacts)


def embedded(artifacts, directory, vectors):
    """``vectors`` written the way ``embed`` writes them; the ``{vectors, sample_ids}`` references."""
    files = EmbeddingFiles.inside(directory)
    write_embeddings({key: np.asarray(value, dtype=np.float32) for key, value in vectors.items()}, files)
    return {"vectors": artifacts.put_file(files.vectors, ArtifactSchema.DATASET_FILE),
            "sample_ids": artifacts.put_file(files.sample_ids, ArtifactSchema.JSON)}


def mine_options(staged, tmp_path):
    """A ``knn_embedding`` ``mine`` Job on the fixture: the failing proxy sample points along the first axis,
    as the first pool sample does. The vectors are not unit length: the model's values are saved unchanged."""
    artifacts, datasets, proxy, pool = staged
    queries = dict(zip(proxy, ([3, 0], [0, 1])))
    candidates = dict(zip(pool, ([2, 0.02], [0, 5])))
    embeddings = {"space": SPACE, "queries": embedded(artifacts, tmp_path / "proxy-embeddings", queries),
                  "pool": embedded(artifacts, tmp_path / "pool-embeddings", candidates)}
    values = options(report=gap_report(staged)[0]["report"], pool=datasets["mining_pool"],
                     embeddings=embeddings)
    values["methods"]["mining"]["params"].update(POLICY)
    return values, queries, candidates


def test_mine_selects_the_neighbours_of_the_failures_from_saved_embeddings(staged, tmp_path):
    artifacts, datasets, proxy, pool = staged
    values, queries, candidates = mine_options(staged, tmp_path)
    failing, near = next(iter(proxy)), next(iter(pool))
    result = flows.mine(values, artifacts)
    assert (result["count"], result["sample_ids"], result["pool"]) == (1, [near], datasets["mining_pool"])
    manifest = artifacts.path(result["training_manifest"]).read_text().splitlines()
    assert [json.loads(line) for line in manifest] == [pool[near]]
    params = {**resolved().method("mining").params, **POLICY}
    in_memory = select_neighbors({failing: unit(np.float32(queries[failing]))},
                                 {key: unit(np.float32(value)) for key, value in candidates.items()}, params)
    assert artifacts.read_json(result["selection"]) == {
        "embedding_space": SPACE, "query_sample_ids": [failing], "excluded_sample_ids": [],
        "matches": in_memory, "method": values["methods"]["mining"]}
    skipped = flows.mine({**values, "exclude": [near]}, artifacts)
    assert (skipped["count"], artifacts.read_json(skipped["selection"])["excluded_sample_ids"]) == (0, [near])


def test_mine_refuses_incomplete_or_foreign_files(staged, tmp_path):
    artifacts, datasets, proxy, pool = staged
    values = mine_options(staged, tmp_path)[0]
    with pytest.raises(ValueError, match="mine requires options.embeddings"):
        flows.mine({key: value for key, value in values.items() if key != "embeddings"}, artifacts)
    with pytest.raises(ValueError, match="options.methods.mining, not options.policy"):
        flows.mine({**values, "policy": {"top_k": 1}}, artifacts)
    with pytest.raises(ValueError, match="must match the pinned artifact context"):
        flows.mine({**values, "artifact_space": "another.v1"}, artifacts)
    with pytest.raises(ValueError, match="another mining pool"):
        flows.mine({**values, "exclude": ["elsewhere"]}, artifacts)
    with pytest.raises(ValueError, match="mining_pool dataset snapshot"):
        flows.mine({**values, "pool": datasets["proxy"]}, artifacts)
    embeddings = values["embeddings"]
    partial = embedded(artifacts, tmp_path / "partial", {next(iter(pool)): [1, 0]})
    with pytest.raises(ValueError, match="do not cover every unused pool sample"):
        flows.mine({**values, "embeddings": {**embeddings, "pool": partial}}, artifacts)
    with pytest.raises(ValueError, match="outside the mining pool"):
        flows.mine({**values, "embeddings": {**embeddings, "pool": embeddings["queries"]}}, artifacts)
    passing = embedded(artifacts, tmp_path / "passing", {list(proxy)[1]: [0, 1]})
    with pytest.raises(ValueError, match="absent from the proxy embeddings"):
        flows.mine({**values, "embeddings": {**embeddings, "queries": passing}}, artifacts)
    with pytest.raises(ValueError, match="references vectors, sample_ids"):
        flows.mine({**values, "embeddings": {**embeddings, "pool": {"vectors": embeddings["pool"]["vectors"]}}}, artifacts)


def test_mine_with_hybrid_mining_is_the_selection_from_mining_scores(staged, tmp_path):
    artifacts, datasets, _, pool = staged
    vectors = np.eye(4, dtype=np.float32)
    evidence = [PredictionEvidence(uncertainty=score, model_id="model", context_id="context") for score in (0.25, 0.75)]
    candidates = [MiningSample(SampleIdentity(sample_id=key), vector, SPACE, scored)
                  for key, vector, scored in zip(pool, vectors[1:3], evidence, strict=True)]
    batch = MiningBatch(candidates, [MiningSample(SampleIdentity(sample_id="failing"), vectors[0], SPACE)],
                        SPACE, "model", "context")
    files = ScoreFiles.inside(tmp_path / "scores")
    write_scores(batch, files)
    scores = {"document": artifacts.put_file(files.document, ArtifactSchema.MINING_SCORES),
              "candidates": artifacts.put_file(files.candidates, ArtifactSchema.MINING_EMBEDDINGS),
              "queries": artifacts.put_file(files.queries, ArtifactSchema.MINING_EMBEDDINGS)}
    hybrid = job_values({"methods": {"mining": {"default": "hybrid_mining", "hybrid_mining": {
        "max_samples": 1, "exploration_fraction": 1.0, "diversity_weight": 0.0}}}})["options"]
    values = {**hybrid, "scores": scores, "pool": datasets["mining_pool"]}
    mined = flows.mine(values, artifacts)
    assert mined == select_service(values, artifacts)
    assert mined["sample_ids"] == [list(pool)[1]]   # the more uncertain of the two


def saved_predictions(artifacts, task, pairs):
    """What ``infer`` saves: one line per row, its identity and its serialized prediction."""
    lines = [{**task.describe(row), **task.serialize(prediction)} for row, prediction in pairs]
    path = artifacts.inputs.parent / f"predictions-{len(list(artifacts.inputs.parent.glob('predictions-*')))}.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return artifacts.put_file(path, ArtifactSchema.PREDICTIONS)


def test_pseudo_label_labels_the_rows_whose_saved_prediction_commits_to_a_target(staged):
    artifacts, datasets, _, pool = staged
    rows = list(pool.values())
    predictions = [{"mask": EXACT}, {"no_target": True}]
    reference = saved_predictions(artifacts, REFERRING, zip(rows, predictions))
    values = options(dataset=datasets["mining_pool"], predictions=reference)
    result = flows.pseudo_label(values, artifacts)
    labeled = [json.loads(line) for line in artifacts.path(result["rows"]).read_text().splitlines()]
    assert result["count"] == 1 and labeled == [REFERRING.to_label(rows[0], predictions[0])]
    assert labeled[0]["grounding"]["regions"][0]["pseudo_label"] is True
    swapped = saved_predictions(artifacts, REFERRING, zip(rows, predictions[::-1]))
    assert flows.pseudo_label({**values, "predictions": swapped}, artifacts)["count"] == 1
    reordered = saved_predictions(artifacts, REFERRING, zip(rows[::-1], predictions))
    with pytest.raises(ValueError, match="not in dataset order"):
        flows.pseudo_label({**values, "predictions": reordered}, artifacts)
    short = saved_predictions(artifacts, REFERRING, zip(rows[:1], predictions))
    with pytest.raises(ValueError, match="do not cover the dataset"):
        flows.pseudo_label({**values, "predictions": short}, artifacts)
    with pytest.raises(ValueError, match="pseudo_label requires options.predictions"):
        flows.pseudo_label({key: value for key, value in values.items() if key != "predictions"}, artifacts)


def test_model_pseudo_label_run_is_the_pseudo_label_service_under_its_params(staged):
    """A component Job that binds ``auto_labeling`` runs the same ``pseudo_label`` service as the
    operation's own Job, with the method's params as the Job's ``auto_labeling`` choice.
    """
    artifacts, datasets, _, pool = staged
    rows = list(pool.values())
    predictions = [{"mask": EXACT}, {"no_target": True}]
    reference = saved_predictions(artifacts, REFERRING, zip(rows, predictions))
    values = options(dataset=datasets["mining_pool"], predictions=reference)
    method = ModelPseudoLabel({"min_confidence": 0.5})
    context = SimpleNamespace(artifacts=artifacts)
    assert method.run(values, context) == flows.pseudo_label(values, artifacts)
    request = {key: value for key, value in values.items() if key != "methods"}
    assert method.run(request, context) == flows.pseudo_label(values, artifacts)
    with pytest.raises(ValidationError, match="inside a Job"):
        method.run(values, None)


def test_the_expression_tasks_label_from_their_own_labelers():
    """The registry carries each expression task's pseudo-label form: the grounding top box and the
    referring mask become the referred region, a no-target prediction labels no region.
    """
    row = {"image_id": 1, "file_name": "x.jpg",
           "grounding": {"expression_id": 0, "sent_id": 0, "expression": "o", "regions": []}}
    grounding = tasks.get("detection.grounding.v1")
    assert grounding.to_label(row, {"boxes": [{"box": [0, 0, 1, 1], "score": .9}], "no_target": True})["grounding"]["regions"] == []
    labeled = grounding.to_label(row, {"boxes": [{"box": [0, 0, 1, 1], "score": .9}, {"box": [1, 1, 2, 2], "score": .5}]})
    assert labeled["grounding"]["regions"] == [{"bbox": [0.0, 0.0, 1.0, 1.0], "pseudo_label": True}]
    mask = np.array([[False, True], [True, True]])
    saved = json.loads(json.dumps(REFERRING.serialize({"mask": mask})))
    assert REFERRING.to_label(row, saved) == REFERRING.to_label(row, {"mask": mask})  # a saved prediction labels like the live one


def test_box_pseudo_labels_keep_boxes_at_the_jobs_confidence(tmp_path):
    boxes = tasks.get("detection.boxes.v1")
    data = tmp_path / "data"
    (data / "images").mkdir(parents=True)
    (data / "images" / "x.jpg").write_text("synthetic pixels")
    row = {"image_id": 1, "file_name": "x.jpg", "annotations": []}
    (data / "annotations.jsonl").write_text(json.dumps(row) + "\n")
    artifacts = JobArtifacts(tmp_path / "inputs", tmp_path / "outputs")
    dataset = snapshot_dataset(artifacts, data, DatasetKind("mining_pool", boxes.profile.annotation.data_format))
    confidence = resolved().method("auto_labeling").params["min_confidence"]
    prediction = {"boxes": [{"class_id": 1, "box": [0, 0, 1, 1], "score": confidence},
                            {"class_id": 2, "box": [0, 0, 1, 1], "score": confidence - .01}]}
    reference = saved_predictions(artifacts, boxes, [(row, prediction)])
    values = {**job_values()["options"], "task_profiles": [boxes.id], "dataset": dataset, "predictions": reference}
    result = flows.pseudo_label(values, artifacts)
    labeled = [json.loads(line) for line in artifacts.path(result["rows"]).read_text().splitlines()]
    assert [annotation["class_id"] for annotation in labeled[0]["annotations"]] == [1]


def test_the_data_plug_in_offers_the_operations_as_packless_jobs(staged, tmp_path):
    """``khai-op run`` executes an ``analyze`` Job from its options and staged artifacts: no pack, no checkpoint."""
    artifacts, datasets, proxy, _ = staged
    data = next(plugin for plugin in plugins.active() if plugin.name == "data")
    operations = {ANALYZE, MINE, PSEUDO_LABEL}
    assert operations <= data.operations and operations <= set(plugins.registries().services)
    assert "embed" not in data.operations   # embedding is a model's operation
    _, reference = saved_measurements(artifacts, proxy)
    job = {"contract_version": 1, "operation": "analyze", "model": "", "pack": "", "checkpoint": "", "config": {},
           "output": ".", "options": options(dataset=datasets["proxy"], measurements=reference, model=MODEL)}
    paths = container.JobPaths(tmp_path / "job.json", artifacts.root, tmp_path / "job-outputs")
    result, _ = container.execute(job, paths, ())
    report = json.loads((paths.outputs / result["report"]).read_text())
    assert (result["operation"], report["count"]) == ("analyze", 1)


def test_the_operations_load_no_model_framework_and_no_model_stack():
    completed = subprocess.run(
        [sys.executable, "-c", """
import sys
import khai_data_services.ops.flows
import khai.op.embeddings
assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
assert not any(name == 'khai_pytorch' or name.startswith('khai_pytorch.') for name in sys.modules)
"""],
        capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
