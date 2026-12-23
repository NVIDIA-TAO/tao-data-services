# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``select``: the model-free half of hybrid mining.

A model stack's ``score`` writes the mining scores (``khai.op.mining``: the scored pool samples, the
failure queries and their embeddings); ``select`` reads them, runs the Job's ``hybrid_mining`` method on
them and records the selection: the matches, their evidence, the audit summary and the chosen pool rows,
unchanged. No model is loaded and none of the model stack's code is imported.

``select_service`` is the ``select`` operation (a service: the Job's ``options`` and artifacts):

| options          | meaning                                                                         |
|------------------|---------------------------------------------------------------------------------|
| ``scores``       | ``{document, candidates, queries}``: references to the three score files        |
| ``pool``         | the mining-pool snapshot the scores were computed on                            |
| ``methods``      | the Job's resolved mining method (``options.methods.mining``: ``hybrid_mining``) |
| ``policy``       | optional overrides naming the method's params                                   |

It answers ``{count, sample_ids, pool, training_manifest, selection}``: the chosen pool rows as a training
manifest and the selection record. ``flows.mine`` is the same operation for a Job whose mining method is
``hybrid_mining``.

``ScoredSelector`` is the same selection as a Job component (``select.annotated.mining-scores``), which a
step graph names: the data gear's ``mine`` layout sends it the gap report the scores were computed for, the
pool, the held-out datasets, the iteration's ``policy``, the ids trained on (one list per round) and the
``scores`` references. It refuses scores computed for other failure queries or without those exclusions, and
answers a khai ``Selection`` whose ``provenance`` names the selection record.
"""
import tempfile
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.api import ComponentDescriptor
from khai.core.cv.api import OutputFile
from khai.core.cv.api import json_schema
from khai.core.cv.api import COMPONENT_VERSION, ArtifactSchema, Role
from khai.op.api import write_jsonl
from khai.op.api import Snapshot, dataset_index, get_format, require_disjoint
from khai.op.api import SCHEMA_VERSION
from khai.op.api import MiningBatch, ScoreFiles, read_scores
from khai.op.api import current as current_progress
from khai.op.api import MethodChoice, Resolved

from khai_data_services.contracts import ENHANCER, MiningResult, selector_schemas
from khai_data_services.ops.methods.mining.hybrid import HybridMining
from khai_data_services.ops.methods.mining.params import HybridMiningParams
from khai_data_services.ops.modules import Module

__all__ = ["SCORED_SELECTOR", "ScoredSelector", "SelectionRequest", "scored_schemas", "select", "select_service",
           "training_manifest"]

Row = Mapping[str, Any]
SCORE_FILES = ("document", "candidates", "queries")   # the references ``options.scores`` holds
SCORED_SELECTOR = "select.annotated.mining-scores"
HYBRID_MINING = "hybrid_mining"   # the one mining method that selects from mining scores


@dataclass(frozen=True)
class SelectionRequest:
    """One selection round: the scores read from the model stack, every pool row by sample id (scored or
    not) and the Job's mining method with its policy overrides applied.
    """

    scores: MiningBatch
    pool: Mapping[str, Row]
    choice: MethodChoice


def select(request: SelectionRequest, check: Callable[[], None]) -> dict[str, Any]:
    """The selection of ``request``: ``{schema_version, matches, summary, evidence, embedding_space,
    query_sample_ids, excluded_sample_ids, rows}``. ``summary`` counts the whole pool (``input_pool``) and
    what the scorer screened out of it (``excluded``); ``rows`` are the matches' pool rows, unchanged.
    ``ValueError`` when the Job's method is not ``hybrid_mining`` or the scores name a sample outside the pool.
    """
    scores, pool = request.scores, request.pool
    if request.choice.name != HYBRID_MINING:
        raise ValueError(f"select reads mining scores with {HYBRID_MINING}; "
                         f"the Job's mining method is {request.choice.name}")
    if any(sample.identity.sample_id not in pool for sample in scores.candidates):
        raise ValueError("Mining scores name samples outside the mining pool")
    policy = HybridMiningParams.parse(request.choice.params)
    result = HybridMining(policy.model_dump(mode="json")).select(scores, check)
    summary = {**result.summary, "input_pool": len(pool), "excluded": len(pool) - len(scores.candidates)}
    selection = MiningResult(matches=result.matches, evidence=result.evidence, summary=summary)
    return {
        **selection.model_dump(mode="json"),
        "embedding_space": scores.embedding_space,
        "query_sample_ids": sorted(sample.identity.sample_id for sample in scores.queries),
        "excluded_sample_ids": sorted(scores.exclusions.sample_ids),
        "rows": [pool[match.sample_id] for match in result.matches],
    }


def _choice(resolved: Resolved, policy: Any) -> MethodChoice:
    """The Job's mining method (``resolved``) with ``policy`` on top; ``ValueError`` when the policy names
    anything but the method's params.
    """
    choice = resolved.method(Module.MINING)
    if not isinstance(policy, dict) or set(policy) - set(choice.params):
        raise ValueError(f"select policy overrides must name {choice.name} parameters")
    return choice.with_params(policy)


def training_manifest(rows: Sequence[Row], artifacts: Any) -> dict[str, Any]:
    """``rows`` stored as a training manifest (JSON lines); its reference."""
    with tempfile.TemporaryDirectory() as scratch:
        training = Path(scratch) / OutputFile.TRAINING_ROWS.value
        write_jsonl(training, rows)
        return artifacts.put_file(training, ArtifactSchema.TRAINING_SAMPLES)


def _score_files(options: Mapping[str, Any], artifacts: Any) -> ScoreFiles:
    """The staged files ``options.scores`` references; ``ValueError`` unless it names exactly the three of them."""
    references = options.get("scores")
    if not isinstance(references, Mapping) or set(references) != set(SCORE_FILES):
        raise ValueError(f"select requires options.scores with the references {', '.join(SCORE_FILES)}")
    return ScoreFiles(*(artifacts.path(references[name]) for name in SCORE_FILES))


def select_service(options: Mapping[str, Any], artifacts: Any) -> dict[str, Any]:
    """``select``: the selection of the ``pool`` snapshot from the ``scores`` files (see the module table)."""
    if "pool" not in options:
        raise ValueError("select requires options.pool (the mining-pool snapshot the scores were computed on)")
    scores = read_scores(_score_files(options, artifacts))
    pool = dataset_index(artifacts, options["pool"], Role.MINING_POOL)[1]
    choice = _choice(Resolved(options), options.get("policy", {}))
    selection = select(SelectionRequest(scores, pool, choice), current_progress().check)
    rows = selection.pop("rows")
    ids = [match["sample_id"] for match in selection["matches"]]
    record = {**selection, "policy": options.get("policy", {})}
    return {"schema_version": SCHEMA_VERSION, "count": len(ids), "sample_ids": ids, "pool": options["pool"],
            "training_manifest": training_manifest(rows, artifacts),
            "selection": artifacts.put_json(record, ArtifactSchema.JSON)}


def scored_schemas() -> tuple[dict[str, Any], dict[str, Any]]:
    """``(request, result)`` JSON Schemas of ``ScoredSelector``: the neighbour selector's request without the
    routing and the proxy, with the ``hybrid_mining`` ``policy`` and the ``scores`` references; a khai
    ``Selection`` out.
    """
    enhancer, selection = selector_schemas()
    shared = {name: enhancer["properties"][name] for name in ("schema_version", "report", "pool", "heldout", "exclude")}
    scores = {"type": "object", "additionalProperties": False, "required": list(SCORE_FILES),
              "properties": {name: deepcopy(shared["pool"]) for name in SCORE_FILES}}
    properties = {**shared, "policy": json_schema(HybridMiningParams), "scores": scores}
    request = {"type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}
    return request, selection


def _require_pool(pool: Snapshot, request: Mapping[str, Any], artifacts: Any) -> None:
    """``ValueError`` unless the report's task is one the pool's format serves and the pool shares no sample
    or image with a held-out dataset.
    """
    if request["report"]["task_profile"] not in get_format(pool[0]["format"]).task_profiles:
        raise ValueError("The gap report's task is not one the mining pool's format serves")
    for heldout in request["heldout"]:
        data = dataset_index(artifacts, heldout)
        require_disjoint(pool, data, roles=(Role.MINING_POOL, data[0].get("role")))


def _require_seeds(scores: MiningBatch, request: Mapping[str, Any], pool: Mapping[str, Row]) -> None:
    """``ValueError`` unless the scores were computed for the report's failing samples and without every
    sample already trained on (``exclude``: one list of pool ids per round).
    """
    failing = {key for failure in request["report"]["failures"] for key in failure["sample_ids"]}
    if failing != {sample.identity.sample_id for sample in scores.queries}:
        raise ValueError("Mining scores were computed for other failure queries than the gap report's")
    trained = {key for previous in request["exclude"] for key in previous}
    if trained - set(pool):
        raise ValueError("Reuse ledger references another mining pool")
    if trained - set(scores.exclusions.sample_ids):
        raise ValueError("Mining scores were computed without excluding every sample already trained on")


class ScoredSelector:
    """The scored-selector component: unused annotated pool rows chosen from the mining scores a model
    stack's ``score`` Job saved (see the module).
    """

    descriptor = ComponentDescriptor(
        id=SCORED_SELECTOR, version=COMPONENT_VERSION, kind=ENHANCER,
        description="Select unchanged annotated pool rows from the mining scores a model's score Job saved; "
                    "exclude previously trained rows.")

    def invoke_with_context(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Check the pool, the report and the reuse ledger against the scores, select with the Job's mining
        method (``request.policy`` on top) and return the selection, its training manifest and its
        provenance. ``ValueError`` on any mismatch.
        """
        artifacts = context.artifacts
        scores = read_scores(_score_files(request, artifacts))
        pool = dataset_index(artifacts, request["pool"], Role.MINING_POOL)
        _require_pool(pool, request, artifacts)
        _require_seeds(scores, request, pool[1])
        choice = _choice(context.resolved, request["policy"])
        selection = select(SelectionRequest(scores, pool[1], choice), current_progress().check)
        rows = selection.pop("rows")
        ids = [match["sample_id"] for match in selection["matches"]]
        record = artifacts.put_json({**selection, "policy": request["policy"]}, ArtifactSchema.JSON)
        provenance = {"policy": request["policy"], "method": {"name": choice.name, "params": dict(choice.params)},
                      "query_sample_ids": selection["query_sample_ids"],
                      "excluded_sample_ids": selection["excluded_sample_ids"], "selection": record}
        return {"schema_version": SCHEMA_VERSION, "count": len(ids), "sample_ids": ids, "pool": request["pool"],
                "training_manifest": training_manifest(rows, artifacts), "provenance": provenance}
