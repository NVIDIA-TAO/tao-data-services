# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``MineOp``: the data stack's Job component for ``mine`` — annotated-pool mining through the bound pack's
data enhancer. The shared operation machinery (``ModelOperation`` and friends) lives in ``khai.op.jobs``.
"""

import json
from collections.abc import Mapping
from typing import Any

from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.vocab import ArtifactSchema, ComponentKind, Operation, Role
from khai.op.documents import SCHEMA_VERSION
from khai.op.components.data import read_jsonl
from khai.op.datasets import dataset_rows, require_disjoint
from khai.op.jobs.binding import OperationIO
from khai.op.jobs.operations import Coverage, Invocation, ModelOperation

def routed_seeds(routing: Mapping[str, Any], component_id: str) -> tuple[str, ...]:
    """The proxy samples the route step sent to ``component_id`` (its decisions' ``query_sample_ids``, in order,
    each once)."""
    seeds = {}
    for decision in routing["decisions"]:
        if (decision.get("component") or {}).get("component_id") == component_id:
            seeds.update(dict.fromkeys(decision["query_sample_ids"]))
    return tuple(seeds)


class MineOp(ModelOperation):
    """Mine the pool with the bound model's own data enhancer using the Job's resolved mining method, e.g.
    ``hybrid_mining``: from the round's analysis when the request names it (the analyze step's ``report``, the
    ``routing`` whose decisions seed this mine, the analyzed evaluation's proxy ``embeddings``), else the native flow
    analyzes the proxy with the checkpoint and seeds from its failing samples.
    """

    operation, kind = Operation.MINE, ComponentKind.ENHANCER

    def execute(self, call: Invocation) -> dict[str, Any]:
        """Mine the request's ``pool`` from the failures on its ``proxy``, skipping the ``exclude`` ids: the selection
        (``khai.core.cv.schema.Selection``: the unchanged pool rows as its training manifest) and the provenance.
        Raises ValueError when the proxy, pool and held-out snapshots overlap or ``exclude`` names another pool.
        """
        request, artifacts = call.request, call.artifacts
        proxy = dataset_rows(artifacts, request["proxy"], Role.PROXY)
        pool = dataset_rows(artifacts, request["pool"], Role.MINING_POOL)
        require_disjoint(proxy, pool, roles=(Role.PROXY, Role.MINING_POOL))
        for heldout in request.get("heldout", ()):
            data = dataset_rows(artifacts, heldout)
            require_disjoint(pool, data, roles=(Role.MINING_POOL, data[0].get("role")))
            require_disjoint(proxy, data, roles=(Role.PROXY, data[0].get("role")))
        excluded = sorted({key for previous in request.get("exclude", ()) for key in previous})
        if set(excluded) - set(pool[1]):
            raise ValueError("Excluded samples reference another mining pool")
        report = artifacts.path(request["report"]) if request.get("report") else None  # the round's gap report
        seeds = routed_seeds(request["routing"], self.descriptor.id) if request.get("routing") else None
        embeddings = artifacts.path(request["embeddings"]) if request.get("embeddings") else None
        self.run_native(self.binding, OperationIO(call.workspace, call.output, call.checkpoint,
                                    dataset=self._materialize(call, "proxy", Role.PROXY),
                                    mining=self._materialize(call, "pool", Role.MINING_POOL),
                                    exclude=tuple(excluded), resolved=call.context.resolved, report=report,
                                    seeds=seeds, embeddings=embeddings))
        selection = json.loads((call.output / OutputFile.SELECTION.value).read_text())
        task = self.binding.spec.task.task
        ids = [task.sample_id(row) for row in read_jsonl(call.output / OutputFile.SELECTED.value)]
        if len(ids) != len(set(ids)) or set(ids) - set(pool[1]) or set(ids) & set(excluded):
            raise ValueError("Mining selected samples outside the unused pool")
        training = call.workspace / OutputFile.TRAINING_ROWS.value
        training.write_text("".join(json.dumps(pool[1][key], allow_nan=False) + "\n" for key in ids))
        provenance = {**self.provenance(call, Coverage(request["proxy"], Role.PROXY, len(proxy[1]))),
                      "method": selection.get("summary", {}).get("algorithm"), "policy": selection["policy"],
                      "embedding_space": selection["embedding_space"], "query_sample_ids": selection["query_sample_ids"],
                      "excluded_sample_ids": excluded,
                      "selection": artifacts.put_json(selection, ArtifactSchema.JSON),
                      "report": artifacts.put_file(call.output / OutputFile.GAP_REPORT.value, ArtifactSchema.JSON)}
        return {"schema_version": SCHEMA_VERSION, "count": len(ids), "sample_ids": ids, "pool": request["pool"],
                "training_manifest": artifacts.put_file(training, ArtifactSchema.TRAINING_SAMPLES),
                "provenance": provenance}
