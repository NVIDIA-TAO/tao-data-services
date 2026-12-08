# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The neighbour-selector component the runner registers: it checks the routing, the snapshots and the reuse ledger,
then mines with the Job's mining method (``options.methods.mining``: the host resolved its params from its defaults
and the routed configuration; ``_data.methods.mining``) and records the training manifest.
"""
import json

from khai.op.documents import SCHEMA_VERSION
from khai.core.cv.validation import digest
from khai.core.cv.schema import ComponentDescriptor
from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.vocab import COMPONENT_VERSION, ArtifactSchema, ComponentId, ComponentKind, Disposition, Module, Role, RoutingStatus
from khai.op.datasets import dataset_rows, get_format, load_embeddings, require_disjoint
from khai_data_services.ops.methods.mining import embedding, neighbors
from khai_data_services.ops.tasks.embedding.retrieval.pas.native import applies as is_pas


class AnnotatedNeighborSelector:
    """The neighbour-selector component: unused annotated pool rows nearest to the routed failures' proxy samples."""

    def __init__(self, task_profiles):
        # The descriptor is part of every DEFT plan's identity, so its profiles
        # come from the caller's explicit model set, never from import side effects.
        self.descriptor = ComponentDescriptor(
            id=ComponentId.NEIGHBOR_SELECTOR, version=COMPONENT_VERSION, kind=ComponentKind.ENHANCER,
            task_profiles=tuple(sorted(set(task_profiles))),
            description="Select unchanged annotated pool rows by pinned embedding cosine similarity; exclude previously trained rows.")

    def invoke_with_context(self, request, context):
        """Check the routing, the snapshots and the reuse ledger, mine the unused pool rows with the Job's mining method
        and return the selection, its training manifest and its provenance. Raises ValueError on any mismatch.
        """
        artifacts = context.artifacts
        report, routing, config = request["report"], request["routing"], request["configuration"]
        proxy = dataset_rows(artifacts, request["proxy"], Role.PROXY)
        pool = dataset_rows(artifacts, request["pool"], Role.MINING_POOL)
        require_disjoint(proxy, pool, roles=(Role.PROXY, Role.MINING_POOL))
        if any(is_pas(list(rows.values())[:1]) for rows in (proxy[1], pool[1])):
            raise ValueError("PAS DEFT needs checkpoint-bound validation image/text and training caption embeddings. "
                             "Use the bound SigLIP2 mine operation or run "
                             "python -m khai_data_services.ops.tasks.embedding.retrieval.pas.replay.")
        for heldout in request["heldout"]:
            data = dataset_rows(artifacts, heldout)
            if data[0]["role"] not in {Role.PROXY, Role.BENCHMARK}:
                raise ValueError("Held-out references require validation or benchmark role")
            require_disjoint(pool, data, roles=(Role.MINING_POOL, data[0].get("role")))
            require_disjoint(proxy, data, roles=(Role.PROXY, data[0].get("role")))
        if report["context"]["dataset"] != proxy[0]["files"][proxy[0]["manifest"]]:
            raise ValueError("Failure evidence is from a different proxy snapshot")
        profiles = get_format(pool[0]["format"]).task_profiles
        if (report["task_profile"] not in profiles or routing["task_profile"] != report["task_profile"] or
                routing["report_digest"] != digest(report)):
            raise ValueError("Routing/report/dataset identity mismatch")
        if routing["status"] == RoutingStatus.NEEDS_REVIEW:
            raise ValueError("Unmapped failures require review before selection")
        failures = {f["id"]: f for f in report["failures"]}
        if len(failures) != len(report["failures"]) or len(routing["decisions"]) != len(failures):
            raise ValueError("Routing must cover each failure exactly")
        seen, query_ids = set(), set()
        for decision in routing["decisions"]:
            failure = failures.get(decision["failure_id"])
            if not failure or decision["failure_id"] in seen:
                raise ValueError("Routing has duplicate or unknown failures")
            seen.add(decision["failure_id"])
            expected = {"component_id": ComponentId.NEIGHBOR_SELECTOR, "version": COMPONENT_VERSION, "configuration": config}
            if (decision["disposition"] != Disposition.PROPOSE or decision["component"] != expected or
                    decision["query_sample_ids"] != failure["sample_ids"] or
                    decision["selectors"] != failure.get("selectors", {})):
                raise ValueError("Selection must match the proposed component, policy and evidence")
            query_ids.update(decision["query_sample_ids"])
        if query_ids - set(proxy[1]):
            raise ValueError("Failure queries are absent from the proxy dataset")
        excluded = {key for previous in request["exclude"] for key in previous}
        if excluded - set(pool[1]):
            raise ValueError("Reuse ledger references another mining pool")
        available = {key: row for key, row in pool[1].items() if key not in excluded}

        def vectors(bundle, rows):
            """Unit embeddings of ``rows`` in the routed ``embedding_space`` (file-backed ones loaded)."""
            return {key: embedding(row, config["embedding_space"]) for key, row in load_embeddings(artifacts, bundle, rows).items()}
        choice = context.resolved.method(Module.MINING)
        matches = neighbors(choice, vectors(proxy[0], {key: proxy[1][key] for key in query_ids}), vectors(pool[0], available))
        ids = [row["sample_id"] for row in matches]
        training = context.workspace / OutputFile.TRAINING_ROWS.value
        training.write_text("".join(json.dumps(pool[1][key], allow_nan=False) + "\n" for key in ids))
        return {"schema_version": SCHEMA_VERSION, "count": len(ids), "sample_ids": ids, "pool": request["pool"],
                "training_manifest": artifacts.put_file(training, ArtifactSchema.TRAINING_SAMPLES),
                "provenance": {"policy": config, "method": {"name": choice.name, "params": dict(choice.params)},
                               "query_sample_ids": sorted(query_ids), "matches": matches,
                               "report_digest": digest(report), "excluded_sample_ids": sorted(excluded),
                               "limitation": "Embedding similarity selects candidates; it does not establish model hardness or improvement."}}
