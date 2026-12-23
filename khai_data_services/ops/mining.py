# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The neighbour-selector component the runner registers: it checks the routing, the snapshots and the reuse ledger,
then mines with the Job's mining method (``options.methods.mining``: the host resolved its params from its defaults
and the routed configuration; ``_data.methods.mining``) and records the training manifest.
"""
import json

import numpy as np
from khai.core.cv.api import ComponentDescriptor
from khai.core.cv.api import OutputFile
from khai.core.cv.api import digest
from khai.core.cv.api import COMPONENT_VERSION, ArtifactSchema, Role
from khai.op.api import dataset_rows, get_format, load_embeddings, require_disjoint
from khai.op.api import SCHEMA_VERSION

from khai_data_services.contracts import ENHANCER, Disposition, RoutingStatus
from khai_data_services.ops.methods.mining import embedding, neighbors
from khai_data_services.ops.modules import Module
from khai_data_services.ops.tasks import deterministic_v2 as task_deterministic_v2
from khai_data_services.ops.tasks.embedding.retrieval.pas.native import applies as is_pas


def routed_seeds(routing, component_id):
    """The proxy samples the route step sent to ``component_id`` (its decisions' ``query_sample_ids``, in order,
    each once)."""
    seeds = {}
    for decision in routing["decisions"]:
        if (decision.get("component") or {}).get("component_id") == component_id:
            seeds.update(dict.fromkeys(decision["query_sample_ids"]))
    return tuple(seeds)


class AnnotatedNeighborSelector:
    """The neighbour-selector component: unused annotated pool rows nearest to the routed failures' proxy samples."""

    def __init__(self, task_profiles):
        # The descriptor is part of every DEFT plan's identity, so its profiles
        # come from the caller's explicit model set, never from import side effects.
        self.descriptor = ComponentDescriptor(
            id="select.annotated.embedding-neighbors", version=COMPONENT_VERSION, kind=ENHANCER,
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
                             "Route the round to select.annotated.deterministic-v2 or run "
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
            expected = {"component_id": "select.annotated.embedding-neighbors", "version": COMPONENT_VERSION, "configuration": config}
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
        matches = neighbors(choice, vectors(proxy[0], {key: proxy[1][key] for key in query_ids}),
                            vectors(pool[0], available))
        ids = [row["sample_id"] for row in matches]
        training = context.workspace / OutputFile.TRAINING_ROWS.value
        training.write_text("".join(json.dumps(pool[1][key], allow_nan=False) + "\n" for key in ids))
        return {"schema_version": SCHEMA_VERSION, "count": len(ids), "sample_ids": ids, "pool": request["pool"],
                "training_manifest": artifacts.put_file(training, ArtifactSchema.TRAINING_SAMPLES),
                "provenance": {"policy": config, "method": {"name": choice.name, "params": dict(choice.params)},
                               "query_sample_ids": sorted(query_ids), "matches": matches,
                               "report_digest": digest(report), "excluded_sample_ids": sorted(excluded),
                               "limitation": "Embedding similarity selects candidates; it does not establish model hardness or improvement."}}


DETERMINISTIC_V2_SELECTOR = "select.annotated.deterministic-v2"


class DeterministicV2Selector:
    """The ``deterministic_v2`` selector: positive and contrast pool pairs for the gap report's attribute
    confusions, from the round's analysis and the pool captions' embeddings (the model's ``embed`` Job's, a
    ``text_field`` view); no model, no VLM, embeddings by file (``khai.op.embeddings``).
    """

    def __init__(self, task_profiles):
        # The descriptor is part of every DEFT plan's identity, so its profiles
        # come from the caller's explicit model set, never from import side effects.
        self.descriptor = ComponentDescriptor(
            id=DETERMINISTIC_V2_SELECTOR, version=COMPONENT_VERSION, kind=ENHANCER,
            task_profiles=tuple(sorted(set(task_profiles))),
            description="Select PAS pool pairs for the analyzed gap report's attribute confusions, "
                        "nearest to the gap captions in the checkpoint's own embedding space.")

    def invoke_with_context(self, request, context):
        """Check the routing, the snapshots, the reuse ledger and the embedding inputs, mine the unused pool
        rows with ``mining.deterministic_v2`` and return the selection, its training manifest and its provenance.
        Raises ValueError on any mismatch.
        """
        artifacts = context.artifacts
        report, routing, config = request["report"], request["routing"], request["configuration"]
        proxy = dataset_rows(artifacts, request["proxy"], Role.PROXY)
        pool = dataset_rows(artifacts, request["pool"], Role.MINING_POOL)
        require_disjoint(proxy, pool, roles=(Role.PROXY, Role.MINING_POOL))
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
        excluded = {key for previous in request["exclude"] for key in previous}
        if excluded - set(pool[1]):
            raise ValueError("Reuse ledger references another mining pool")

        gap_ref = (report.get("provenance") or {}).get("report")
        if gap_ref is None:
            raise ValueError("deterministic_v2 mining reads the analyze step's saved gap report "
                             "(provenance.report), which this report lacks")
        gap_report = artifacts.read_json(gap_ref)
        seeds = routed_seeds(routing, DETERMINISTIC_V2_SELECTOR)
        if seeds and set(seeds) - set(proxy[1]):
            raise ValueError("Routed seeds are absent from the proxy dataset")

        rows = list(proxy[1].values())
        proxy_vectors = None
        if request.get("embeddings") is not None:
            vectors = np.load(artifacts.path(request["embeddings"]), allow_pickle=False)
            if len(vectors) != len(rows):
                raise ValueError(f"The proxy embeddings hold {len(vectors)} vectors for {len(rows)} rows")
            proxy_vectors = {row["sample_id"]: vector for row, vector in zip(rows, vectors)}
        pool_vectors = np.load(artifacts.path(request["pool_embeddings"]), allow_pickle=False)
        pool_ids = artifacts.read_json(request["pool_sample_ids"])
        if len(pool_ids) != len(pool[1]) or set(pool_ids) != set(pool[1]) or len(pool_ids) != len(pool_vectors):
            raise ValueError("The pool embeddings do not cover the mining pool")
        vectors = dict(zip(pool_ids, pool_vectors))
        caption_vectors = {row["caption"]: vectors[row["sample_id"]] for row in pool[1].values()}

        def encode(text_rows, root):
            """The pool captions' vectors the model's ``embed`` Job saved, by text."""
            return {row["sample_id"]: caption_vectors[row["text"]] for row in text_rows}

        choice = context.resolved.method(Module.MINING)
        if choice.name != "deterministic_v2":
            raise ValueError(f"{DETERMINISTIC_V2_SELECTOR} mines with deterministic_v2, not {choice.name}")
        module = task_deterministic_v2(report["task_profile"], rows)
        mine_request = {"proxy": rows, "pool": list(pool[1].values()), "proxy_images": None, "pool_images": None,
                        "encode": encode, "exclude": sorted(excluded), "gap_report": gap_report,
                        "proxy_vectors": proxy_vectors, "gap_params": gap_report["options"],
                        "vocab_dir": choice.params.get("vocab_dir"),
                        "identity": {"model": request.get("model"), "task_profile": report["task_profile"],
                                     "protocol": report["context"]["protocol"]}}
        _, selection = module.select(mine_request, dict(choice.params))
        ids = [row["sample_id"] for row in selection["rows"]]
        training = context.workspace / OutputFile.TRAINING_ROWS.value
        training.write_text("".join(json.dumps(pool[1][key], allow_nan=False) + "\n" for key in ids))
        return {"schema_version": SCHEMA_VERSION, "count": len(ids), "sample_ids": ids, "pool": request["pool"],
                "training_manifest": artifacts.put_file(training, ArtifactSchema.TRAINING_SAMPLES),
                "provenance": {"policy": config, "method": {"name": choice.name, "params": dict(choice.params)},
                               "query_sample_ids": selection["query_sample_ids"],
                               "matches": selection["matches"], "deft_links": selection["deft_links"],
                               "summary": selection["summary"], "seeds": list(seeds),
                               "report_digest": digest(report), "excluded_sample_ids": sorted(excluded),
                               "limitation": "Metadata-confusion mining selects candidates; it does not establish "
                                             "model hardness or improvement."}}
