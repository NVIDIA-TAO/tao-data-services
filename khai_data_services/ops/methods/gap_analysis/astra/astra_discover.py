# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Failure types a VLM (Astra) defines itself: ``gap_analysis.astra_discover`` (the steps: ``discover``).

Request (``run``): as ``astra_attribute``'s (``rows``, ``predictions``, ``images``, ``identity``, ``query_types``,
``cache_path``), plus ``taxonomy``: the failure types of an earlier round (the ``taxonomy`` its ledger carries), reused so
the types keep their names; None makes the round define them. Every decision value is a Job param.

The report has the shape ``mine`` and the router read. Each type is a failure group of the task's own failure kind
(``attribute.violation``: the route step routes only the kinds a task declares), named by its type name (``slice``):

* ``support`` = the queries analysed, ``affected_count`` = the type's estimated failures in the whole set,
  ``priority_score`` = its estimated model errors, and ``vlm`` its causes (``decided`` = model plus label errors,
  ``confirmed`` = model errors, ``confirm_rate`` = estimated model errors / estimated failures), so the ledger's
  model-error rate of a type is its estimated model errors over the queries;
* ``sample_ids`` = the failing queries ``mine`` searches from (``discover.mining_queries``);
* ``task_groups`` = the attribute groups its described queries violate, most frequent first: the ledger keeps
  them per round, so a round that generates for the type makes those of them the generator can make;
* ``failures`` lists the types to mine; ``types`` lists every type, those for a person (``gap_action``:
  ``review_labels``, ``check_visibility``) included: the ledger's causes come from ``types``, so a type for a person is
  a cause under ``review`` and never mined or generated for;
* ``set_aside``: the described failures that fit no type (``OTHER``, ``NEW``): no stable identity, never a cause.

The descriptions and the taxonomy are returned under ``DISCOVER_KEY`` for the analyze flow to write beside the report.
"""
import logging
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from khai.core.cv.schema.reports import GAP_REPORT_KIND
from khai.core.cv.validation import content_id
from khai.core.cv.vocab import COMPONENT_VERSION, IdPrefix, Method
from khai.op.documents import SCHEMA_VERSION
from khai.op.registry import register

from khai_data_services.ops.methods.gap_analysis.astra import discover
from khai_data_services.ops.methods.gap_analysis.astra.astra_attribute import (
    FAILURE_KIND,
    failure_records,
    label,
    rate_limited,
)
from khai_data_services.ops.methods.gap_analysis.astra.astra_client import AstraError, AstraRateLimited
from khai_data_services.ops.methods.gap_analysis.base import GapAnalysisMethod

LOG = logging.getLogger(__name__)
DISCOVER_KEY = "discover"   # the report's descriptions and taxonomy; the analyze flow moves them to their own files
RANKING_POLICY = ("astra-discover: VLM-defined failure types ranked by their estimated model errors (estimated failures x "
                  "stratum-weighted share of model errors); ties by described queries, then name")
LIMITATIONS = ["The failure types are a VLM's reading of a sample of the failing queries: they change with the sample, the "
               "model and the prompt; reuse a taxonomy across rounds and check a few examples per type by hand.",
               "Counts are estimates from the described sample, weighted by stratum (dataset / query type).",
               "Only the described queries are typed; a type's other mining queries are those that fail its most frequent "
               "attribute groups, an approximation that overlaps between types.",
               "A cause is the VLM's answer, not confirmed by a person."]


def describe_all(client: discover.DiscoverClient, chosen: Sequence[Mapping[str, Any]], images: Mapping[str, Mapping[str, Any]],
                 image_dir: str, params: Mapping[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """``(described, failed calls)``: one describe call per chosen record. The first call runs alone, so an authentication,
    model or vision problem surfaces before the fan-out; more than ``max(2, 5%)`` failed calls abort the analysis, and so
    does a call still rate-limited after its retries."""
    def one(record: Mapping[str, Any]) -> tuple[Mapping[str, Any], dict[str, Any]]:
        hint = ""
        if params["show_label_hints"]:
            hint = "by the labels, the prediction lacks: " + ", ".join(f"{n}: {v}" for n, v in record["violated"])
        views = [(f"Image {n} ({role}):", os.path.join(image_dir, str(images[image_id]["file_name"])), image_id)
                 for n, ((role, _), image_id) in enumerate(zip(discover.VIEWS, (record["reference"], record["top"])), 1)]
        text = client.ask(discover.describe_prompt(record["key"][2], hint), views, what=f"describe {record['sample_id']}")
        return record, discover.parse_description(text)

    if not chosen:
        return [], 0
    results, failed = [one(chosen[0])], 0
    with ThreadPoolExecutor(max_workers=max(1, params["workers"])) as pool:
        futures = [pool.submit(one, record) for record in chosen[1:]]
        for future in futures:
            try:
                results.append(future.result())
            except AstraRateLimited:
                cancelled = sum(other.cancel() for other in futures)
                LOG.error("The VLM endpoint still rate-limits the discover analysis: %d of %d calls done, %d cancelled",
                          len(results), len(chosen), cancelled)
                raise
            except AstraError:
                failed += 1
    if failed > max(2, 0.05 * len(chosen)):
        raise AstraError(f"{failed}/{len(chosen)} describe calls failed; refusing to build types from partial data")
    described = [{"sample_id": record["sample_id"], "stratum": discover.stratum(record), "caption": record["key"][2],
                  "reference": record["reference"], "top": record["top"], **description} for record, description in results]
    return described, failed


def taxonomy_of(client: discover.DiscoverClient, described: Sequence[Mapping[str, Any]], params: Mapping[str, Any],
                reused: Mapping[str, Any] | None) -> tuple[dict[str, Any], bool]:
    """``(taxonomy, reused)``: ``reused`` itself when given (its ``types`` keep their ids and names), else the types the
    consolidation call defines from the described labels."""
    if reused:
        types = reused.get("types") or []
        if not types or len({t["name"] for t in types}) != len(types):
            raise ValueError("The reused taxonomy must list failure types with distinct names")
        return dict(reused), True
    labels = Counter(d["label"] for d in described)
    examples = {}
    for d in described:
        examples.setdefault(d["label"], d["what_went_wrong"])
    prompt = discover.consolidate_prompt(labels.most_common(params["max_labels_in_consolidate"]), examples, len(described),
                                         params["min_types"], params["max_types"])
    types = discover.parse_taxonomy(client.ask(prompt, long=True, what="consolidate"))
    return {"version": discover.PROMPT_VERSION, "model": params["model"], "described": len(described), "types": types}, False


def assign_all(client: discover.DiscoverClient, described: list[dict[str, Any]], types: Sequence[Mapping[str, Any]],
               allow_new: bool, batch_size: int) -> None:
    """Put every described failure into one type (``type`` added in place)."""
    valid = {t["id"] for t in types} | {discover.OTHER} | ({discover.NEW} if allow_new else set())
    assigned = {}
    for start in range(0, len(described), batch_size):
        batch = described[start:start + batch_size]
        text = client.ask(discover.assign_prompt(types, batch, allow_new), long=True, what=f"assign {start // batch_size + 1}")
        assigned.update(discover.parse_assign(text, valid, {d["sample_id"] for d in batch}))
    for d in described:
        d["type"] = assigned.get(d["sample_id"], discover.OTHER)


def type_group(row: Mapping[str, Any], records: Sequence[Mapping[str, Any]], queries: int, params: Mapping[str, Any]) -> dict[str, Any]:
    """A type as a failure group of the report (see the module docstring)."""
    causes, estimated = row["causes"], row["estimated_failures"]
    group = {"id": content_id(IdPrefix.FAILURE, [FAILURE_KIND, "discover", row["name"]]), "kind": FAILURE_KIND,
             "slice": row["name"], "support": queries, "affected_count": estimated,
             "affected_fraction": estimated / queries if queries else 0.0, "priority_score": row["priority"],
             "sample_ids": discover.mining_queries(row, records, params),
             "task_groups": list(row["task_groups"]),   # the attribute groups its queries violate, most frequent first
             "vlm": {"decided": causes["model_error"] + causes["label_error"], "confirmed": causes["model_error"],
                     "confirm_rate": row["priority"] / estimated if estimated else 0.0},
             "discover": {key: row[key] for key in ("id", "definition", "count", "share", "share_unweighted", "causes", "factors",
                                                    "task_groups", "strata", "labels", "examples", "action")}}
    if row["action"] != "mine":
        group["gap_action"] = row["action"]
    return group


@register(Method.ASTRA_DISCOVER)
class AstraDiscover(GapAnalysisMethod):
    """Failure types a VLM (Astra) defines from a described sample of the failing queries."""

    version = COMPONENT_VERSION

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The gap report of ``request`` (see the module docstring). Raises ``ValueError`` when no query can be matched to
        an image with attributes or none fails, ``AstraError`` when the VLM cannot be reached or answers unusably, and a
        retryable ``ProviderError`` ``vlm_rate_limited`` when the endpoint still rate-limits it after the retries."""
        params, rows = self.params, list(request["rows"])
        predictions = list(request.get("predictions") or [None] * len(rows))
        if len(predictions) != len(rows) or not rows:
            raise ValueError("Gap analysis needs one prediction per row")
        stats = failure_records(rows, predictions, request.get("query_types") or ())
        records = stats["records"]
        if not records:
            raise ValueError("No predicted query could be matched to an image with attributes")
        if not any(r["failed"] for r in records):
            raise ValueError("No query fails: there is nothing to describe")
        client = discover.DiscoverClient(params, request.get("cache_path"))
        describable = [r for r in records if r["reference"] in stats["images"]]   # both images must be on hand to describe
        chosen = discover.sample_failures(describable, params["samples"], params["seed"])
        try:
            described, failed = describe_all(client, chosen, stats["images"], str(request["images"]), params)
            taxonomy, reused = taxonomy_of(client, described, params, request.get("taxonomy"))
            assign_all(client, described, taxonomy["types"], reused, params["assign_batch"])
        except AstraRateLimited as error:
            raise rate_limited(error, params) from None
        names = {t["id"]: t for t in taxonomy["types"]}
        names[discover.OTHER] = {"id": discover.OTHER, "name": "Other", "definition": "fits none of the types"}
        names[discover.NEW] = {"id": discover.NEW, "name": "New (not in the reused taxonomy)",
                               "definition": "fits none of the reused types"}
        rows_ = discover.aggregate(described, records, names, params)
        queries, kept = len(records), [r for r in rows_ if r["id"] not in (discover.OTHER, discover.NEW)]
        types = [type_group(row, records, queries, params) for row in kept]
        failures = [group for group in types if "gap_action" not in group]
        for rank, group in enumerate(types, 1):
            group["type_rank"] = rank
        for rank, group in enumerate(failures, 1):
            group["rank"] = rank
        set_aside = [{"id": r["id"], "name": r["name"], "count": r["count"], "estimated_failures": r["estimated_failures"],
                      "causes": r["causes"], "action": r["action"]} for r in rows_ if r["id"] in (discover.OTHER, discover.NEW)]
        typed = {d["sample_id"]: names[d["type"]]["name"] for d in described}
        samples = [{"sample_id": r["sample_id"], "hardness": r["hardness"], "bad": r["failed"],
                    "failures": [FAILURE_KIND] if r["failed"] else [], "evidence": {"violated": [label(g) for g in r["violated"]]},
                    "slices": {"attribute": sorted({label(g) for g in r["requested"]}),
                               **({"discover": [typed[r["sample_id"]]]} if r["sample_id"] in typed else {})}} for r in records]
        identity = request["identity"]
        return {"schema_version": SCHEMA_VERSION, "kind": GAP_REPORT_KIND, **identity,
                "analyzer": f"{type(self).__module__}:{type(self).__qualname__}", "analyzer_version": self.version,
                "options": dict(params), "sample_count": len(samples), "bad_sample_count": sum(s["bad"] for s in samples),
                "samples": samples, "failures": failures, "types": types, "set_aside": set_aside,
                "ranking_policy": RANKING_POLICY,
                DISCOVER_KEY: {"taxonomy": taxonomy, "descriptions": described},
                "summary": {"queries": queries, "failed_queries": sum(r["failed"] for r in records),
                            "skipped": dict(stats["skipped"]), "described": len(described), "failed_describe_calls": failed,
                            "unparsed_descriptions": sum(not d["parsed"] for d in described), "types": len(types),
                            "types_to_mine": len(failures), "taxonomy_reused": reused,
                            "vlm": {"model": params["model"], "calls_made": client.calls_made, "cache_hits": client.cache_hits}},
                "limitations": LIMITATIONS}
