# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The data stack's native flows: ``analyze``, ``embed``, ``mine`` and ``pseudo_label`` on a bound pack
(``khai.op.plugins``' dispatch table points at them). ``MINE_POLICY`` is the job
mining-policy fields a ``mine`` job needs.
"""

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from khai.core.cv.schema import SelectionPolicy
from khai.core.cv.validation import atomic_json
from khai.core.cv.vocab import Method, Module
from khai.op import registry
from khai_data_services.ops import routing
from khai_data_services.ops.methods.gap_analysis.astra import pas_trace, relay_trace, router
from khai_data_services.ops.methods.gap_analysis.astra.astra_attribute import VERDICTS_DETAILED_KEY
from khai_data_services.ops.methods.gap_analysis.astra.astra_discover import DISCOVER_KEY
from khai_data_services.ops.methods.gap_analysis.deterministic import groups as deterministic_groups
from khai_data_services.ops.components.data_enhancer import MiningRequest, RowSet
from khai.op.components.data import read_rows, write_jsonl
from khai_data_services.ops.components.gap_analyzer import Evidence
from khai.op.flows import (EMBEDDINGS, GAP_REPORT, LABELED, MEASUREMENTS, SAMPLE_IDS,
                                SELECTED, SELECTION, require)

__all__ = ["MINE_POLICY", "analyze", "embed", "mine", "pseudo_label"]


class ModelPack(Protocol):
    """The pack a data-stack flow runs on: type only (the flows touch ``resolved`` and ``data_enhancer``;
    the concrete class is the model stack's ``ModelPack``)."""

    resolved: Any
    data_enhancer: Any



Job = Mapping[str, Any]
Flow = Callable[[ModelPack, Job, Path], dict[str, Any]]

# The mining policy fields a ``mine`` job needs (its embedding space defaults to the model's own); they override the
# job's mining method params (``options.methods.mining``).
# The mining policy fields a ``mine`` job needs (its embedding space defaults to the model's own); they override the
# job's mining method params (``options.methods.mining``).
MINE_POLICY = tuple(name for name in SelectionPolicy.model_fields if name != "embedding_space")
ASTRA_VERDICTS = "astra_verdicts.jsonl"   # the VLM verdict cache of an ``astra_attribute`` analysis (output folder)
ASTRA_VERDICTS_DETAILED = "astra_verdicts_detailed.jsonl"   # one line per VLM-checked claim, with its reason (output folder)
DISCOVER_CACHE = "discover_cache.jsonl"   # the VLM reply cache of an ``astra_discover`` analysis (output folder)
DISCOVER_DESCRIPTIONS = "descriptions.jsonl"   # one line per described failure, with its type (output folder)
DISCOVER_TAXONOMY = "taxonomy.json"   # the failure types the round used (output folder; also in the ledger)


def _astra_report(pack: ModelPack, job: Job, choice: Any, rows: list[dict[str, Any]], measurements: list[dict[str, Any]],
                  output: Path | None) -> dict[str, Any]:
    """The gap report of ``gap_analysis.astra_attribute``: attribute-group failures verified by a VLM.

    The dataset's rows are the khai manifest rows; ``options.gap_options.vocab_dir`` names its vocabulary
    (``attribute_vocab.json``, ``accessory_vocab.json``). Each query's ranking is the evaluator's own: the measurements'
    ``top_ids`` / ``gt_ids`` (task scoring option ``trace_depth`` >= 1), so no file is needed. For PAS eval pairs scored
    elsewhere, ``gap_options.trace`` may name the evaluation's ``pas_per_query.json`` instead. ``query_types`` and
    ``seed_cache`` are optional. The task analyzer names the report (model, task profile, protocol); the VLM verdicts are
    cached in ``output`` so a rerun is free.
    """
    gap_options = pack.gap_analyzer.options(job.get("options", {}).get("gap_options"))   # the binding's, then the Job's
    if not gap_options.get("vocab_dir"):
        raise ValueError("gap_analysis.astra_attribute needs options.gap_options.vocab_dir")
    rows = pas_trace.pas_rows(rows, pas_trace.Vocabulary(gap_options["vocab_dir"]))
    if gap_options.get("trace"):
        predictions = pas_trace.trace_predictions(rows, pas_trace.load_trace(gap_options["trace"]))
    else:
        predictions = pas_trace.measurement_predictions(measurements)
    analyzer = pack.gap_analyzer
    request = {"rows": rows, "predictions": predictions,
               "images": job["dataset"]["images"], "query_types": gap_options.get("query_types", ()),
               "round": gap_options.get("round", 1), "seed_cache": gap_options.get("seed_cache"),
               "cache_path": output / ASTRA_VERDICTS if output else None,
               "identity": {"model": analyzer.model_id, "task_profile": analyzer.pack.manifest["tasks"][0],
                            "protocol": analyzer.task.protocol}}
    report = registry.get(Module.GAP_ANALYSIS, choice.name)(choice.params).run(request, None)
    detailed = report.pop(VERDICTS_DETAILED_KEY, [])   # not part of the gap report: its own file, every run
    if output:
        write_jsonl(output / ASTRA_VERDICTS_DETAILED, detailed)
        atomic_json(output / router.LEDGER_FILE,
                    routing.route(report, detailed, int(request["round"]), choice.params, gap_options))
    return report


def _discover_report(pack: ModelPack, job: Job, choice: Any, rows: list[dict[str, Any]], measurements: list[dict[str, Any]],
                     output: Path | None) -> dict[str, Any]:
    """The gap report of ``gap_analysis.astra_discover``: failure types a VLM defines from a described sample of the
    failing queries. The rows, the vocabulary and the ranking are read as ``_astra_report`` reads them; the round's
    taxonomy is the one its previous ledger carries (``gap_options.previous_ledger``), or a new one in a first round. With
    an ``output`` the descriptions, the taxonomy and the round's root-cause ledger (``routing.route_types``) are written
    beside the report, and the VLM replies are cached there, so a rerun is free.
    """
    gap_options = pack.gap_analyzer.options(job.get("options", {}).get("gap_options"))
    if not gap_options.get("vocab_dir"):
        raise ValueError("gap_analysis.astra_discover needs options.gap_options.vocab_dir")
    rows = pas_trace.pas_rows(rows, pas_trace.Vocabulary(gap_options["vocab_dir"]))
    if gap_options.get("trace"):
        predictions = pas_trace.trace_predictions(rows, pas_trace.load_trace(gap_options["trace"]))
    else:
        predictions = pas_trace.measurement_predictions(measurements)
    taxonomy = routing.previous_taxonomy(gap_options)
    analyzer = pack.gap_analyzer
    request = {"rows": rows, "predictions": predictions, "images": job["dataset"]["images"],
               "query_types": gap_options.get("query_types", ()), "taxonomy": taxonomy,
               "cache_path": output / DISCOVER_CACHE if output else None,
               "identity": {"model": analyzer.model_id, "task_profile": analyzer.pack.manifest["tasks"][0],
                            "protocol": analyzer.task.protocol}}
    report = registry.get(Module.GAP_ANALYSIS, choice.name)(choice.params).run(request, None)
    found = report.pop(DISCOVER_KEY)   # not part of the gap report: their own files, every run
    if output:
        write_jsonl(output / DISCOVER_DESCRIPTIONS, found["descriptions"])
        atomic_json(output / DISCOVER_TAXONOMY, found["taxonomy"])
        atomic_json(output / router.LEDGER_FILE, routing.route_types(report, int(gap_options.get("round", 1)), choice.params,
                                                                     gap_options, found["taxonomy"]))
    return report


def _deterministic_report(pack: ModelPack, choice: Any, rows: list[dict[str, Any]], measurements: list[dict[str, Any]],
                          gap_options: Mapping[str, Any]) -> dict[str, Any]:
    """The gap report of ``gap_analysis.task_metrics`` run deterministically (when the measurements carry a ranking and the rows a caption): weak keyword
    attribute groups ranked by the real per-query metric of the measurements' own ranking (task scoring option
    ``trace_depth`` >= 1). ``query_types`` is optional.
    """
    analyzer = pack.gap_analyzer
    request = {"rows": rows, "predictions": deterministic_groups.measurement_predictions(measurements),
               "query_types": gap_options.get("query_types", ()),
               "identity": {"model": analyzer.model_id, "task_profile": analyzer.pack.manifest["tasks"][0],
                            "protocol": analyzer.task.protocol}}
    return registry.get(Module.GAP_ANALYSIS, choice.name)(choice.params).run(request, None)


def _identity(pack: ModelPack) -> dict[str, Any]:
    """The report identity of the pack's task analyzer: ``model``, ``task_profile`` and ``protocol``."""
    analyzer = pack.gap_analyzer
    return {"model": analyzer.model_id, "task_profile": analyzer.pack.manifest["tasks"][0],
            "protocol": analyzer.task.protocol}


def _deterministic_v2_inputs(pack: ModelPack, job: Job) -> dict[str, Any]:
    """What both ``deterministic_v2`` methods read besides their rows: the pack's encoder, the vocabulary folder (the
    binding's, then the Job's ``gap_options``) and the report identity."""
    gap_options = pack.gap_analyzer.options(job.get("options", {}).get("gap_options"))
    return {"encode": pack.data_enhancer.embed, "vocab_dir": gap_options.get("vocab_dir"), "identity": _identity(pack)}


def _analysis(pack: ModelPack, job: Job, output: Path | None = None, rows=None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """``(rows, measurements, gap report)`` of the job's dataset. The report is the task analyzer's
    (``gap_analysis.task_metrics``: the deterministic attribute-group method when the measurements carry a ranking and
    the rows a caption, else the task's own analyzer) or, when the Job
    names it, ``gap_analysis.astra_attribute``'s, ``gap_analysis.astra_discover``'s or ``gap_analysis.deterministic_v2``'s
    (which scores the rows with the pack's own encoders).
    """
    if rows is None:
        rows = read_rows(job["dataset"]["manifest"])
    images = job["dataset"]["images"]
    predictions = pack.evaluator.predictions(rows, images)
    measurements = pack.evaluator.measure(rows, images, predictions)
    choice = pack.resolved.method(Module.GAP_ANALYSIS)
    if choice.name == Method.DETERMINISTIC_V2:
        request = {**_deterministic_v2_inputs(pack, job), "rows": rows, "images": Path(images).resolve()}
        return rows, measurements, registry.get(Module.GAP_ANALYSIS, choice.name)(choice.params).run(request, None)
    if choice.name == Method.ASTRA_ATTRIBUTE:
        with relay_trace.tracing(output if choice.params["verify"] else None):
            return rows, measurements, _astra_report(pack, job, choice, rows, measurements, output)
    if choice.name == Method.ASTRA_DISCOVER:
        with relay_trace.tracing(output):
            return rows, measurements, _discover_report(pack, job, choice, rows, measurements, output)
    gap_options = job.get("options", {}).get("gap_options")
    if choice.name == Method.TASK_METRICS and deterministic_groups.applies(rows, measurements):
        return rows, measurements, _deterministic_report(pack, choice, rows, measurements, pack.gap_analyzer.options(gap_options))
    report = pack.gap_analyzer.analyze(Evidence(rows, measurements, predictions), gap_options)
    return rows, measurements, report


def analyze(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """Measurements, metrics and the gap report of the dataset (the report of the Job's gap-analysis method)."""
    require(job, "dataset")
    _, measurements, report = _analysis(pack, job, output)
    atomic_json(output / MEASUREMENTS, measurements)
    atomic_json(output / GAP_REPORT, report)
    return {"measurements": MEASUREMENTS, "report": GAP_REPORT, "metrics": pack.evaluator.metrics(measurements),
            "count": report["bad_sample_count"]}


def embed(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """Unit embeddings of the dataset in the model's space (``OutputFile.EMBEDDINGS`` + ``SAMPLE_IDS``)."""
    require(job, "dataset")
    vectors = pack.data_enhancer.embed(read_rows(job["dataset"]["manifest"]), job["dataset"]["images"])
    ids = list(vectors)
    np.save(output / EMBEDDINGS, np.stack([vectors[key] for key in ids]).astype(np.float32), allow_pickle=False)
    atomic_json(output / SAMPLE_IDS, ids)
    return {"embeddings": EMBEDDINGS, "sample_ids": SAMPLE_IDS,
            "embedding_space": pack.data_enhancer.embedding_space(), "count": len(ids)}


def _saved_report(job: Job) -> dict[str, Any] | None:
    """The round's gap report the analyze step saved (``options.gap_report``), or None."""
    saved = job.get("options", {}).get("gap_report")
    return json.loads(Path(saved).read_text()) if saved else None


def _proxy_vectors(job: Job, proxy: list[dict[str, Any]]) -> dict[str, np.ndarray] | None:
    """The analyzed evaluation's proxy vectors by sample id (``options.proxy_embeddings``: one per proxy row, in row
    order), or None when the Job names none; ValueError when they do not cover the proxy rows."""
    path = job.get("options", {}).get("proxy_embeddings")
    if not path:
        return None
    vectors = np.load(path, allow_pickle=False)
    if len(vectors) != len(proxy):
        raise ValueError(f"The proxy embeddings hold {len(vectors)} vectors for {len(proxy)} proxy rows")
    return {row["sample_id"]: vector for row, vector in zip(proxy, vectors)}


def _deterministic_v2_selection(pack: ModelPack, job: Job, proxy: list[dict[str, Any]], pool: list[dict[str, Any]],
                                choice: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(gap report, selection)`` of ``mining.deterministic_v2``: its params with the Job's ``options.policy`` on top,
    for the gaps of the round's saved report (``options.gap_report``), else of the Job's gap-analysis params; the gap
    captions' vectors are the analyzed evaluation's (``options.proxy_embeddings``) when given."""
    options = job.get("options", {})
    overrides = options.get("policy") or {}
    if not isinstance(overrides, dict) or set(overrides) - set(choice.params):
        raise ValueError(f"deterministic_v2 mining policy keys must be among {sorted(choice.params)}")
    policy = {**choice.params, **overrides}
    request = {**_deterministic_v2_inputs(pack, job), "proxy": proxy, "pool": pool,
               "proxy_images": Path(job["dataset"]["images"]).resolve(),
               "pool_images": Path(job["pool"]["images"]).resolve(), "exclude": options.get("exclude", ()),
               "gap_params": pack.resolved.method(Module.GAP_ANALYSIS).params,
               "gap_report": _saved_report(job), "proxy_vectors": _proxy_vectors(job, proxy)}
    result = registry.get(Module.MINING, choice.name)(policy).run(request, None)
    selection = {**result["selection"], "embedding_space": pack.data_enhancer.embedding_space()}
    selection["policy"] = {**policy, "method": choice.name, "device": selection["summary"]["device"]}
    return result["report"], selection


def mine(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """Mine from evaluator failures using the resolved method and optional policy overrides.

    Legacy KNN requires every ``MINE_POLICY`` field; hybrid params are already
    resolved in the job. ``options.exclude`` lists pool sample IDs to skip. With the round's analysis
    (``options.gap_report``: the analyze step's report; ``options.seeds``: the proxy samples routed to mining;
    ``options.proxy_embeddings``: the analyzed evaluation's proxy vectors) the proxy is neither analyzed nor
    encoded again; without a report it is analyzed here, seeded by its failing samples.
    """
    require(job, "dataset", "pool")
    options = job.get("options", {})
    choice = pack.resolved.method(Module.MINING)
    policy = options.get("policy", {})
    proxy = read_rows(job["dataset"]["manifest"])
    pool = read_rows(job["pool"]["manifest"])
    if choice.name == Method.DETERMINISTIC_V2:
        report, selection = _deterministic_v2_selection(pack, job, proxy, pool, choice)
    else:
        if choice.name == Method.HYBRID_MINING:
            if not isinstance(policy, dict) or set(policy) - set(choice.params):
                raise ValueError("Hybrid mining policy overrides must name hybrid_mining parameters")
        elif not isinstance(policy, dict) or any(key not in policy for key in MINE_POLICY):
            raise ValueError("mine requires options.policy with top_k, max_samples and similarity_threshold")
        report, seeds = _saved_report(job), options.get("seeds")
        if report is None:
            proxy, _, report = _analysis(pack, job, output, rows=proxy)
        selection = pack.data_enhancer.mine(MiningRequest(report, RowSet(proxy, job["dataset"]["images"]),
                                            RowSet(pool, job["pool"]["images"]), policy, options.get("exclude", ()),
                                            seeds, _proxy_vectors(job, proxy)))
        selection["policy"] = policy
    atomic_json(output / GAP_REPORT, report)
    write_jsonl(output / SELECTED, selection.pop("rows"))
    atomic_json(output / SELECTION, selection)
    return {"report": GAP_REPORT, "selection": SELECTION, "rows": SELECTED,
            "embedding_space": selection["embedding_space"], "count": len(selection["matches"])}


def pseudo_label(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """Accepted predictions of the dataset written as annotation rows."""
    require(job, "dataset")
    labeled = pack.data_enhancer.pseudo_label(read_rows(job["dataset"]["manifest"]), job["dataset"]["images"])
    write_jsonl(output / LABELED, labeled)
    return {"rows": LABELED, "count": len(labeled)}
