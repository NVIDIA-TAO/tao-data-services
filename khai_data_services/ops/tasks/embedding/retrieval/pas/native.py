# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The NV PAS ``deterministic_v2`` implementation (``ops/tasks``' ``DETERMINISTIC_V2``): ``gap_report`` (the lowest-AP
validation queries and their attribute confusions, as a gap report) and ``select`` (positive and contrast training pairs
for those confusions), run by the registered ``gap_analysis`` and ``mining`` methods of that name.
"""
from collections import defaultdict

from khai.core.cv.schema.reports import GAP_REPORT_KIND
from khai.core.cv.validation import content_id
from khai.core.cv.vocab import COMPONENT_VERSION, IdPrefix
from khai.op.documents import SCHEMA_VERSION

from .mining import attribute_vocab, find_gaps, mine_round
from .selection import supported_roots

CONFUSION_KIND = "attribute.confusion"  # a gap whose ranking shows a known confusion of an asked attribute
LOW_AP_KIND = "retrieval.low_ap"  # a gap without one: nothing to mine for it
NO_CONFUSION = "no known attribute confusion in the top ranks"
RANKING_POLICY = "deterministic-v2: confusion groups by the sum of (1 - AP) of their gap queries; ties by id"
LIMITATIONS = [
    "Gaps and confusions come from the annotation metadata, not visual verification.",
    "A gap is grouped by its first supported confusion; mining may use a later one when the pool has no pair for it.",
]


def applies(rows):
    """Whether the rows are NV PAS ones: a caption with its dataset, difficulty and attribute ids."""
    return bool(rows) and all(key in rows[0] for key in ("dataset", "query_type", "caption")) and (
        "image_attr_values" in rows[0] or "text_attr_values" in rows[0])


def _failures(report, vocab):
    """The report's gaps grouped by their first supported confusion (``attribute: expected -> observed``), each group
    with the proxy sample IDs of its queries, lowest AP first; gaps without a supported confusion form one group. A
    group's counts are in proxy rows, as its ``sample_ids`` are (a caption may have several query rows): every row of a
    gap query fails, so ``support`` = ``affected_count`` = its rows and ``affected_fraction`` is 1."""
    samples = defaultdict(list)
    for sample in report["samples"]:
        samples[sample["query_id"]].append(sample["sample_id"])
    groups = defaultdict(list)
    for gap in report["gaps"]:
        root = next(supported_roots(gap["root_cause"], vocab, False), None)
        key = (CONFUSION_KIND, f"{root['attribute']}: {root['expected']} -> {root['observed']}") if root else (
            LOW_AP_KIND, NO_CONFUSION)
        groups[key].append(gap)
    failures = []
    for (kind, label), gaps in groups.items():
        gaps = sorted(gaps, key=lambda gap: (gap["ap"], gap["query_id"]))
        rows = [key for gap in gaps for key in samples[gap["query_id"]]]
        failures.append({"id": content_id(IdPrefix.FAILURE, [kind, label]), "kind": kind, "slice": label,
                         "support": len(rows), "affected_count": len(rows), "affected_fraction": 1.0,
                         "priority_score": sum(1. - gap["ap"] for gap in gaps), "sample_ids": rows})
    failures.sort(key=lambda failure: (-failure["priority_score"], failure["id"]))
    for rank, failure in enumerate(failures, 1):
        failure["rank"] = rank
    return failures


def _gap_report(report, vocab, params, identity):
    """``report`` (``find_gaps``) as a ``khai.gap-report``: its failure groups and the analyzer's ``identity``
    (``model``, ``task_profile``, ``protocol``)."""
    return {**report, "schema_version": SCHEMA_VERSION, "kind": GAP_REPORT_KIND, **identity,
            "analyzer": f"{__name__}:gap_report", "analyzer_version": COMPONENT_VERSION, "options": dict(params),
            "failures": _failures(report, vocab), "ranking_policy": RANKING_POLICY, "limitations": LIMITATIONS}


def gap_report(request, params):
    """The ``gap_analysis.deterministic_v2`` report (``params``: its params) of the request's validation ``rows``: their
    ``images`` folder, the pack's ``encode``, the ``vocab_dir`` (None: the package's vocabulary) and the ``identity``."""
    vocab = attribute_vocab(request.get("vocab_dir"))
    report, *_ = find_gaps(request["rows"], vocab, request["encode"], request["images"],
                           gap_fraction=params["gap_fraction"], max_gap_queries=params["max_gap_queries"],
                           evidence_depth=params["evidence_depth"])
    return _gap_report(report, vocab, params, request["identity"])


def select(request, params):
    """The ``mining.deterministic_v2`` selection (``params``: its params) from the request's ``proxy`` and ``pool`` rows
    (and their ``proxy_images`` / ``pool_images`` folders), skipping the ``exclude`` ids, for the gaps of its saved
    ``gap_report`` (the analyze step's), else of its ``gap_params``; ``proxy_vectors`` (optional, by sample id): the
    analyzed evaluation's proxy vectors, so the gap captions are not encoded again. Returns ``(gap report,
    selection)``."""
    vocab, gap_params = attribute_vocab(request.get("vocab_dir")), request["gap_params"]
    report, selection = mine_round(
        request["proxy"], request["pool"], proxy_images=request["proxy_images"], pool_images=request["pool_images"],
        encode=request["encode"], vocab=vocab, neighbors_per_query=params["neighbors_per_query"],
        max_samples=params["max_samples"], excluded=request.get("exclude", ()), gap_fraction=gap_params["gap_fraction"],
        max_gap_queries=gap_params["max_gap_queries"], evidence_depth=gap_params["evidence_depth"],
        gap_report=request.get("gap_report"), proxy_vectors=request.get("proxy_vectors"))
    return _gap_report(report, vocab, gap_params, request["identity"]), selection
