# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task gap analyzers this stack provides: one ``<category>/<name>/gap_analyzer.py`` per task profile.

The task's scoring stays in ``khai.op.tasks``; its analyzer lives here, registered for
``Task.gap_analyzer`` and offered as the ``analyze`` Job's components (``khai_data_services.ops.analyzers``).
Embedding retrieval also provides PAS mining and archive replay under ``embedding/retrieval/pas/``.

A task's ``deterministic_v2`` gap analysis and mining live in its own package: ``DETERMINISTIC_V2`` lists them by task
profile, and ``deterministic_v2`` picks the first whose ``applies(rows)`` accepts the Job's data. Each one provides
``gap_report(request, params)`` and ``select(request, params)``; adding a task needs no flow change. Their ``encode``
is the bound model's ``embed`` Job's output, or ``known_vectors`` over vectors already computed (the analyzed
evaluation's).
"""
from importlib import import_module

DETERMINISTIC_V2 = {
    "embedding.retrieval.v1": ("khai_data_services.ops.tasks.embedding.retrieval.pas.native",),  # NV PAS metadata
}


def known_vectors(vectors):
    """An ``encode(rows, image_root)`` that returns each row's vector from ``vectors`` (by ``sample_id``) instead of
    running a model; ValueError for a row it lacks."""

    def encode(rows, image_root):
        missing = [row["sample_id"] for row in rows if row["sample_id"] not in vectors]
        if missing:
            raise ValueError(f"The proxy embeddings lack {len(missing)} rows, e.g. {missing[0]}")
        return {row["sample_id"]: vectors[row["sample_id"]] for row in rows}

    return encode


def deterministic_v2(task_profile, rows):
    """The ``deterministic_v2`` implementation of ``task_profile`` for ``rows``; ValueError when none applies."""
    for name in DETERMINISTIC_V2.get(task_profile, ()):
        module = import_module(name)
        if module.applies(rows):
            return module
    raise ValueError(f"deterministic_v2 has no implementation for task {task_profile} and these rows")
