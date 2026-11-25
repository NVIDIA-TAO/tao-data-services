# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DataEnhancer: grow or curate training data for the next DEFT iteration.

- ``embed``        unit vectors in this model's feature space (subclass ``embed_one``, or ``embed_many`` to batch;
                   rows with the same ``embed_key`` are embedded once)
- ``mine``         pool samples nearest to the gap report's failing samples (exact cosine top-k)
- ``pseudo_label`` predictions turned into annotations by the task (``task.to_label``), gated by ``accept``
- ``filter``       curate rows (identity by default)
- ``generate``     synthesize new samples (not provided by the base)

Mining uses the model's own embeddings unless the policy names an
``embedding_space`` that rows already carry precomputed vectors for. The decision values are the Job's
(``resolved``): the own space's name and version (``options.embedding_space``), the mining method and its params
(``options.methods.mining``, the Job's policy keys on top) and the pseudo-label confidence
(``options.methods.auto_labeling``).
"""
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from khai.core.cv.vocab import Module, Operation
from khai_data_services.ops.methods.mining import neighbors
from khai.op.vectors import unit
from khai.op.components.base import Component, UnsupportedOperation

Row = Mapping[str, Any]
EMBED_PHASE, LABEL_PHASE = Operation.EMBED.value, Operation.PSEUDO_LABEL.value   # the progress phases of rows


@dataclass(frozen=True)
class RowSet:
    """Annotation rows and the image root their files are relative to."""

    rows: Sequence[Row]
    images: str | Path


@dataclass(frozen=True)
class MiningRequest:
    """One mining round: the gap report, the proxy and pool rows, the mining policy, the pool sample ids to skip
    (already trained), the proxy samples to mine for (``seeds``: the ones the round routed to mining; None: the
    report's failing samples) and the proxy rows' vectors in the model's own space when already computed
    (``vectors``, by sample id; None: embedded here).
    """

    report: Mapping[str, Any]
    proxy: RowSet
    pool: RowSet
    policy: Mapping[str, Any]
    exclude: Iterable[str] = ()
    seeds: Iterable[str] | None = None
    vectors: Mapping[str, np.ndarray] | None = None

    def seed_ids(self, analyzer: Any) -> set[str]:
        """The proxy samples to mine for: ``seeds``, else the report's failing samples (``analyzer.bad_sample_ids``)."""
        return set(self.seeds) if self.seeds is not None else set(analyzer.bad_sample_ids(self.report))


class DataEnhancer(Component):
    """A pack's data enhancer (embed, mine, pseudo-label, filter, generate); subclasses implement ``embed_one`` (or
    ``embed_many``).
    """

    embedding_name = None    # a model may name its own space; None: the Job's ``options.embedding_space`` name

    @property
    def embedding_version(self) -> int:
        """The version of this model's own embedding space (the Job's ``options.embedding_space``)."""
        return self.resolved.embedding_space()["version"]

    def embedding_space(self) -> str:
        """The name of this model's own embedding space (``<model>.<name>.v<version>``)."""
        name = self.embedding_name or self.resolved.embedding_space()["name"]
        return f"{self.model_id}.{name}.v{self.embedding_version}"

    def embed_one(self, row: Row, image_root: str | Path) -> Any:
        """One row's raw embedding vector in this model's own space (``embed`` normalizes it to unit length)."""
        raise UnsupportedOperation(f"{self.model_id} does not implement DataEnhancer.embed_one")

    def embed_key(self, row: Row) -> Hashable:
        """What a row's vector is computed from: rows with equal keys share one vector. Default: the sample id; a
        model whose vector depends only on the image (or the text) keys rows by it.
        """
        return self.task.sample_id(row)

    def embed_many(self, rows: Sequence[Row], image_root: str | Path) -> Iterator[Any]:
        """The rows' raw embedding vectors, in row order; ``embed`` passes one row per ``embed_key``, ordered by the
        key's text (keys that start alike, e.g. ``("image", ...)``, come together). Default: ``embed_one`` per row; a
        model overrides it to embed in batches.
        """
        for row in rows:
            yield self.embed_one(row, image_root)

    def embed(self, rows: Iterable[Row], image_root: str | Path) -> dict[str, np.ndarray]:
        """``{sample_id: unit vector}`` in this model's embedding space: each ``embed_key`` is embedded once (each
        ticks the Job's progress) and its vector given to every row of that key.
        """
        rows = list(rows)
        keys = [self.embed_key(row) for row in rows]
        inputs = {}
        for key, row in zip(keys, rows):
            inputs.setdefault(key, row)
        order = sorted(inputs, key=str)
        vectors = {key: unit(vector) for key, vector in zip(self.progress.each(EMBED_PHASE, order),
                                                            self.embed_many([inputs[key] for key in order], image_root),
                                                            strict=True)}
        return {self.task.sample_id(row): vectors[key] for row, key in zip(rows, keys)}

    def vectors(self, rows: Iterable[Row], image_root: str | Path, space: str | None,
                known: Mapping[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
        """Unit vectors in ``space``: this model's own embeddings (``known``: the rows' own-space vectors already
        computed, by sample id; a row missing from it raises ValueError), or the rows' precomputed ones in another
        space (a row without an inline vector in that space raises ValueError).
        """
        if space in (None, self.embedding_space()):
            if known is None:
                return self.embed(rows, image_root)
            ids = [self.task.sample_id(row) for row in rows]
            missing = sorted(set(ids) - set(known))
            if missing:
                raise ValueError(f"The proxy embeddings lack {len(missing)} mining seeds, e.g. {missing[0]}")
            return {key: unit(known[key]) for key in ids}
        result = {}
        for row in rows:  # Precomputed vectors must be in the named space.
            if row.get("embedding_space") != space or not isinstance(row.get("embedding"), list):
                raise ValueError(f"Rows lack inline embeddings in space {space}")
            result[self.task.sample_id(row)] = unit(row["embedding"])
        return result

    def mine(self, request: MiningRequest) -> dict[str, Any]:
        """Unchanged pool rows nearest to the report's failing proxy samples, plus match provenance:
        ``{embedding_space, query_sample_ids, excluded_sample_ids, matches, rows}``. Mines with the Job's mining method,
        the policy's keys that name its params on top.
        """
        failing = request.seed_ids(self.pack.gap_analyzer)
        queries = [row for row in request.proxy.rows if self.task.sample_id(row) in failing]
        excluded = set(request.exclude)
        available = [row for row in request.pool.rows if self.task.sample_id(row) not in excluded]
        policy = request.policy
        space = policy.get("embedding_space")
        matches = []
        if queries and available:
            choice = self.resolved.method(Module.MINING).with_params(policy)
            seeds = self.vectors(queries, request.proxy.images, space, request.vectors)
            matches = neighbors(choice, seeds, self.vectors(available, request.pool.images, space),
                                self.config.get("device"))
        by_id = {self.task.sample_id(row): row for row in available}
        return {"embedding_space": space or self.embedding_space(), "query_sample_ids": sorted(failing),
                "excluded_sample_ids": sorted(excluded), "matches": matches,
                "rows": [by_id[match["sample_id"]] for match in matches]}

    def accept(self, row: Row, prediction: Any) -> bool:
        """Keep a pseudo label? Override with confidence or agreement checks."""
        return True

    def pseudo_label_options(self) -> dict[str, Any]:
        """The task's labelling options: ``score_threshold`` is the Job's auto-labeling ``min_confidence``, the pack
        configuration's ``pseudo_label_options`` on top.
        """
        confidence = self.resolved.method(Module.AUTO_LABELING).params["min_confidence"]
        return {"score_threshold": confidence, **(self.config.get("pseudo_label_options") or {})}

    def pseudo_label(self, rows: Iterable[Row], image_root: str | Path) -> list[dict[str, Any]]:
        """Accepted predictions turned into annotation rows by the task."""
        labeled, options = [], self.pseudo_label_options()
        for row in self.progress.each(LABEL_PHASE, rows):
            prediction = self.pack.predict(row, image_root)
            if self.accept(row, prediction):
                labeled.append(self.task.to_label(row, prediction, options))
        return labeled

    def filter(self, rows: Iterable[Row]) -> list[Row]:
        """Curated rows (all of them by default)."""
        return list(rows)

    def generate(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        """Synthesized samples; the base provides none."""
        raise UnsupportedOperation(f"{self.model_id} does not implement DataEnhancer.generate")
