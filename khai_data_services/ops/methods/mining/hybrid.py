# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact failure-neighbor retrieval and pool-wide uncertainty exploration.

Cosine search is chunked; the complete embedding pool remains in memory.
"""

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from heapq import nsmallest
from typing import Any, ClassVar

import numpy as np
from khai.core.cv.api import identity
from khai.core.cv.api import Hook
from khai.op.api import MiningBatch, MiningSample, eligible_ids
from khai.op.api import register
from khai.op.api import unit

from khai_data_services.contracts import Match, MatchReason, MiningResult
from khai_data_services.ops.methods.mining.base import MiningMethod
from khai_data_services.ops.methods.mining.knn_embedding import cosine_blocks
from khai_data_services.ops.methods.mining.params import HybridMiningParams
from khai_data_services.ops.methods.mining.uncertainty import select_uncertain
from khai_data_services.ops.methods.mining.utils import cosine_scores


class RejectionReason(str, Enum):
    """Reasons a candidate is skipped during a selection round."""

    QUERY_DUPLICATE = "query_duplicate"
    SELECTED_DUPLICATE = "selected_duplicate"
    REUSED_SOURCE = "reused_source"


@dataclass(frozen=True)
class Neighbor:
    """One pool sample and its cosine similarity to a failure query."""

    sample_id: str
    similarity: float


@dataclass
class QueryCandidates:
    """Bounded neighbors and allocation progress for one failure query."""

    neighbors: list[Neighbor] = field(default_factory=list)
    available: int = 0
    cursor: int = 0
    selected: int = 0

    def extend(self, neighbors: list[Neighbor], limit: int) -> None:
        """Retain the nearest candidates up to the limit, using sample IDs to break ties."""
        self.available += len(neighbors)
        self.neighbors = nsmallest(
            limit,
            self.neighbors + neighbors,
            key=lambda neighbor: (-neighbor.similarity, neighbor.sample_id),
        )

    @property
    def next_similarity(self) -> float | None:
        """Return the next candidate similarity, or None when the list is exhausted."""
        if self.cursor == len(self.neighbors):
            return None
        return self.neighbors[self.cursor].similarity

    def take(self, radius: float) -> Neighbor | None:
        """Consume the next candidate only when it meets the current threshold."""
        similarity = self.next_similarity
        if similarity is None or similarity < radius:
            return None
        neighbor = self.neighbors[self.cursor]
        self.cursor += 1
        return neighbor


class HybridSelection:
    """Per-round retrieval, exclusion and novelty state for hybrid mining."""

    def __init__(self, batch: MiningBatch, policy: HybridMiningParams, check: Callable[[], None]) -> None:
        """Validate inputs and initialize one selection round with its explicit policy."""
        self.batch = batch
        self.policy = policy
        self.check = check
        identity(batch.embedding_space, "embedding_space")
        eligible = eligible_ids(
            [sample.identity for sample in batch.candidates],
            [sample.identity for sample in batch.queries],
            batch.exclusions,
        )
        self.samples = {
            sample.identity.sample_id: sample
            for sample in batch.candidates
            if sample.identity.sample_id in eligible
        }
        self.queries = self.normalize_embeddings(batch.queries)
        pool = self.normalize_embeddings(self.samples.values())
        dimensions = {vector.size for vector in (*self.queries.values(), *pool.values())}
        if len(dimensions) > 1:
            raise ValueError("Query and pool embedding dimensions differ")
        self.sample_ids = list(pool)
        self.positions = {sample_id: index for index, sample_id in enumerate(self.sample_ids)}
        self.vectors = np.stack(list(pool.values())) if pool else np.empty((0, 0))
        self.uncertainty = self.validate_evidence()
        self.candidates = {query_id: QueryCandidates() for query_id in self.queries}
        # None: no limit (retrieval only; the params refuse exploration without a budget)
        self.retrieval_budget = (
            math.inf
            if policy.max_samples is None
            else policy.max_samples - math.ceil(policy.max_samples * policy.exploration_fraction)
        )
        self.radii: list[float] = []
        self.matches: list[Match] = []
        self.used_ids: set[str] = set()
        self.used_units: set[str] = set()
        self.used_hashes: set[str] = set()
        self.max_query_similarity = np.full(len(pool), -1.0)
        self.max_selected_similarity = np.full(len(pool), -1.0)
        self.rejections = {reason.value: 0 for reason in RejectionReason}

    def normalize_embeddings(self, samples: Iterable[MiningSample]) -> dict[str, np.ndarray]:
        """Validate the embedding space and normalize vectors in stable sample-ID order."""
        vectors = {}
        for sample in samples:
            self.check()
            if sample.embedding_space != self.batch.embedding_space:
                raise ValueError("All retrieval embeddings must use the declared embedding_space")
            vectors[sample.identity.sample_id] = unit(sample.embedding)
        return dict(sorted(vectors.items()))

    def validate_evidence(self) -> dict[str, float]:
        """Require exploration evidence to match the batch model and scoring context."""
        uncertainty = {}
        for sample_id, sample in self.samples.items():
            evidence = sample.evidence
            if evidence is None:
                if self.policy.exploration_fraction > 0:
                    raise ValueError(
                        f"Pool-wide exploration needs prediction evidence for {sample_id}"
                    )
                continue
            if (
                evidence.model_id != self.batch.prediction_model_id or
                evidence.context_id != self.batch.evidence_context_id
            ):
                raise ValueError("Prediction model or scoring context does not match the batch")
            uncertainty[sample_id] = evidence.uncertainty
        return uncertainty

    def find_candidates(self) -> None:
        """Collect bounded per-query neighbors and track similarity to all failure seeds."""
        limit = self.policy.neighbors_per_query * self.policy.candidate_multiplier
        pool = dict(zip(self.sample_ids, self.vectors, strict=True))
        for query_id, ids, scores in cosine_blocks(
            self.queries, pool, self.policy.chunk_size, self.check
        ):
            start = self.positions[ids[0]]
            block = slice(start, start + len(ids))
            self.max_query_similarity[block] = np.maximum(self.max_query_similarity[block], scores)
            if self.retrieval_budget == 0:
                continue  # only novelty and duplicate checks need these scores in an exploration-only stage
            neighbors = [
                Neighbor(sample_id=sample_id, similarity=float(score))
                for sample_id, score in zip(ids, scores, strict=True)
                if score >= self.policy.hard_min_similarity
            ]
            self.candidates[query_id].extend(neighbors, limit)

    def rejection_reason(self, sample_id: str) -> RejectionReason | None:
        """Explain a reused source or duplicate relative to queries and selected samples."""
        source = self.samples[sample_id].identity
        if (
            sample_id in self.used_ids or
            source.acquisition_unit_id in self.used_units or
            source.content_sha256 in self.used_hashes
        ):
            return RejectionReason.REUSED_SOURCE
        position = self.positions[sample_id]
        if self.queries and self.max_query_similarity[position] >= self.policy.duplicate_similarity:
            return RejectionReason.QUERY_DUPLICATE
        if (
            self.matches and
            self.max_selected_similarity[position] >= self.policy.duplicate_similarity
        ):
            return RejectionReason.SELECTED_DUPLICATE
        return None

    def novelty(self, sample_id: str) -> float:
        """Measure distance from the nearest query or selected sample on a zero-to-one scale."""
        position = self.positions[sample_id]
        nearest = max(self.max_query_similarity[position], self.max_selected_similarity[position])
        return float((1 - nearest) / 2)

    def accept(self, match: Match) -> None:
        """Record a match and update source exclusions and pool-wide novelty."""
        self.matches.append(match)
        self.used_ids.add(match.sample_id)
        source = self.samples[match.sample_id].identity
        if source.acquisition_unit_id is not None:
            self.used_units.add(source.acquisition_unit_id)
        if source.content_sha256 is not None:
            self.used_hashes.add(source.content_sha256)
        vector = self.vectors[self.positions[match.sample_id]]
        for start in range(0, len(self.sample_ids), self.policy.chunk_size):
            self.check()
            block = slice(start, start + self.policy.chunk_size)
            scores = cosine_scores(self.vectors[block], vector)
            self.max_selected_similarity[block] = np.maximum(
                self.max_selected_similarity[block], scores
            )

    def select_neighbor(self, query_id: str, radius: float) -> None:
        """Accept at most one eligible neighbor for a query at the current threshold."""
        candidates = self.candidates[query_id]
        if candidates.selected >= self.policy.neighbors_per_query:
            return
        while (neighbor := candidates.take(radius)) is not None:
            reason = self.rejection_reason(neighbor.sample_id)
            if reason is not None:
                self.rejections[reason.value] += 1
                continue
            self.accept(
                Match(
                    sample_id=neighbor.sample_id,
                    reason=MatchReason.FAILURE_NEIGHBOR,
                    acquisition_score=neighbor.similarity,
                    uncertainty=self.uncertainty.get(neighbor.sample_id),
                    novelty=self.novelty(neighbor.sample_id),
                    query_sample_id=query_id,
                    similarity=neighbor.similarity,
                    accepted_at_similarity=radius,
                )
            )
            candidates.selected += 1
            return

    def select_at_radius(self, radius: float) -> None:
        """Allocate retrieval slots round-robin until no eligible candidate remains."""
        while len(self.matches) < self.retrieval_budget:
            previous_count = len(self.matches)
            for query_id in self.candidates:
                self.check()
                if len(self.matches) >= self.retrieval_budget:
                    break
                self.select_neighbor(query_id, radius)
            if len(self.matches) == previous_count:
                return

    def next_radius(self, radius: float) -> float | None:
        """Choose the next useful threshold without crossing the configured lower bound."""
        if radius == self.policy.hard_min_similarity:
            return None
        remaining = []
        for candidate in self.candidates.values():
            similarity = candidate.next_similarity
            if candidate.selected < self.policy.neighbors_per_query and similarity is not None:
                remaining.append(similarity)
        if not remaining:
            return None
        # Skip radius steps with no candidates; work stays bounded by candidate depth.
        next_similarity = max(remaining)
        distance = (radius - next_similarity) / self.policy.similarity_step
        if not math.isfinite(distance):
            raise ValueError("similarity_step is too small for the search interval")
        steps = max(1, math.ceil(distance))
        next_radius = max(
            self.policy.hard_min_similarity, radius - steps * self.policy.similarity_step
        )
        if next_radius > next_similarity:
            next_radius = max(
                self.policy.hard_min_similarity, next_radius - self.policy.similarity_step
            )
        if next_radius == radius:
            raise ValueError("similarity_step is too small to decrease the search radius")
        return next_radius

    def retrieve(self) -> None:
        """Fill retrieval slots while relaxing similarity within the configured bounds."""
        radius: float | None = self.policy.min_similarity
        while radius is not None and self.candidates and len(self.matches) < self.retrieval_budget:
            self.check()
            self.radii.append(radius)
            self.select_at_radius(radius)
            if len(self.matches) >= self.retrieval_budget:
                break
            radius = self.next_radius(radius)

    def explore(self) -> None:
        """Fill remaining slots with uncertainty and diversity, enforcing shared exclusions."""
        if self.policy.exploration_fraction == 0:
            return
        remaining = dict.fromkeys(sample_id for sample_id in self.sample_ids if sample_id not in self.used_ids)
        while remaining and len(self.matches) < self.policy.max_samples:
            for sample_id in list(remaining):
                self.check()
                reason = self.rejection_reason(sample_id)
                if reason is not None:
                    self.rejections[reason.value] += 1
                    del remaining[sample_id]
            best = select_uncertain(
                remaining, self.uncertainty, self.novelty, self.policy.diversity_weight, self.check
            )
            if best is None:
                break
            self.accept(best)
            del remaining[best.sample_id]

    def result(self, retrieval_count: int) -> MiningResult:
        """Return selected matches, their evidence and the audit summary for this round."""
        summary = {
            "algorithm": "failure-neighbors-uncertainty.v1",
            "policy": self.policy.model_dump(mode="json"),
            "requested": self.policy.max_samples,
            "selected": len(self.matches),
            "eligible_pool": len(self.sample_ids),
            "excluded": len(self.batch.candidates) - len(self.sample_ids),
            "retrieval_budget": None if self.policy.max_samples is None else self.retrieval_budget,
            "retrieval_selected": retrieval_count,
            "exploration_selected": len(self.matches) - retrieval_count,
            "radii_attempted": self.radii,
            "neighbors_by_query": {
                query: candidates.selected for query, candidates in self.candidates.items()
            },
            "candidate_truncated": {
                query: candidates.available > len(candidates.neighbors)
                for query, candidates in self.candidates.items()
            },
            "rejections": dict(self.rejections),
            "embedding_space": self.batch.embedding_space,
            "prediction_model_id": self.batch.prediction_model_id,
            "evidence_context_id": self.batch.evidence_context_id,
            "underfilled": self.policy.max_samples is not None
            and len(self.matches) < self.policy.max_samples,
            "limitation": "Uncertainty prioritizes inspection; it does not establish a hidden failure or training gain.",
        }
        evidence = {
            match.sample_id: self.samples[match.sample_id].evidence
            for match in self.matches
            if self.samples[match.sample_id].evidence is not None
        }
        return MiningResult(matches=tuple(self.matches), summary=summary, evidence=evidence)


@register("hybrid_mining")
class HybridMining(MiningMethod):
    """Failure-neighbor retrieval and pool-wide uncertainty under one selection budget."""

    params_model = HybridMiningParams
    defaults: ClassVar[dict] = {
        "max_samples": None,
        "neighbors_per_query": 25,
        "candidate_multiplier": 10,
        "min_similarity": 0.8,
        "hard_min_similarity": 0.6,
        "similarity_step": 0.05,
        "duplicate_similarity": 0.995,
        "exploration_fraction": 0.0,
        "diversity_weight": 0.2,
        "chunk_size": 256,
    }
    requires = (Hook.EMBED_ONE,)

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Select a prepared MiningBatch: one a scorer built in memory, or one read from mining scores
        (``khai.op.mining.read_scores``); context may provide a cancellation check.
        """
        batch = request.get("batch")
        if not isinstance(batch, MiningBatch):
            raise ValueError("hybrid_mining requires a prepared MiningBatch with explicit evidence identities")
        check = None if context is None else context.check
        return self.select(batch, check).model_dump(mode="json")

    def select(
        self, batch: MiningBatch, check_cancelled: Callable[[], None] | None = None
    ) -> MiningResult:
        """Acquire the budget; exploration also receives unused retrieval slots."""
        check = check_cancelled or (lambda: None)
        check()
        policy = HybridMiningParams.parse(self.params)
        selection = HybridSelection(batch, policy, check)
        selection.find_candidates()
        selection.retrieve()
        retrieval_count = len(selection.matches)
        selection.explore()
        return selection.result(retrieval_count)
