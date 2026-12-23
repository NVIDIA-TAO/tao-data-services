# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The request and result contracts of the data gear's own components: failure routing
(``route.failures``) and the pool selection (``select.annotated.embedding-neighbors``, the
selection from mining scores). tao-khai holds none of them: ``gear/components.yaml`` carries
their JSON Schemas to the host (``scripts/make_declarations.py`` generates it), and
the rules and the ops read the classes here. Both sides may import this module: it imports
``khai.core`` and pydantic only.

The analyzer result and pool-check contracts live here too. The prediction-to-analysis request
and the selection-to-training result stay shared in tao-khai: the model image embeds
``AnalysisRequest`` in its prediction result schema and ``Selection`` in its train request.

A kind is the display text of a component (``ComponentDescriptor.kind``); tao-khai lists only its
own kinds.
"""

from typing import Any, Literal

from khai.core.cv.api import Document, Fraction, Object, OpenDocument, Positive, Ref, Sha256, Similarity, Text, Versioned
from khai.core.cv.api import AnalysisContext, AnalysisRequest, Ids, Selection, UniqueIds
from khai.core.cv.api import CanonicalText, PredictionEvidence, UnitScore
from khai.core.cv.api import json_schema
from khai.core.cv.api import Name
from pydantic import Field, JsonValue, model_validator

# A mutable default below is deliberate (noqa RUF012): pydantic copies it per instance, and the
# JSON Schema carries the default, which a default factory would drop.
ENHANCER = "enhancer"  # the kind of a component that selects, augments or generates training data


class FailureEvidence(Document):
    """One sample's evidence for a failure: its severity and measurements."""

    sample_id: Text
    severity: Fraction
    measurements: Object


class Failure(Document):
    """One ranked failure group: its kind, slice, support, affected samples and priority score."""

    id: Text
    kind: Text
    slice: str | None
    support: int = Field(ge=1)
    affected_count: int = Field(ge=1)
    affected_fraction: Fraction
    mean_hardness: float | None = Field(None, ge=0)
    priority_score: float = Field(ge=0)
    sample_ids: UniqueIds = Field(min_length=1)
    rank: int = Field(ge=1)
    selectors: Object | None = None
    evidence: list[FailureEvidence] | None = None
    evidence_truncated: bool | None = None


class GapAnalysis(Versioned):
    """The ``analyzer`` result: the ranked failures of the analyzed samples, the ranking policy, limitations
    and provenance.
    """

    task_profile: Text
    sample_count: int = Field(ge=1)
    failures: list[Failure]
    hypotheses: list[Object]
    ranking_policy: Object
    limitations: list[Text]
    provenance: Object
    gap_report: Object | None = None
    context: AnalysisContext | None = None
    summary: Object | None = None


class PoolCheckRequest(Versioned):
    """The ``checker`` request: the mining pool and the sample ids already trained on."""

    pool: Ref
    exclude: list[Ids]


class PoolCheckResult(Versioned):
    """The ``checker`` result: how many pool samples are unused, and what identifies a sample."""

    count: int = Field(ge=0)
    identity_policy: Text


def analyzer_schemas() -> tuple[dict, dict]:
    """The analyzer's request and result contracts, as published by this image."""
    return json_schema(AnalysisRequest), json_schema(GapAnalysis)


class RoutingStatus(Name):
    """A routing result's status: fixes proposed, a failure needs review, or no failure to route."""

    PROPOSED = "proposed"
    NEEDS_REVIEW = "needs_review"
    NO_ACTION = "no_action"


class Disposition(Name):
    """What routing does with one failure: propose its rule's fix, or review it."""

    PROPOSE = "propose"
    REVIEW = "review"


class RoutingReason(Name):
    """Why routing gave a failure its disposition: a rule matched its kind, or no rule did."""

    MATCHED_EXPLICIT_RULE = "MATCHED_EXPLICIT_RULE"
    NO_ROUTING_RULE = "NO_ROUTING_RULE"


class ReportWithContext(GapAnalysis):
    """A ``GapAnalysis`` with its proxy ``context``, as routing and mining read it."""

    context: AnalysisContext


class ComponentCall(Document):
    """A call to a registered component: its id, exact version and configuration."""

    component_id: Text
    version: Text
    configuration: Object


class RoutingRequest(Document):
    """The ``routing`` request: the analyzed report with its proxy context. ``rules``: the failure kinds
    routed without a decision, each to its fix. ``paths``: the fix each configured path applies (mining,
    augmentation, generation); a routing decision sends a kind without a rule down one of them.
    """

    report: ReportWithContext
    rules: dict[str, ComponentCall]
    paths: dict[str, ComponentCall] = {}  # noqa: RUF012


class RoutingDecisionItem(Document):
    """Routing's decision for one failure: propose its rule's fix or send it to review, with the query
    samples.
    """

    failure_id: Text
    disposition: Disposition
    reason_code: RoutingReason
    component: ComponentCall | None
    selectors: Object
    query_sample_ids: UniqueIds = Field(min_length=1)


class RoutingResult(Versioned):
    """The ``routing`` result: one decision per failure and the overall status, tied to the report and the
    rules by digest.
    """

    task_profile: Text
    report_digest: Sha256
    rules_digest: Sha256
    status: RoutingStatus
    decisions: list[RoutingDecisionItem]


class KnnEmbedding(Document):
    """Nearest pool neighbours of the failures in an embedding space."""

    top_k: Positive
    max_samples: Positive | None = None
    similarity_threshold: Similarity
    chunk_size: Positive




class MiningDeterministicV2(Document):
    """Pool pairs for each ``deterministic_v2`` gap's confusion, with the query's other attributes unchanged:
    positive ones (the asked value) and contrast ones (the confused value), nearest by caption."""

    neighbors_per_query: int = Field(ge=2)  # pairs per gap query: (n + 1) // 2 positive, n // 2 contrast
    max_samples: Positive | None = None  # new pairs selected per round; None: no limit
    vocab_dir: Text | None = None  # the attribute vocabularies' folder (None: the package's vocabulary)

class NeighborConfiguration(KnnEmbedding):
    """Complete nearest-neighbour parameters with the verified artifact-space context."""

    embedding_space: Text


class SelectRequest(Versioned):
    """The ``enhancer`` request: the report and its routing, the proxy and pool to mine, the held-out
    datasets, the resolved mining configuration and the sample ids already trained on (one list per round).
    """

    report: ReportWithContext
    routing: RoutingResult
    proxy: Ref
    pool: Ref
    heldout: list[Ref]
    configuration: NeighborConfiguration
    exclude: list[Ids]


def routing_schemas() -> tuple[dict[str, Any], dict[str, Any]]:
    """(request, result) JSON Schemas of the ``routing`` kind (fresh copies)."""
    return json_schema(RoutingRequest), json_schema(RoutingResult)


class DeterministicV2Request(Versioned):
    """The ``enhancer`` request of ``select.annotated.deterministic-v2``: the report (its provenance
    holds the analyze step's saved gap report) and its routing, the proxy and pool to mine, the held-out
    datasets, the resolved ``mining.deterministic_v2`` configuration, the reuse ledger, the bound model's id,
    the analyzed evaluation's proxy vectors (``embeddings``) and the pool captions' vectors of the ``embed``
    Job (``pool_embeddings`` + ``pool_sample_ids``).
    """

    report: ReportWithContext
    routing: RoutingResult
    proxy: Ref
    pool: Ref
    heldout: list[Ref]
    configuration: MiningDeterministicV2
    exclude: list[Ids]
    model: Text
    embeddings: Ref | None = None
    pool_embeddings: Ref
    pool_sample_ids: Ref


def selector_schemas() -> tuple[dict[str, Any], dict[str, Any]]:
    """(request, result) JSON Schemas of the ``enhancer`` kind (fresh copies): the pool selector's
    request and tao-khai's ``Selection``.
    """
    return json_schema(SelectRequest), json_schema(Selection)


class MatchReason(Name):
    """Selection reasons; uncertainty alone never establishes a confirmed failure."""

    FAILURE_NEIGHBOR = "failure_neighbor"
    UNCERTAINTY_EXPLORATION = "uncertainty_exploration"


class Match(Document):
    """One acquired sample and the evidence explaining its selection."""

    sample_id: CanonicalText
    reason: MatchReason
    acquisition_score: float = Field(ge=-1, le=1, allow_inf_nan=False)
    uncertainty: UnitScore | None
    novelty: UnitScore
    query_sample_id: CanonicalText | None = None
    similarity: float | None = Field(default=None, ge=-1, le=1, allow_inf_nan=False)
    accepted_at_similarity: float | None = Field(default=None, ge=-1, le=1, allow_inf_nan=False)


class MiningResult(Versioned):
    """Versioned selection evidence; the existing Selection envelope publishes its artifacts."""

    schema_version: Literal[1] = 1
    matches: tuple[Match, ...]
    summary: dict[str, JsonValue]
    evidence: dict[str, PredictionEvidence] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_selected_evidence(self) -> "MiningResult":
        """Require unique selected IDs and evidence belonging only to those samples."""
        ids = [match.sample_id for match in self.matches]
        if len(set(ids)) != len(ids):
            raise ValueError("Selected sample IDs must be unique")
        if self.evidence.keys() - set(ids):
            raise ValueError("Evidence must belong to selected samples")
        return self


# ---- the gap report (what the task analyzer writes for one evaluation round) ----------------------
GAP_REPORT_KIND = "khai.gap-report"


RANKING_POLICY_ID = "affected-hardness.v1"


RANKING_POLICY = "affected-hardness: sum of affected severity / sample count; ties by id"


ANALYSIS_LIMITATIONS = (
    "Observed errors do not establish a cause or guarantee that a data enhancement will improve the model.",
    "Failure groups can overlap; priority scores must not be summed or compared across tasks.",
)


class GapSample(OpenDocument):
    """One analyzed sample of a gap report: its hardness and whether it is bad (its hardness exceeds the
    method's ``hardness_threshold``).
    """

    sample_id: str
    hardness: float
    bad: bool


class GapFailure(OpenDocument):
    """One failure group of a gap report: its kind, rank, slice and samples."""

    id: Text
    kind: Text
    rank: int
    sample_ids: list
    slice: str | None = None
    support: int | None = None
    affected_fraction: float | None = None
    priority_score: float | None = None


class GapDataset(OpenDocument):
    """The evaluated dataset a gap report is about: its role (``dataset_role`` of the analyzed request's
    context) and its snapshot manifest's digest.
    """

    role: Text
    digest: Text


class GapReport(OpenDocument):
    """A gap report (``khai.gap-report``) of one evaluation round: per-sample hardness and the ranked failure
    groups on the proxy set.
    """

    schema_version: Literal[1]
    kind: Literal[GAP_REPORT_KIND]
    model: Text
    task_profile: Text
    iteration: int | None = None
    dataset: GapDataset | None = None
    protocol: Text
    samples: list[GapSample]
    failures: list[GapFailure]
    analyzer: Text | None = None
    analyzer_version: Text | None = None
    options: Object | None = None
    sample_count: int | None = None
    bad_sample_count: int | None = None
    summary: Object | None = None
    ranking_policy: Text | None = None
    limitations: list | None = None

# The data gear's own operations, as the wire and the declarations name them; tao-khai's
# ``khai.core.cv.vocab.Operation`` keeps only the engine's own Jobs. ``gear/names.py`` re-exports
# them for the decisions, which may not import ops.
MINE = "mine"  # a mining round on the pool's embeddings or a model's proxy scores
ANALYZE = "analyze"  # the gap report a task analyzer writes from a model's predict measurements
PSEUDO_LABEL = "pseudo_label"  # pseudo-labels read from a model's infer predictions
PROFILE = "profile"  # a pool's data profile

# The capabilities the bound model's image provides that this gear's mining layouts name
# (``{capability: name, of: bound_model}``): the host refuses a capability the image does not
# provide (``capability_not_offered``).
SCORE_CAPABILITY = "score"  # the proxy scores hybrid mining's ``select`` reads
EMBED_CAPABILITY = "embed"  # the unit-vector embeddings a non-hybrid mine reads
