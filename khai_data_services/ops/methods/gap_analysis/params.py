# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``gap_analysis`` method params: how failures and ranked failure groups are found in saved predictions
(shapes only; values: the method's declared ``defaults``).
"""

from typing import Literal

from khai.core.cv.api import Count, Document, Fraction, NonNegativeFloat, Positive, PositiveFloat, Text
from pydantic import Field


class TaskMetrics(Document):
    """Failure kinds and slices from the task's metrics and gap analyzer."""

    minimum_support: Positive  # smallest failure group reported (samples)
    hardness_threshold: float = Field(ge=0)  # a sample is bad when its hardness exceeds this


class AstraAttribute(Document):
    """Attribute-group failures (a query asks for ``attribute=value`` and its top-1 image lacks it), ranked by impact and
    verified by a VLM (Astra) on sampled failures, so metadata noise does not rank as a failure."""

    selection: Literal["budget", "topk"]  # budget: rank by excess violations, fill target_rows; topk: the weak_group_count highest violation rates
    minimum_support: Positive  # smallest group reported (queries asking for it)
    weak_group_count: Positive  # groups kept by the topk selection (and the minimum candidate depth)
    target_rows: Positive  # budget selection: sample ids reported across all weak groups
    rows_per_group: Positive  # sample ids reported per weak group
    candidate_groups: Positive  # budget selection: groups sent to verification
    samples_per_group: Positive  # failed queries the VLM checks per candidate group
    min_confirm: Fraction  # budget selection: drop a group whose (shrunk) confirmation rate is below this
    prior_strength: NonNegativeFloat  # shrinkage of a group's confirmation rate towards the global rate (pseudo-counts)
    attribute_prior_strength: NonNegativeFloat  # >0: shrink towards the group's attribute rate instead
    max_groups_per_attribute: Count  # weak groups per attribute name (0: no cap)
    excluded_attributes: list[Text]  # attribute names never reported
    verify: bool  # false: metadata only, no VLM call (confirmation rate 1)
    max_calls: Positive  # VLM calls per analysis
    workers: Positive  # parallel VLM calls
    model: Text  # VLM model name
    base_url: Text  # OpenAI Responses API endpoint
    api_key_env: Text  # name of the environment variable holding the API key (the key itself never enters a Job)
    max_output_tokens: Positive
    timeout_s: PositiveFloat  # per VLM request
    image_side: Positive  # longest image side sent to the VLM (pixels)
    vocab_dir: Text | None = None  # the attribute vocabularies' folder (None: the dataset's ``vocab`` sidecar)


class DeterministicV2(Document):
    """The lowest-AP tuning queries of each dataset and difficulty, each with the attribute confusion its
    ranking shows (a retrieved image above the weakest relevant one that has another value of an attribute
    the query asks for)."""

    gap_fraction: Fraction = Field(gt=0)  # lowest share of queries by AP, per dataset and difficulty
    max_gap_queries: Positive  # queries taken over all datasets and difficulties
    evidence_depth: Positive  # ranked images searched for a confusion
    vocab_dir: Text | None = None  # the attribute vocabularies' folder (None: the package's vocabulary)
