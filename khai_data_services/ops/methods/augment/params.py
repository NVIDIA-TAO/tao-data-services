# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``augment`` method params: generative augmentations chosen from root-cause findings (shapes only; values:
the method's declared ``defaults``).
"""

from typing import Literal

from khai.core.cv.api import Count, Document, Fraction, NonNegativeFloat, Positive, PositiveFloat, Text


class GuidedAugment(Document):
    """New training samples for the weak attribute groups of a gap report: rule A edits one attribute of a real pool
    crop, rule B generates a new person. Hard rules (R0-R3) are applied to every plan. Endpoints are Job params with an
    explicit host allowlist; a token is read from the environment variable the Job names and never enters a Job."""

    policy: Literal["fix", "strict"]  # fix: repair a plan and report each repair; strict: reject a plan that breaks a rule
    seed: Count  # same plan + pool + seed: same jobs, sources and prompts
    workers: Positive  # parallel samples
    verify: Literal["none", "endpoint"]  # endpoint: a verifier confirms each sample's labels; none: labels are the request
    vary_person: bool  # rule B: vary the person's appearance
    outfit_from_pool: bool  # rule B: copy a real pool outfit that has the target value
    garment_cues: bool  # name the garment in the prompt (helps the editor and the generator)
    min_pool_height: Positive  # pool crops shorter than this (pixels) are not edited
    min_color_share: Fraction  # R3: a garment only gets colors at least this share of its real images have
    max_targets: Positive  # failure groups of a gap report turned into targets
    samples_per_target: Positive  # samples asked per target made from a gap report
    max_samples_per_target: Positive  # R0: the largest n a target may ask for
    edit_urls: list[Text]  # image-edit endpoints (rule A); empty: rule A is unavailable
    generate_urls: list[Text]  # text-to-image endpoints (rule B), load-balanced; empty: rule B is unavailable
    verify_urls: list[Text]  # labelling endpoints for verify=endpoint
    allowed_hosts: list[Text]  # an endpoint host must be listed here (https only)
    edit_token_env: Text  # names of the environment variables holding each endpoint's bearer token
    generate_token_env: Text
    verify_token_env: Text
    allow_image_egress: bool  # false: no image leaves the host (rule A and the verifier send images)
    generate_steps: Positive
    generate_guidance: NonNegativeFloat
    generate_size: Text  # WIDTHxHEIGHT
    timeout_s: PositiveFloat  # per request
    retries: Count  # per request, transient failures only
    vocab_dir: Text | None = None  # the attribute vocabularies' folder (None: the request's ``vocab_dir``)
