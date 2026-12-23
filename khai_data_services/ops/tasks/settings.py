# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The analyzer's own packaged configuration, kept beside its implementation."""

from pathlib import Path

import yaml
from khai.core.cv.api import Document, Object, Text
from pydantic import Field


class AnalyzerSettings(Document):
    """The task's failure vocabulary and the gap analyzer's defaults."""

    failure_kinds: list[Text] = Field(min_length=1)
    options: Object = Field(default_factory=dict)
    slices: Object = Field(default_factory=dict)
    version: Text


def analyzer_settings(module_file: str) -> AnalyzerSettings:
    """Read and validate the ``gap_analysis.yaml`` beside an analyzer module."""
    path = Path(module_file).with_name("gap_analysis.yaml")
    return AnalyzerSettings.parse(yaml.safe_load(path.read_text()), str(path))
