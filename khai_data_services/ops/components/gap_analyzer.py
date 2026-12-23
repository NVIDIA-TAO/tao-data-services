# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GapAnalyzer: per-sample measurements -> per-sample hardness and ranked, evidence-backed failures.

The base owns grouping, ranking and the report. Each task registers a subclass
(``khai_data_services.ops.tasks``, e.g. ``SemanticIoUGapAnalyzer``) that defines the task's
failure kinds in ``observations`` and its groupings in ``slices``; a model pack
subclasses its task's analyzer to add model-aware signals. The report records the
analyzer class and version, options and threshold, so it can be reproduced. The hardness threshold and the minimum
support are the Job's ``gap_analysis.task_metrics`` params (``options.methods.gap_analysis``, resolved by the host).
"""
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from khai.core.cv.api import content_id
from khai.core.cv.api import COMPONENT_VERSION, ErrorCode
from khai.core.cv.api import ValidationError
from khai.op.api import Component, UnsupportedOperation
from khai.op.api import SCHEMA_VERSION

from khai_data_services.contracts import GAP_REPORT_KIND, RANKING_POLICY
from khai_data_services.ops.modules import Module

Row = Mapping[str, Any]
Observation = tuple[str, float, dict[str, Any]]   # (failure kind, severity >= 0, evidence)
GroupKey = tuple[str, str | None]                 # (failure kind, slice selector; None: every sample)

TASK_METRICS = "task_metrics"   # the gap-analysis method the task analyzers implement


@dataclass(frozen=True)
class Sample:
    """One measured sample: its annotated row, its measurement and (when kept) the model's prediction."""

    row: Row
    measurement: Mapping[str, Any]
    prediction: Any = None


@dataclass(frozen=True)
class Evidence:
    """A measured dataset: rows and their measurements in the same order, and the predictions when they were kept."""

    rows: Iterable[Row]
    measurements: Iterable[Mapping[str, Any]]
    predictions: Iterable[Any] | None = None


def _selectors(slices: Mapping[str, Any]) -> list[str | None]:
    """``None`` (every sample) plus one ``key=member`` selector per slice member; list values give several."""
    return [None] + [f"{key}={member}" for key, value in sorted(slices.items())
                     for member in (value if isinstance(value, list) else [value])]


def _failure_groups(observed: Iterable[tuple[str, list[Observation], Mapping[str, Any]]]) -> dict[GroupKey, dict[str, Any]]:
    """Per (kind, selector): how many samples were observed (``support``) and the failing ones' severities."""
    groups = {}
    for sample_id, observations, slices in observed:
        selectors = _selectors(slices)
        for kind, severity, _ in observations:
            for selector in selectors:
                group = groups.setdefault((kind, selector), {"support": 0, "affected": {}})
                group["support"] += 1
                if severity > 0:
                    group["affected"][sample_id] = float(severity)
    return groups


def _failure_id(kind: str, selector: str | None) -> str:
    """The content id of one failure group: the same kind and slice give the same id in every report."""
    return content_id("failure", [kind, selector])


class GapAnalyzer(Component):
    """Base of every task's gap analyzer: subclasses define ``observations`` and ``slices``; the base groups, ranks
    and reports.
    """

    version = COMPONENT_VERSION
    minimum_support = None   # A request's override of the Job's minimum support (None: the Job's).
    failure_kinds = ()       # Kinds this analyzer can report (documentation and validation).
    default_options = {}     # Analysis options; a request's ``gap_options`` overrides them.
    current_options = None   # Options of the analysis in progress (for ``slices``).

    def ranking(self) -> dict[str, Any]:
        """``threshold`` (a sample is "bad" when its hardness exceeds it) and ``minimum_support`` (smaller failure
        groups are not reported): the Job's ``gap_analysis.task_metrics`` params, ``minimum_support`` overridable.
        Raises ``ValidationError`` (``unknown_method``) when the Job names another gap-analysis method.
        """
        choice = self.resolved.method(Module.GAP_ANALYSIS)
        if choice.name != TASK_METRICS:
            raise ValidationError(ErrorCode.UNKNOWN_METHOD.value,
                                  f"The task's gap analyzer implements gap_analysis.{TASK_METRICS}, not {choice.name}")
        support = choice.params["minimum_support"] if self.minimum_support is None else self.minimum_support
        return {"threshold": choice.params["hardness_threshold"], "minimum_support": support}

    def options(self, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Defaults, then ``overrides`` (the request's analysis options)."""
        return {**self.default_options, **(overrides or {})}

    def observations(self, sample: Sample, options: Mapping[str, Any]) -> list[Observation]:
        """``[(kind, severity >= 0, evidence)]`` for one sample; severity 0 means "observed, not failing"."""
        raise UnsupportedOperation(f"{type(self).__name__} defines no failure observations; use the task's analyzer")

    def slices(self, sample: Sample) -> dict[str, Any]:
        """Named groupings for failure ranking; values may be lists (one sample in several groups)."""
        return {}

    def hardness(self, observations: Sequence[Observation]) -> float:
        """How hard one sample is: its largest failure severity."""
        return max((severity for _, severity, _ in observations), default=0.0)

    def summarize(self, samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Optional report summary over the per-sample entries."""
        return {}

    def analyze(self, evidence: Evidence, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The gap report of one measured dataset: per-sample hardness and ranked failure groups. Raises ValueError
        unless there is one measurement per row (at least one) and every sample id is unique.
        """
        rows, measurements = list(evidence.rows), list(evidence.measurements)
        if len(rows) != len(measurements) or not rows:
            raise ValueError("Gap analysis needs one measurement per row")
        predictions = list(evidence.predictions) if evidence.predictions is not None else [None] * len(rows)
        ranking = self.ranking()
        options = self.current_options = self.options(options)
        samples, observed, seen = [], [], set()
        for row, measurement, prediction in zip(rows, measurements, predictions):
            sample_id = self.task.sample_id(row)
            if sample_id in seen:
                raise ValueError(f"Duplicate sample {sample_id}")
            seen.add(sample_id)
            sample = Sample(row, measurement, prediction)
            observations = self._checked_observations(sample)
            hardness = float(self.hardness(observations))
            slices = self.slices(sample)
            samples.append({"sample_id": sample_id, "hardness": hardness, "bad": hardness > ranking["threshold"],
                            "failures": sorted({kind for kind, severity, _ in observations if severity > 0}),
                            "evidence": {k: v for _, _, evidence in observations for k, v in evidence.items()},
                            "slices": slices})
            observed.append((sample_id, observations, slices))
        failures = self._ranked_failures(_failure_groups(observed), len(samples), ranking["minimum_support"])
        return self._report(samples, failures, {"options": options, **ranking})

    def _checked_observations(self, sample: Sample) -> list[Observation]:
        """``observations`` under the current options, with nonnegative severities and declared kinds only."""
        observations = self.observations(sample, self.current_options)
        if any(severity < 0 for _, severity, _ in observations):
            raise ValueError("Failure severity must be nonnegative")
        undeclared = {kind for kind, _, _ in observations} - set(self.failure_kinds)
        if self.failure_kinds and undeclared:
            raise ValueError(f"Undeclared failure kinds {sorted(undeclared)}")
        return observations

    def _ranked_failures(self, groups: Mapping[GroupKey, Mapping[str, Any]], sample_count: int,
                         minimum_support: int) -> list[dict[str, Any]]:
        """Failure groups with a failing sample and at least ``minimum_support``, highest priority first (ties by id),
        ranked from 1; a group's ``priority_score`` is its summed severity divided by ``sample_count``.
        """
        failures = []
        for (kind, selector), group in groups.items():
            affected = group["affected"]
            if not affected or group["support"] < minimum_support:
                continue
            ranked = [key for _, key in sorted((-count, key) for key, count in affected.items())]
            failures.append({"id": _failure_id(kind, selector), "kind": kind, "slice": selector, "support": group["support"],
                             "affected_count": len(affected), "affected_fraction": len(affected) / group["support"],
                             "priority_score": sum(affected.values()) / sample_count, "sample_ids": ranked})
        failures.sort(key=lambda failure: (-failure["priority_score"], failure["id"]))
        for rank, failure in enumerate(failures, 1):
            failure["rank"] = rank
        return failures

    def _report(self, samples: list[dict[str, Any]], failures: list[dict[str, Any]],
                settings: dict[str, Any]) -> dict[str, Any]:
        """The report; ``settings``: the analysis ``options``, ``threshold`` and ``minimum_support``."""
        return {"schema_version": SCHEMA_VERSION, "kind": GAP_REPORT_KIND, "model": self.model_id,
                "task_profile": self.pack.manifest["tasks"][0], "protocol": self.task.protocol,
                "analyzer": f"{type(self).__module__}:{type(self).__qualname__}", "analyzer_version": self.version,
                **settings, "sample_count": len(samples), "bad_sample_count": sum(s["bad"] for s in samples),
                "samples": samples, "failures": failures, "summary": self.summarize(samples),
                "ranking_policy": RANKING_POLICY,
                "limitations": ["Failures are observed measurements, not causal explanations."]}

    @staticmethod
    def bad_sample_ids(report: Mapping[str, Any]) -> list[str]:
        """Failing samples, hardest first (the default mining queries)."""
        return [s["sample_id"] for s in sorted(report["samples"], key=lambda s: (-s["hardness"], s["sample_id"])) if s["bad"]]
