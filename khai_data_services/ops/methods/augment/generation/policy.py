# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hard rules enforced on every plan, whoever wrote it (Astra or a person).

The planner decides *what* to make (targets, counts, route). These rules protect *how* it is made:

* ``R0`` plan_valid: attributes and values must be in the 7-attribute vocabulary, ``rule`` in {A, B, auto},
  ``n`` bounded, viewpoint is not a target (it is sampled per image).
* ``R1`` no_shoe_edits: shoe type / shoe color (and camisole) cannot be made by editing. Feet are a few pixels tall
  in CCTV crops (0/6 sandals edits on training crops) and editors draw camisoles as tank tops. -> generation.
* ``R2`` no_test_identity: no image of an identity that appears in the test split may be edited or have its outfit
  copied (a PAS export can share test identities with train). -> removed from the pool, checked again at use.
* ``R3`` realistic_colors: a garment type only gets colors that real training images of that type have
  (98.3% of training jeans are blue; "pink jeans" are drawn as plain trousers). -> companion color resampled.

Mode ``fix`` (default) repairs a plan and records each repair; ``strict`` rejects the plan before any GPU time is
spent. Every decision is a ``Finding`` that goes back to the planner in ``run_report.json``.

Not enforced yet: the pre-check (is the class's labeling rule consistent, can the verifier separate it from its
confused partners). Plans are assumed to target well-defined classes; every report says so (finding ``R-``).
"""

import collections
import random
from dataclasses import asdict, dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set

from khai_data_services.ops.methods.augment.generation.vocab import Vocab, norm

NOTE_PRECHECK = ("Pre-check skipped: target classes are assumed well defined and separable (consistent labeling "
                 "rule, verifier can tell them apart). Re-enable before production.")

EDITABLE_ATTRS = frozenset({"top outer color", "top outer type", "bottom color", "bottom type"})
NOT_EDITABLE_ATTRS = frozenset({"shoe type", "shoe color"})
NOT_EDITABLE_VALUES = frozenset({"camisole"})
COLOR_OF = {"bottom type": "bottom color", "top outer type": "top outer color", "shoe type": "shoe color"}
UNDRAWABLE = frozenset({"missing", "not visible", "none", "unknown", "camouflage"})


@dataclass
class Finding:
    """One policy decision, reported back to the planner."""

    rule: str                 # R0..R3, R- (note)
    target: Optional[int]     # index in plan["targets"]; None for plan- or pool-level findings
    action: str               # rejected | rerouted | removed | info
    message: str


@dataclass
class PolicyConfig:
    """How strictly to apply the rules."""

    mode: str = "fix"                             # fix | strict
    min_color_share: float = 0.01                 # R3: a color must cover this share of real images of that garment
    max_n: int = 20_000                           # R0: the largest n a target may ask for
    test_person_keys: Set[str] = field(default_factory=set)   # R2


class PlanRejected(Exception):
    """The plan broke a rule that cannot be (or, in strict mode, may not be) repaired."""

    def __init__(self, findings: List[Finding]):
        self.findings = findings
        super().__init__("; ".join(f"[{f.rule}] {f.message}" for f in findings if f.action == "rejected"))


class Policy:
    """Applies R0-R3 to a plan, to the source pool and to each sample's requested values."""

    def __init__(self, vocab: Vocab, pool: List[dict], config: Optional[PolicyConfig] = None):
        self.vocab = vocab
        self.cfg = config or PolicyConfig()
        self.findings: List[Finding] = []
        self.pool = self._filter_pool(pool)
        self.color_prior = self._color_prior(self.pool)

    # ------------------------------------------------------------------ R2
    def _filter_pool(self, pool: List[dict]) -> List[dict]:
        if not self.cfg.test_person_keys:
            self._add("R2", None, "info", "no test identity list given: R2 cannot be checked")
            return pool
        kept = [r for r in pool if r.get("person_key") not in self.cfg.test_person_keys]
        if len(kept) != len(pool):
            self._add("R2", None, "removed", f"{len(pool) - len(kept)} pool images from test identities removed")
        return kept

    def assert_source_allowed(self, source: dict) -> None:
        """Last line of defence, right before an image is edited or its outfit copied."""
        if source.get("person_key") in self.cfg.test_person_keys:
            raise RuntimeError(f"R2 violated: source {source.get('image')} belongs to a test identity")

    # ------------------------------------------------------------------ R3
    @staticmethod
    def _color_prior(pool: List[dict]) -> Dict[tuple, collections.Counter]:
        prior: Dict[tuple, collections.Counter] = collections.defaultdict(collections.Counter)
        for r in pool:
            a = r["image_attributes"]
            for type_attr, color_attr in COLOR_OF.items():
                color = a.get(color_attr)
                if color and norm(color) not in UNDRAWABLE:
                    prior[(type_attr, norm(a[type_attr]))][color] += 1
        return prior

    def realistic_colors(self, type_attr: str, type_value: str) -> Dict[str, float]:
        """Colors real images of this garment type have, with their share (>= ``min_color_share``)."""
        counts = self.color_prior.get((type_attr, norm(type_value)), collections.Counter())
        total = sum(counts.values())
        if not total:
            return {}
        return {c: n / total for c, n in counts.most_common() if n / total >= self.cfg.min_color_share}

    def fix_colors(self, requested: Dict[str, str], rng: random.Random, fixed: FrozenSet[str] = frozenset(),
                   only: Optional[Set[str]] = None) -> List[str]:
        """Give every garment type in ``requested`` a realistic color (in place); returns the changes made.

        ``fixed``: attributes the plan asked for explicitly; never changed here. ``only``: restrict to the garments of
        these attributes (rule A: only the edited garment may change, the rest of the photo is real).
        """
        changes = []
        for type_attr, color_attr in COLOR_OF.items():
            if color_attr in fixed or (only is not None and type_attr not in only and color_attr not in only):
                continue
            allowed = self.realistic_colors(type_attr, requested[type_attr])
            if allowed and requested[color_attr] not in allowed:
                new = rng.choices(list(allowed), weights=list(allowed.values()))[0]
                changes.append(f"{color_attr}: {requested[color_attr]} -> {new} (real {requested[type_attr]})")
                requested[color_attr] = new
        return changes

    # ------------------------------------------------------------------ R0 + R1 at plan level
    def check_plan(self, plan: dict) -> dict:
        """Validate and (in fix mode) repair a plan; returns the plan to run or raises ``PlanRejected``."""
        targets = plan.get("targets")
        if not isinstance(targets, list) or not targets:
            self._add("R0", None, "rejected", "plan has no 'targets' list")
            targets = []
        out = []
        for i, target in enumerate(targets):
            checked = self._check_target(i, dict(target))
            if checked is not None:
                out.append(checked)
        self._add("R-", None, "info", NOTE_PRECHECK)
        if any(f.action == "rejected" for f in self.findings):
            raise PlanRejected(self.findings)
        return {**plan, "targets": out}

    def _check_target(self, i: int, t: dict) -> Optional[dict]:  # pylint: disable=too-many-return-statements
        attr, value = t.get("attr"), t.get("value")
        if attr not in self.vocab.attrs:
            return self._reject("R0", i, f"unknown attribute {attr!r}; expected one of {self.vocab.attrs}")
        if attr == "viewpoint":
            return self._reject("R0", i, "viewpoint is not a target (it is sampled per image)")
        canonical = self.vocab.canonical(attr, value)
        if canonical is None or norm(canonical) in UNDRAWABLE:
            return self._reject("R0", i, f"{attr}={value!r} is not a value that can be generated")
        t["value"] = canonical
        if "from" in t:
            source = self.vocab.canonical(attr, t["from"])
            if source is None or norm(source) in UNDRAWABLE:
                return self._reject("R0", i, f"'from' {t['from']!r} is not a {attr} value")
            t["from"] = source
        rule = str(t.get("rule", "auto")).upper()
        if rule not in ("A", "B", "AUTO"):
            return self._reject("R0", i, f"rule {t.get('rule')!r} must be A, B or auto")
        n = t.get("n")
        if isinstance(n, bool) or not isinstance(n, int) or not 0 < n <= self.cfg.max_n:
            return self._reject("R0", i, f"n={n!r} must be an integer in 1..{self.cfg.max_n}")
        if rule == "A" and (attr in NOT_EDITABLE_ATTRS or norm(canonical) in NOT_EDITABLE_VALUES):
            if self.cfg.mode == "strict":
                return self._reject("R1", i, f"{attr}={canonical} cannot be made by editing (rule A)")
            self._add("R1", i, "rerouted", f"{attr}={canonical}: editing cannot produce it on CCTV crops; "
                                           "using generation (rule B)")
            rule = "B"
            t.pop("from", None)
        t["rule"] = "auto" if rule == "AUTO" else rule
        return t

    # ------------------------------------------------------------------ helpers
    def _reject(self, rule: str, target: Optional[int], message: str) -> None:
        self._add(rule, target, "rejected", message)

    def _add(self, rule: str, target: Optional[int], action: str, message: str) -> None:
        self.findings.append(Finding(rule, target, action, message))

    def report(self) -> List[dict]:
        """Findings as plain dicts for the run report."""
        return [asdict(f) for f in self.findings]
