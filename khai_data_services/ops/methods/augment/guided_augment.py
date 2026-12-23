# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mining & augmentation: new training samples for the weak attribute groups of a gap report.

A plan of targets (``attribute=value``, how many, which route) is validated against hard rules (R0 plan validity, R1 no
shoe edits, R2 no evaluation identity is edited or has its outfit copied, R3 only realistic colors), then made by rule A (an
editor changes one attribute of a real pool crop) or rule B (a generator draws a new person), optionally verified by a
labelling endpoint, captioned and written as a khai dataset (``annotations.jsonl`` + ``images/``) next to a
``run_report.json`` that tells the planner what happened to each target.

Request (``run``): ``vocab_dir`` (``attribute_vocab.json``, optionally ``accessory_vocab.json``), ``pool`` (``rows`` of the
mining pool's manifest and its ``images`` folder), ``output`` (a folder), ``protected_identities`` (identities of the
evaluation sets, rule R2) and either ``plan`` (``{"plan_id"?, "targets": [{"attr", "value", "n", "rule"?, "from"?}]}``) or
``report`` (a gap report: its ``attribute.violation`` failures become targets, highest rank first). Every decision value is a
Job param; the endpoints are checked against the Job's allowlist, and images leave the host only when the Job allows it.
"""
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

from khai.op.api import register

from khai_data_services.ops.methods.augment import params
from khai_data_services.ops.methods.augment.base import AugmentMethod
from khai_data_services.ops.methods.augment.generation.clients import (
    Editor,
    Endpoint,
    Generator,
    Verifier,
)
from khai_data_services.ops.methods.augment.generation.engine import Engine
from khai_data_services.ops.methods.augment.generation.export import (
    MANIFEST,
    write_dataset,
    write_report,
)
from khai_data_services.ops.methods.augment.generation.policy import (
    PlanRejected,
    Policy,
    PolicyConfig,
)
from khai_data_services.ops.methods.augment.generation.pool import build_pool
from khai_data_services.ops.methods.augment.generation.vocab import Vocab

FAILURE_KIND = "attribute.violation"
NOTE_UNVERIFIED = ("verify=none: samples are not checked here; labels are the requested values. Generated scenes are kept "
                   "whole (no person crop) until a downstream checker or detector crops them.")


def plan_from_report(report: Mapping[str, Any], vocab: Vocab, max_targets: int, samples: int) -> tuple[dict[str, Any], list[str]]:
    """``(plan, notes)``: the report's highest-ranked ``attribute.violation`` failures (``slice`` ``attribute=value``) as targets.

    A failure whose attribute is not in the vocabulary (or is the per-image viewpoint) is skipped and named in the notes.
    """
    failures = sorted((f for f in report.get("failures") or [] if f.get("kind") == FAILURE_KIND), key=lambda f: f.get("rank", 0))
    targets, notes = [], []
    for failure in failures:
        attr, _, value = str(failure.get("slice", "")).partition("=")
        if attr not in vocab.attrs or attr == "viewpoint" or not value:
            notes.append(f"skipped failure {failure.get('slice')!r}: not a target attribute of the vocabulary")
        elif len(targets) < max_targets:
            targets.append({"attr": attr, "value": value, "n": samples})
    return {"plan_id": report.get("model"), "targets": targets}, notes


@register("guided_augment")
class GuidedAugment(AugmentMethod):
    """Mining & augmentation: new samples for the weak attribute groups, by editing real crops or generating people."""

    params_model = params.GuidedAugment
    defaults: ClassVar[dict] = {"policy": "fix", "seed": 1, "workers": 16, "verify": "endpoint", "vary_person": True,
                              "outfit_from_pool": True, "garment_cues": True, "min_pool_height": 120,
                              "min_color_share": 0.01, "max_targets": 5, "samples_per_target": 200,
                              "max_samples_per_target": 20000, "edit_urls": [], "generate_urls": [], "verify_urls": [],
                              "allowed_hosts": [], "edit_token_env": "DATAGEN_EDIT_TOKEN",
                              "generate_token_env": "DATAGEN_GENERATE_TOKEN", "verify_token_env": "DATAGEN_VERIFY_TOKEN",
                              "allow_image_egress": False, "generate_steps": 9, "generate_guidance": 0.0,
                              "generate_size": "576x1024", "timeout_s": 900.0, "retries": 3}

    def _clients(self) -> tuple[Editor, Generator, Verifier]:
        """The three clients, their endpoints checked against the Job's allowlist."""
        p = self.params
        endpoint = lambda urls, env, what: Endpoint.checked(urls, env, p["allowed_hosts"], what)
        common = (p["timeout_s"], p["retries"], p["allow_image_egress"])
        return (Editor(endpoint(p["edit_urls"], p["edit_token_env"], "editor"), *common),
                Generator(endpoint(p["generate_urls"], p["generate_token_env"], "generator"), *common, p["generate_steps"],
                          p["generate_guidance"], p["generate_size"]),
                Verifier(endpoint(p["verify_urls"], p["verify_token_env"], "verifier"), *common))

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Make the samples of the plan; returns ``{"dataset": {"manifest", "images"}, "report", "status", "rows", "kept"}``."""
        p = self.params
        vocab = Vocab.from_dir(p.get("vocab_dir") or request["vocab_dir"])
        output = Path(request["output"])
        output.mkdir(parents=True, exist_ok=True)
        protected = set(request.get("protected_identities") or ())
        notes: list[str] = []
        if request.get("plan") is not None:
            plan = dict(request["plan"])
        elif request.get("report") is not None:
            plan, notes = plan_from_report(request["report"], vocab, p["max_targets"], p["samples_per_target"])
        else:
            raise ValueError("augment needs a plan or a gap report")
        pool = build_pool(request["pool"]["rows"], request["pool"]["images"], vocab, protected, p["min_pool_height"])
        policy = Policy(vocab, pool, PolicyConfig(mode=p["policy"], min_color_share=p["min_color_share"],
                                                  max_n=p["max_samples_per_target"], test_person_keys=protected))
        try:
            plan = policy.check_plan(plan)
        except PlanRejected as exc:
            write_report(output, plan, policy.report(), [], "rejected", notes)
            raise ValueError(f"augment plan rejected: {exc}") from exc
        editor, generator, verifier = self._clients()
        engine = Engine(vocab, policy, output, editor, generator, verifier, seed=p["seed"], workers=p["workers"],
                        verify=p["verify"], vary_person=p["vary_person"], outfit_from_pool=p["outfit_from_pool"],
                        garment_cues=p["garment_cues"])
        self._require_reachable({engine.route(target) for target in plan["targets"]}, editor, generator, verifier)
        records = engine.run(plan)
        rows = write_dataset(output, records, vocab)
        report = write_report(output, plan, policy.report(), records, "done", notes + ([NOTE_UNVERIFIED] if p["verify"] == "none" else []))
        return {"dataset": {"manifest": str(output / MANIFEST), "images": str(output / "images")}, "report": "run_report.json",
                "status": report["status"], "rows": rows, "kept": sum(t["kept"] for t in report["targets"])}

    def _require_reachable(self, routes: set[str], editor: Editor, generator: Generator, verifier: Verifier) -> None:
        """Fail before any call when the plan needs an endpoint or an image egress the Job does not provide."""
        p = self.params
        if "A" in routes:
            editor.endpoint.require("editor")
        if "B" in routes:
            generator.endpoint.require("generator")
        if p["verify"] == "endpoint":
            verifier.endpoint.require("verifier")
        if ("A" in routes or p["verify"] == "endpoint") and not p["allow_image_egress"]:
            raise ValueError("this plan sends images to an endpoint (rule A or verify=endpoint) and allow_image_egress is false")
