# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared fixture helpers the data ops tests use."""
import importlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from khai.core.cv.defaults import load
from khai.core.cv.resolved import job_values as resolve_job_values
from khai.core.cv.workflows.declarations import installed
from khai.op import tasks
from khai.op.container import gear_declarations
from khai.op.datasets import DatasetKind
from khai.op.registry import contracts
from khai.op.resolved import Resolved
from khai_data_services.ops.services import snapshot_dataset


def job_values(overrides=None):
    """Every decision value a Job may carry, resolved from the CV defaults: ``{options, scoring}``."""
    with installed(gear_declarations()):  # each gear's default method per module
        return resolve_job_values(load(overrides), methods=contracts())


def resolved(overrides=None):
    """``job_values`` as the worker reads them (``khai.op.resolved.Resolved``)."""
    return Resolved.of(job_values(overrides))


class ProbePack:
    """A test pack for the components the runtime builds itself (``gap_analyzer`` — the task's own analyzer by
    default): the manifest/pack_dir/config scaffolding a component reads. Components a model pack owns
    (inferencer, trainer, data_enhancer, exporter) are not here."""

    def __init__(self, manifest, pack_dir, config):
        self.manifest, self.pack_dir, self.config = manifest, Path(pack_dir), config
        self.model, self.checkpoint, self._components = None, None, {}
        # ``resolved`` stays unset until a test gives the Job's values: ``Component.resolved`` then reads
        # ``NO_VALUES`` (every decision value missing), as a pack outside a Job does.

    def _component_class(self, name):
        if name == "gap_analyzer":
            return tasks.get(self.manifest["tasks"][0]).gap_analyzer
        raise KeyError(name)

    def _component(self, name):
        if name not in self._components:
            cls = self._component_class(name)
            if not isinstance(cls, type):
                module_name, _, class_name = cls.rpartition(".")
                cls = getattr(importlib.import_module(module_name), class_name)
            self._components[name] = cls(self)
        return self._components[name]

    gap_analyzer = property(lambda self: self._component("gap_analyzer"))


# A 2x2 annotation whose uncompressed RLE (column-major) excludes pixel (0, 0).
REGION = {"mask": {"size": [2, 2], "counts": [1, 3]}}

REFERRING = tasks.get("segmentation.referring.v1")
REF = {"uri": "file:///fixture", "sha256": "a" * 64, "schema": "fixture.v1"}
CONTEXT = {"dataset_role": "proxy", "checkpoint": REF, "dataset": REF, "predictions": REF, "protocol": REFERRING.protocol}

SCORED_CASES = Path(__file__).parent / "fixtures" / "scored_measurements.json"
_RECORDED = None


def jsonable(value):
    """``value`` as plain JSON: numpy arrays become lists and numpy scalars become numbers."""
    def default(v):
        return v.tolist() if isinstance(v, np.ndarray) else v.item()
    return json.loads(json.dumps(value, default=default))


def scored(case, rows, predictions, task_options=None):
    """The measurements ``score_all`` recorded for ``case`` in ``fixtures/scored_measurements.json``: the data
    ops never score — a model stack did, and the exchanged file carries exactly this JSON body. The recorded
    inputs are asserted so a test whose rows drift from the recording fails loudly."""
    global _RECORDED
    if _RECORDED is None:
        _RECORDED = json.loads(SCORED_CASES.read_text())
    recorded = _RECORDED[case]
    inputs = [jsonable(rows), jsonable(predictions), task_options]
    assert inputs == recorded["inputs"], f"{case}: the scored inputs changed; rerun fixtures/make_scored_measurements.py"
    return recorded["measurements"]


def referring_request():
    """Five expressions with the measurements the referring scorer recorded: correct no-target, false presence,
    false absence, a poor mask (IoU 1/3) and an exact mask."""
    pixel = np.zeros((2, 2), dtype=bool)
    pixel[1, 0] = True
    exact = np.ones((2, 2), dtype=bool)
    exact[0, 0] = False
    cases = [([], {"no_target": True}), ([], {"mask": pixel}), ([REGION], {"no_target": True}),
             ([REGION], {"mask": pixel}), ([REGION], {"mask": exact})]
    rows = [{"image_id": 10, "file_name": "0.jpg",
             "grounding": {"expression_id": index, "sent_id": 0, "expression": f"object {index}", "regions": regions}}
            for index, (regions, _) in enumerate(cases)]
    predictions = [prediction for _, prediction in cases]
    measurements = scored("support.referring", rows, predictions)
    records = [{"sample_id": REFERRING.sample_id(row), "row": row, "measurement": measurement}
               for row, measurement in zip(rows, measurements)]
    return {"schema_version": 1, "task_profile": REFERRING.id, "context": deepcopy(CONTEXT), "records": records}


def mgd_datasets(artifacts, root, format="mgd.referring"):
    """Annotated role snapshots (two samples each) with identical embeddings, so each iteration mines one."""
    datasets = {}
    for index, role in enumerate(("proxy", "mining_pool", "benchmark")):
        data = Path(root) / role
        (data / "images").mkdir(parents=True)
        rows = []
        for image in range(2):
            (data / "images" / f"{image}.jpg").write_text(f"synthetic pixels {role} {image}")
            rows.append({"image_id": index * 100 + image, "file_name": f"{image}.jpg",
                         "grounding": {"expression_id": 0, "sent_id": 0, "expression": "object", "regions": [REGION]},
                         "embedding": [1, 0], "embedding_space": "fixture-v1"})
        (data / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        datasets[role] = snapshot_dataset(artifacts, data, DatasetKind(role, format))
    return datasets
