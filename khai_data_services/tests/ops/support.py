# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared fixture helpers the data ops tests use."""
import importlib
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from khai.core.cv.defaults import load
from khai.core.cv.resolved import job_values as resolve_job_values
from khai_data_services.ops.services import snapshot_dataset
from khai.op import tasks
from khai.op.datasets import DatasetKind
from khai.op.resolved import Resolved


def job_values(overrides=None):
    """Every decision value a Job may carry, resolved from the CV defaults: ``{options, scoring}``."""
    return resolve_job_values(load(overrides))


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


def referring_request():
    """Five expressions scored by the real referring task: correct no-target, false presence, false absence,
    a poor mask (IoU 1/3) and an exact mask."""
    pixel = np.zeros((2, 2), dtype=bool)
    pixel[1, 0] = True
    exact = np.ones((2, 2), dtype=bool)
    exact[0, 0] = False
    cases = [([], {"no_target": True}), ([], {"mask": pixel}), ([REGION], {"no_target": True}),
             ([REGION], {"mask": pixel}), ([REGION], {"mask": exact})]
    records = []
    for index, (regions, prediction) in enumerate(cases):
        row = {"image_id": 10, "file_name": "0.jpg",
               "grounding": {"expression_id": index, "sent_id": 0, "expression": f"object {index}", "regions": regions}}
        records.append({"sample_id": REFERRING.sample_id(row), "row": row, "measurement": REFERRING.score(row, prediction)})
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
