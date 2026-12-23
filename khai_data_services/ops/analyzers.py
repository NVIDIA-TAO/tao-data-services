# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task gap analyzers this stack provides: the ``analyze`` Job's components and the classes
``Task.gap_analyzer`` resolves through the plug-in registries.

``TASK_ANALYZERS`` maps each task profile to its analyzer (``khai_data_services.ops.tasks.<category>.<name>``);
the data plug-in registers it in ``Registries.analyzers`` and offers ``analyzer_components`` as a
component provider, so the runtime's ``component()`` asks only providers.
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.api import ComponentDescriptor
from khai.core.cv.api import COMPONENT_VERSION, ComponentKind
from khai_data_services.contracts import ANALYZE
from khai_data_services.ops.analysis import TaskAnalyzer
from khai_data_services.ops.tasks.depth.metric import gap_analyzer as depth_metric
from khai_data_services.ops.tasks.depth.relative import gap_analyzer as depth_relative
from khai_data_services.ops.tasks.depth.stereo import gap_analyzer as depth_stereo
from khai_data_services.ops.tasks.detection.boxes import gap_analyzer as detection_boxes
from khai_data_services.ops.tasks.detection.grounding import gap_analyzer as detection_grounding
from khai_data_services.ops.tasks.embedding.retrieval import gap_analyzer as embedding_retrieval
from khai_data_services.ops.tasks.segmentation.instance import gap_analyzer as segmentation_instance
from khai_data_services.ops.tasks.segmentation.panoptic import gap_analyzer as segmentation_panoptic
from khai_data_services.ops.tasks.segmentation.referring import gap_analyzer as segmentation_referring
from khai_data_services.ops.tasks.segmentation.semantic import gap_analyzer as segmentation_semantic

TASK_ANALYZERS = {
    "depth.metric.v1": depth_metric.ANALYZER,
    "depth.relative.v1": depth_relative.ANALYZER,
    "depth.stereo.v1": depth_stereo.ANALYZER,
    "detection.boxes.v1": detection_boxes.ANALYZER,
    "detection.grounding.v1": detection_grounding.ANALYZER,
    "embedding.retrieval.v1": embedding_retrieval.ANALYZER,
    "segmentation.instance.v1": segmentation_instance.ANALYZER,
    "segmentation.panoptic.v1": segmentation_panoptic.ANALYZER,
    "segmentation.referring.v1": segmentation_referring.ANALYZER,
    "segmentation.semantic.v1": segmentation_semantic.ANALYZER,
}


def analyzer_component_id(model_id: str, task_name: str) -> str:
    """The component id of a binding's task analyzer (``analyze.my-model.referring``)."""
    return f"{ANALYZE}.{model_id}.{task_name}"


def analyzer(profile: str, model_id: str) -> TaskAnalyzer:
    """The analyzer component ``analyze.<model>.<task>`` for ``profile``, e.g. ``analyze.mask-grounding-dino.referring``."""
    task_name = profile.split(".")[1]   # ``segmentation.referring.v1`` -> ``referring``
    return type(f"TaskAnalyzer[{model_id}]", (TaskAnalyzer,), {
        "model_id": model_id,
        "descriptor": ComponentDescriptor(id=analyzer_component_id(model_id, task_name), version=COMPONENT_VERSION,
                                          kind=ComponentKind.ANALYZER, task_profiles=(profile,))})()


def analyzer_components(job: Mapping[str, Any]) -> list:
    """The ``analyze`` Job's analyzer components: one per task profile it names, for the Job's model; ``[]`` for
    every other operation.
    """
    if str(job["operation"]) != ANALYZE:
        return []
    return [analyzer(profile, job["model"]) for profile in job["options"].get("task_profiles", ())]
