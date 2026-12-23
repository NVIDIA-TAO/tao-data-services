# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dataset services as operations (``probe``, ``profile``, ``snapshot``, ``check_disjoint``, ``check_embeddings``):
each reads data on the worker and answers a small report, so the planner and the runner never open data. A snapshot is
read from its bundle and manifest (``datasets.dataset_index``; image identity is the bundle's digests), so these Jobs
are staged without the images; the Jobs that read the images verify them.

Each takes the Job's ``options`` and its artifacts (``jobs.JobArtifacts``); the implementations moved here from
``khai.op.datasets`` (S1 R4) and the wrappers keep them: the decision values among the options
(``datasets.image_extensions``) are the host's (``resolved``):

| Operation           | options                                   | answers                                         |
|---------------------|-------------------------------------------|-------------------------------------------------|
| ``probe``           | ``uri``, ``datasets.image_extensions``    | the location's profile (``probe``)              |
| ``profile``         | ``dataset`` (a snapshot reference)        | the snapshot's facts (``profile_rows``)         |
| ``snapshot``        | ``location``, ``role``, ``format``        | ``{dataset: <new snapshot reference>, profile}``|
| ``check_disjoint``  | ``datasets`` (role -> reference), ``format`` | each role's profile; fails ``dataset`` / ``role_overlap`` |
| ``check_embeddings``| ``datasets`` (references), ``space``      | ``{space, datasets}`` when every row has a vector |
"""
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.api import canonical_role
from khai.core.cv.api import CITYSCAPES_DIRS, COCO_KEYS, LABEL_MAP_FILE
from khai.core.cv.api import digest
from khai.core.cv.api import ArtifactSchema, ErrorCode, Name, Operation
from khai_data_services.contracts import PROFILE
from khai.core.cv.api import ValidationError
from khai.op.api import read_jsonl
from khai.op.api import Artifacts, DatasetFormat, DatasetKind, DatasetOverlap, Snapshot, canonical_path as _canonical, embedding_file as _embedding_file, columnar_files, dataset_index, embedding_metadata, get_format, load_embeddings, require_disjoint
from khai.op.api import SCHEMA_VERSION
from khai.op.api import Resolved
from khai.op.api import unit


class TransferMode(Name):
    """How a dataset reaches the execution target (direct transfer up to the configured byte limit)."""

    DIRECT = "direct_transfer"
    STAGING_REQUIRED = "user_staging_required"
    USE_EXISTING = "use_existing"  # an already staged, verified snapshot


class DataLayout(Name):
    """The layout a dataset location is detected as (the data stack's ``probe`` service)."""

    KHAI = "khai"  # annotations.jsonl + images/ (the packs' prepared format)
    COCO = "coco"  # a JSON with images, annotations and categories
    CITYSCAPES = "cityscapes"  # leftImg8bit/ + gtFine/
    IMAGE_FOLDER = "image_folder"  # images only
    UNKNOWN = "unknown"  # no images


Service = Callable[[Mapping[str, Any], Any], Any]

BYTES_PER_GB = 10**9    # the unit sizes are shown in


def snapshot_dataset(artifacts: Artifacts, root: str | Path, kind: DatasetKind) -> dict[str, Any]:
    """Copy a prepared dataset directory (``~`` is the worker's home) into content-addressed storage: its manifest and
    every file a row references, and the columnar embeddings at its root (``khai.op.embeddings``); returns the
    reference of the new ``khai.dataset.v1`` bundle. Raises ValueError when the manifest is missing, a referenced
    path is not canonical or only some of the columnar embedding files are there.
    """
    role, data_format = canonical_role(kind.role), kind.format
    layout = get_format(data_format)
    root = Path(root).expanduser().resolve()
    if not (root / layout.manifest).is_file():
        raise ValueError(f"Dataset requires {layout.manifest}")
    names = {layout.manifest}
    names.update(path.name for path in root.glob("*_vocab.json"))  # vocabulary sidecars a gap analysis reads
    names.update(columnar_files(path.name for path in root.iterdir()))
    for row in read_jsonl(root / layout.manifest):
        names.update(layout.assets(row))
        if (embedding_path := _embedding_file(row)) is not None:
            names.add(embedding_path)
    # Referenced source symlinks are copied; unreferenced pool files are not.
    files = {name: artifacts.put_file(root / _canonical(name), ArtifactSchema.DATASET_FILE) for name in sorted(names)}
    return artifacts.put_json({"schema_version": SCHEMA_VERSION, "role": role, "format": data_format,
                               "manifest": layout.manifest, "files": files}, ArtifactSchema.DATASET)


def check_embeddings(artifacts: Artifacts, snapshots: Sequence[Snapshot], space: str) -> None:
    """Every row of ``snapshots`` carries a finite, nonzero vector in ``space`` and all share one dimension (else
    ValueError). A snapshot's columnar embeddings are checked whole on load (``datasets.load_embeddings``: shape,
    float32, unique ids the manifest has, metadata that agrees with the matrix) and give their rows the space.

    The host runs it as a ``check_embeddings`` Job (dataset staging, and the runner before a mining step), so a missing
    or mixed embedding space is caught before any GPU work.
    """
    dimensions = set()
    for bundle, rows, _ in snapshots:
        loaded = load_embeddings(artifacts, bundle, rows).values()
        if any(row.get("embedding_space") != space or "embedding" not in row for row in loaded):
            raise ValueError(f"{bundle['role']} samples require embeddings in the pinned space {space}")
        for row in loaded:
            dimensions.add(len(unit(row["embedding"])))
    if len(dimensions) > 1:
        raise ValueError("Proxy and mining embedding dimensions differ")


def profile_rows(artifacts: Artifacts, snapshot: Snapshot) -> dict[str, Any]:
    """Facts of a snapshot already indexed (``dataset_index``): role, format, sample / image counts, classes and
    embedding coverage (the rows' own and the columnar embeddings' metadata, without reading the matrix).
    """
    bundle, rows, images = snapshot
    classes = artifacts.read_json(bundle["files"][LABEL_MAP_FILE]) if LABEL_MAP_FILE in bundle["files"] else []
    columnar = embedding_metadata(artifacts, bundle)
    spaces = {row["embedding_space"] for row in rows.values() if "embedding_space" in row} | (
        {columnar.source.space} if columnar else set())
    return {"role": bundle["role"], "format": bundle["format"], "sample_count": len(rows), "image_count": len(images),
            "classes": classes,
            "embedding_count": sum("embedding" in row for row in rows.values()) + (columnar.count if columnar else 0),
            "embedding_spaces": sorted(spaces)}


def probe(uri: str | Path, image_extensions: Iterable[str], max_direct_bytes: int | None = None) -> dict[str, Any]:
    """A profile of a local location: reachability, detected layout, counts, size, transfer mode and its listing
    digest (every file's relative path, size and modification time: it changes when a file is added, removed or
    rewritten). Metadata only.

    Layouts: ``khai`` (``annotations.jsonl`` + ``images/``, the packs' prepared format), ``coco`` (a JSON with images,
    annotations, categories), ``cityscapes`` (``leftImg8bit/`` + ``gtFine/``), ``image_folder`` (images only). A remote
    URI (any scheme but ``file://``) is not read here: it reports ``reachable: None`` and a ``probe_on_target`` issue.
    ``max_direct_bytes`` is the application's direct-transfer limit (explicit configuration): without it the transfer
    mode is not assessed.
    ``image_extensions``: the suffixes counted as images (the Job's ``options.datasets.image_extensions``, resolved
    by the host from ``planner.datasets.image_extensions``).
    """
    extensions = {extension.lower() for extension in image_extensions}
    if "://" in str(uri) and not str(uri).startswith("file://"):
        return {"uri": str(uri), "reachable": None, "issues": [{"code": ErrorCode.PROBE_ON_TARGET, "message": "Probe remote data on the target"}]}
    root = Path(str(uri).removeprefix("file://")).expanduser()
    if not root.exists():
        return {"uri": str(uri), "reachable": False, "issues": [{"code": ErrorCode.UNREACHABLE, "message": f"{root} does not exist"}]}
    files = sorted(path for path in root.rglob("*") if path.is_file()) if root.is_dir() else [root]
    stats = {path: path.stat() for path in files}
    size = sum(stat.st_size for stat in stats.values())
    listing = digest([[str(path.relative_to(root)) if root.is_dir() else path.name, stat.st_size, stat.st_mtime_ns]
                      for path, stat in stats.items()])
    images = [path for path in files if path.suffix.lower() in extensions]
    transfer = None if max_direct_bytes is None else (
        TransferMode.DIRECT if size <= max_direct_bytes else TransferMode.STAGING_REQUIRED)
    profile = {"uri": str(uri), "reachable": True, "size_bytes": size, "file_count": len(files), "image_count": len(images),
               "listing": listing,
               **({"transfer_mode": transfer.value} if transfer else {}), "issues": []}
    profile.update(_detect_layout(root, files, images))
    if profile["format"] == DataLayout.UNKNOWN:
        profile["issues"].append({"code": ErrorCode.NO_IMAGES, "message": "No images found"})
    if transfer == TransferMode.STAGING_REQUIRED:
        profile["issues"].append({"code": ErrorCode.USER_STAGING_REQUIRED,
                                  "message": f"Larger than {max_direct_bytes / BYTES_PER_GB:g} GB: pre-stage on the target and give its path"})
    return profile


def _detect_layout(root: Path, files: list[Path], images: list[Path]) -> dict[str, Any]:
    """``format`` and ``sample_count`` (plus COCO's annotation file and classes) of a local location."""
    if root.is_dir() and (root / DatasetFormat.manifest).is_file():
        rows = [line for line in (root / DatasetFormat.manifest).read_text().splitlines() if line.strip()]
        return {"format": DataLayout.KHAI.value, "sample_count": len(rows)}
    coco = _coco_layout(root, files)
    if coco:
        return coco
    if root.is_dir() and all((root / name).is_dir() for name in CITYSCAPES_DIRS):
        return {"format": DataLayout.CITYSCAPES.value, "sample_count": len([path for path in images if CITYSCAPES_DIRS[0] in path.parts])}
    return {"format": (DataLayout.IMAGE_FOLDER if images else DataLayout.UNKNOWN).value, "sample_count": len(images)}


def _coco_layout(root: Path, files: list[Path]) -> dict[str, Any]:
    """The first JSON file holding COCO images, annotations and categories; empty when there is none."""
    for candidate in (path for path in files if path.suffix == ".json"):
        try:
            data = json.loads(candidate.read_text())
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(data, dict) and COCO_KEYS <= set(data):
            return {"format": DataLayout.COCO.value, "annotation_file": str(candidate.relative_to(root)) if root.is_dir() else candidate.name,
                    "sample_count": len(data["images"]), "classes": [c.get("name") for c in data["categories"]]}
    return {}


def _probe(options: Mapping[str, Any], artifacts: Any) -> dict[str, Any]:
    """``probe``: the profile of ``options["uri"]`` (``max_direct_bytes``: an optional direct-transfer limit)."""
    return probe(options["uri"], Resolved(options).image_extensions(), options.get("max_direct_bytes"))


def _profile(options: Mapping[str, Any], artifacts: Any) -> dict[str, Any]:
    """``profile``: the facts of the ``dataset`` snapshot."""
    return profile_rows(artifacts, dataset_index(artifacts, options["dataset"]))


def _snapshot(options: Mapping[str, Any], artifacts: Any) -> dict[str, Any]:
    """``snapshot``: the ``location`` as a new snapshot of ``role`` and ``format``, and its profile."""
    reference = snapshot_dataset(artifacts, options["location"], DatasetKind(options["role"], options["format"]))
    return {"dataset": reference, "profile": profile_rows(artifacts, dataset_index(artifacts, reference))}


def _check_disjoint(options: Mapping[str, Any], artifacts: Any) -> dict[str, Any]:
    """Each role's snapshot indexes (in ``format`` when given) and no two roles share a sample or an image: each
    role's profile. Raises ``ValidationError``: ``dataset`` (a snapshot does not index), ``incompatible_dataset``
    (another format) or ``role_overlap``.
    """
    snapshots = {}
    for role, reference in options["datasets"].items():
        try:
            snapshots[role] = dataset_index(artifacts, reference, role)
        except (ValueError, KeyError, OSError) as error:
            raise ValidationError(ErrorCode.DATASET.value, str(error), {"path": ["datasets", role]})
        if options.get("format") is not None and snapshots[role][0]["format"] != options["format"]:
            raise ValidationError(ErrorCode.INCOMPATIBLE_DATASET.value, f"Dataset {role} is {snapshots[role][0]['format']}, not {options['format']}",
                                  {"path": ["datasets", role]})
    ordered = list(snapshots.items())
    overlaps = []
    for index, (left_role, left) in enumerate(ordered):
        for right_role, right in ordered[index + 1:]:
            try:
                require_disjoint(left, right, roles=(left_role, right_role))
            except DatasetOverlap as error:
                overlaps.append(error)
            except ValueError as error:
                raise ValidationError(ErrorCode.ROLE_OVERLAP.value, str(error), {"path": ["datasets"]})
    if overlaps:
        raise ValidationError(
            ErrorCode.ROLE_OVERLAP.value,
            "; ".join(str(error) for error in overlaps),
            {
                "path": ["datasets"],
                "overlaps": [
                    {
                        "roles": list(error.roles),
                        "samples": error.samples,
                        "images": error.images,
                        "examples": error.examples,
                    }
                    for error in overlaps
                ],
            },
        )
    return {role: profile_rows(artifacts, snapshot) for role, snapshot in snapshots.items()}


def _check_embeddings(options: Mapping[str, Any], artifacts: Any) -> dict[str, Any]:
    """``check_embeddings``: ``{space, datasets}`` (their count) when every row of ``datasets`` has a vector in
    ``space``; else ValueError.
    """
    check_embeddings(artifacts, [dataset_index(artifacts, reference) for reference in options["datasets"]], options["space"])
    return {"space": options["space"], "datasets": len(options["datasets"])}


SERVICES: dict[str, Service] = {Operation.PROBE: _probe, PROFILE: _profile, Operation.SNAPSHOT: _snapshot,
                              Operation.CHECK_DISJOINT: _check_disjoint,
                              Operation.CHECK_EMBEDDINGS: _check_embeddings}

__all__ = ["SERVICES", "Service", "check_embeddings", "probe", "profile_rows", "require_disjoint", "snapshot_dataset"]
