# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""COCO panoptic -> KHAI ``semantic.class-mask``: the importer for any dataset released in the COCO panoptic format
(a document with ``images``, ``annotations`` and ``categories``, plus one RGB-encoded PNG per image).

A KHAI task reads one data format per task (``semantic.class-mask`` here: rows with ``file_name`` and a class-id
raster ``target``; ``task_options`` declare the class ids and the ignore value). Importers convert a source format into
it; nothing here knows a particular dataset. A dataset's own split recipe (which images are proxy, benchmark, mining
pool) stays with the user.

* ``class_mask``: one panoptic raster -> the class-id raster (``ClassMap``: class id = category id + ``offset``, ``void``
  where no segment is).
* ``convert``: every image of a ``PanopticSource`` -> its mask file, in parallel.
* ``prepare``: one dataset per role from a JSON spec (``python -m khai_data_services.ops.importers.coco_panoptic prepare SPEC``):

      {"out": "/data/khai_roles", "classes": {"offset": 0, "void": 255},
       "roles": {"proxy": [{"document": ".../proxy.json", "images": ".../images/validation", "masks": ".../panoptic_val"}],
                 "mining_pool": [{"document": "...", "images": "...", "masks": "..."}]}}

  writes ``<out>/<role>/annotations.jsonl``, ``images/<file_name>`` (hard links: the loaders refuse a path that
  resolves outside the dataset), ``images/masks/<stem>.png`` and ``label_map.json``. Roles are given in precedence
  order: an image whose content an earlier role holds is left out of a later one (``excluded.json``), since KHAI refuses
  roles that share image content; two roles naming the same image file are refused before anything is written.
* ``attach``: pins a ``khai-op embed`` run's vectors into a role's rows (DEFT mining needs them for the proxy and pool).
"""
import argparse
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from PIL import Image

from khai.core.cv.schema import RESULT_FILE
from khai.core.cv.schema.packs import DATASET_MANIFEST_FILE, IMAGES_DIR, LABEL_MAP_FILE, OutputFile

MASKS_DIR, EMBEDDINGS_DIR = "masks", "embeddings"
PARTIAL_SUFFIX = ".partial"
EXCLUDED_FILE = "excluded.json"
PANOPTIC_KEYS = ("images", "annotations", "categories")
CHANNEL_BITS = 8                 # COCO panoptic: segment id = R + 256 G + 256^2 B
MASK_CHUNK = 64                  # masks per worker task
READ_CHUNK = 1 << 20
MASK_VALUE_LIMIT = 256           # masks are 8-bit


class PanopticImportError(ValueError):
    """The source or the roles cannot be imported as asked (the message says why)."""


@dataclass(frozen=True)
class ClassMap:
    """How category ids become class ids: ``offset`` added to each, ``void`` where no segment is."""

    offset: int = 0              # class id = category id + offset
    void: int = 255              # pixels in no segment (the task's ignore_index)


@dataclass(frozen=True)
class PanopticSource:
    """One COCO panoptic source: its document and the directories of its images and panoptic PNGs."""

    document: Path               # the COCO panoptic document
    images: Path                 # where its images' file_name resolve
    masks: Path                  # where its annotations' panoptic PNGs resolve


@dataclass(frozen=True)
class MaskJob:
    """One class-id mask to write: the panoptic PNG, its (segment id, class id) pairs, the target file and ``void``."""

    panoptic: Path
    segments: tuple              # (segment id, class id) pairs
    target: Path
    void: int


def class_mask(panoptic: np.ndarray, segments: Sequence[tuple[int, int]], void: int) -> np.ndarray:
    """Each pixel's class id from a COCO panoptic RGB raster; ``void`` where no listed segment is."""
    rgb = panoptic.astype(np.int64)
    ids = rgb[..., 0] | (rgb[..., 1] << CHANNEL_BITS) | (rgb[..., 2] << (2 * CHANNEL_BITS))
    mask = np.full(ids.shape, void, dtype=np.uint8)
    for segment_id, class_id in segments:
        mask[ids == segment_id] = class_id
    return mask


def write_mask(job: MaskJob) -> None:
    """Write ``job``'s class-id mask to its target PNG (creating the directory)."""
    with Image.open(job.panoptic) as image:
        rgb = np.array(image.convert("RGB"))
    job.target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(class_mask(rgb, job.segments, job.void)).save(job.target)


def load_document(path: Path, classes: ClassMap) -> dict[str, Any]:
    """The COCO panoptic document at ``path``; raises when it lacks a panoptic key or its class ids (category id +
    ``offset``) do not fit an 8-bit mask beside ``void``.
    """
    if not path.is_file():
        raise PanopticImportError(f"missing COCO panoptic document: {path}")
    document = json.loads(path.read_text())
    missing = [key for key in PANOPTIC_KEYS if key not in document]
    if missing:
        raise PanopticImportError(f"{path} is not a COCO panoptic document (no {', '.join(missing)})")
    values = [category["id"] + classes.offset for category in document["categories"]]
    if classes.void in values or min(values) < 0 or max(values + [classes.void]) >= MASK_VALUE_LIMIT:
        raise PanopticImportError(f"{path}: class ids (category id + {classes.offset}) must be 0..255 and differ from void "
                                  f"{classes.void}")
    return document


def run_jobs(jobs: Sequence[MaskJob]) -> None:
    """Write the masks of ``jobs`` in parallel worker processes."""
    with ProcessPoolExecutor() as pool:
        list(pool.map(write_mask, jobs, chunksize=MASK_CHUNK))


def convert(source: PanopticSource, target: Path, classes: ClassMap) -> list[dict]:
    """Write the class-id mask of every image of ``source`` under ``target`` (the image's relative name, ``.png``);
    returns ``{"image": <COCO image>, "mask": <relative path>}`` per image.
    """
    pairs, jobs = [], []
    for candidate in document_candidates(source, load_document(source.document, classes)):
        relative = Path(candidate.image["file_name"]).with_suffix(".png")
        jobs.append(mask_job(candidate, target / relative, classes))
        pairs.append({"image": candidate.image, "mask": str(relative)})
    run_jobs(jobs)
    return pairs


def link_file(source: Path, target: Path) -> None:
    """``target`` as a hard link to ``source`` (no bytes copied), or a copy across file systems."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def image_digest(path: Path) -> str:
    """The SHA-256 of an image file: KHAI's image identity across dataset roles."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(READ_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Candidate:
    """One image of a source: its COCO image entry and its panoptic annotation."""

    source: PanopticSource
    image: Mapping[str, Any]
    entry: Mapping[str, Any]

    @property
    def stem(self) -> str:
        """The image's file name without directory or suffix: its sample id."""
        return Path(self.image["file_name"]).stem

    @property
    def path(self) -> Path:
        """The image file in the source's image directory."""
        return self.source.images / self.image["file_name"]


def document_candidates(source: PanopticSource, document: Mapping[str, Any]) -> list[Candidate]:
    """Every image the document lists, with its annotation."""
    entries = {entry["image_id"]: entry for entry in document["annotations"]}
    missing = [image["file_name"] for image in document["images"] if image["id"] not in entries]
    if missing:
        raise PanopticImportError(f"{missing[0]} has no panoptic annotation")
    return [Candidate(source, image, entries[image["id"]]) for image in document["images"]]


def candidates(role_sources: Sequence[PanopticSource], classes: ClassMap) -> list[Candidate]:
    """Every image a role's sources list, with its annotation."""
    return [candidate for source in role_sources
            for candidate in document_candidates(source, load_document(source.document, classes))]


def mask_job(candidate: Candidate, target: Path, classes: ClassMap) -> MaskJob:
    """The job writing ``candidate``'s class-id mask to ``target``."""
    segments = tuple((segment["id"], segment["category_id"] + classes.offset)
                     for segment in candidate.entry["segments_info"])
    return MaskJob(candidate.source.masks / candidate.entry["file_name"], segments, target, classes.void)


def check_disjoint(roles: Mapping[str, Sequence[Candidate]]) -> None:
    """No two roles name the same image file (a benchmark image in the mining pool would leak into training)."""
    names = sorted(roles)
    stems = {name: {candidate.stem for candidate in roles[name]} for name in names}
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            shared = stems[first] & stems[second]
            if shared:
                raise PanopticImportError(f"roles {first} and {second} share {len(shared)} images, e.g. {sorted(shared)[0]}")


def without_duplicates(roles: Mapping[str, Sequence[Any]], digests: Mapping[str, str]) -> tuple[dict, dict]:
    """Each role without the images whose content an earlier role (in ``roles``' order) holds, and those left out per
    role. ``digests`` maps an item's ``stem`` to its content digest. Duplicates inside one role stay.
    """
    holder: dict[str, str] = {}                        # digest -> "<role>/<stem>" of its first holder
    kept, excluded = {}, {}
    for name, items in roles.items():
        chosen, dropped = [], []
        for item in items:
            first = holder.setdefault(digests[item.stem], f"{name}/{item.stem}")
            if first.startswith(f"{name}/"):
                chosen.append(item)
            else:
                dropped.append({"sample_id": item.stem, "duplicate_of": first})
        kept[name], excluded[name] = chosen, dropped
    return kept, excluded


def write_role(spec: "Spec", name: str, chosen: Sequence[Candidate]) -> int:
    """Write role ``name``'s dataset (rows, linked images, class-id masks) under a partial directory, then rename it
    into place; its row count.
    """
    final, partial = spec.out / name, spec.out / f"{name}{PARTIAL_SUFFIX}"
    shutil.rmtree(partial, ignore_errors=True)
    images = partial / IMAGES_DIR
    images.mkdir(parents=True)
    rows, jobs = [], []
    for candidate in chosen:
        link_file(candidate.path, images / candidate.image["file_name"])
        jobs.append(mask_job(candidate, images / MASKS_DIR / f"{candidate.stem}.png", spec.classes))
        rows.append({"sample_id": candidate.stem, "image_id": candidate.image["id"],
                     "file_name": candidate.image["file_name"], "target": {"path": f"{MASKS_DIR}/{candidate.stem}.png"}})
    run_jobs(jobs)
    (partial / DATASET_MANIFEST_FILE).write_text("".join(json.dumps(row) + "\n" for row in rows))
    os.replace(partial, final)
    return len(rows)


@dataclass(frozen=True)
class Spec:
    """A ``prepare`` spec: the output directory, each role's sources (in precedence order) and the class map."""

    out: Path
    roles: Mapping[str, tuple[PanopticSource, ...]]    # in precedence order
    classes: ClassMap

    @classmethod
    def load(cls, path: Path) -> "Spec":
        """The spec in the JSON file at ``path`` (``~`` expanded)."""
        raw = json.loads(Path(path).read_text())
        roles = {name: tuple(PanopticSource(Path(s["document"]).expanduser(), Path(s["images"]).expanduser(),
                                            Path(s["masks"]).expanduser()) for s in sources)
                 for name, sources in raw["roles"].items()}
        return cls(Path(raw["out"]).expanduser(), roles, ClassMap(**raw.get("classes", {})))


def prepare(spec: Spec) -> dict[str, dict[str, int]]:
    """Write every role's dataset (see the module docstring): rows and content duplicates left out, per role. Nothing is
    written when a role exists already, two roles name the same image, or a document is not COCO panoptic.
    """
    existing = [name for name in spec.roles if (spec.out / name).exists()]
    if existing:
        raise PanopticImportError(f"role datasets exist already under {spec.out}: {', '.join(existing)}")
    roles = {name: candidates(sources, spec.classes) for name, sources in spec.roles.items()}
    check_disjoint(roles)
    digests = {candidate.stem: image_digest(candidate.path) for items in roles.values() for candidate in items}
    kept, excluded = without_duplicates(roles, digests)
    spec.out.mkdir(parents=True, exist_ok=True)
    names = label_names(next(iter(spec.roles.values()))[0], spec.classes)
    rows = {}
    for name, chosen in kept.items():
        rows[name] = write_role(spec, name, chosen)
        (spec.out / name / LABEL_MAP_FILE).write_text(json.dumps(names))
        if excluded[name]:
            (spec.out / name / EXCLUDED_FILE).write_text(json.dumps(excluded[name], indent="  "))
    return {"rows": rows, "excluded": {name: len(dropped) for name, dropped in excluded.items()}}


def label_names(source: PanopticSource, classes: ClassMap) -> list[str]:
    """Class names indexed by class id (gaps named ``""``)."""
    categories = load_document(source.document, classes)["categories"]
    names = [""] * (max(category["id"] for category in categories) + classes.offset + 1)
    for category in categories:
        names[category["id"] + classes.offset] = category["name"]
    return names


def attach(dataset: Path, embed_output: Path) -> int:
    """Pin an ``embed`` run's vectors into the dataset's rows (every row needs one); the rows updated."""
    space = json.loads((embed_output / RESULT_FILE).read_text())["embedding_space"]
    ids = json.loads((embed_output / OutputFile.SAMPLE_IDS.value).read_text())
    vectors = dict(zip(ids, np.load(embed_output / OutputFile.EMBEDDINGS.value, allow_pickle=False)))
    manifest = dataset / DATASET_MANIFEST_FILE
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    missing = [row["sample_id"] for row in rows if row["sample_id"] not in vectors]
    if missing:
        raise PanopticImportError(f"{len(missing)} rows have no vector in {embed_output}, e.g. {missing[0]}")
    (dataset / EMBEDDINGS_DIR).mkdir(exist_ok=True)
    for row in rows:
        relative = f"{EMBEDDINGS_DIR}/{row['sample_id']}.npy"
        np.save(dataset / relative, vectors[row["sample_id"]].astype(np.float32), allow_pickle=False)
        row.update(embedding={"path": relative}, embedding_space=space)
    partial = manifest.with_name(manifest.name + PARTIAL_SUFFIX)
    partial.write_text("".join(json.dumps(row) + "\n" for row in rows))
    os.replace(partial, manifest)
    return len(rows)


def _prepare(args: argparse.Namespace) -> dict[str, dict[str, int]]:
    return prepare(Spec.load(args.spec))


def _attach(args: argparse.Namespace) -> dict[str, int]:
    return {"rows": attach(args.dataset.expanduser(), args.embed_output.expanduser())}


COMMANDS = {"prepare": _prepare, "attach": _attach}


def main(argv: Sequence[str] | None = None) -> int:
    """The command line (``prepare`` or ``attach``): prints the JSON result; the exit code (2 when the import fails)."""
    parser = argparse.ArgumentParser(prog="python -m khai_data_services.ops.importers.coco_panoptic", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    staged = commands.add_parser("prepare", help="write the role datasets a JSON spec names")
    staged.add_argument("spec", type=Path)
    pinned = commands.add_parser("attach", help="pin an embed run's vectors into a role's rows")
    pinned.add_argument("--dataset", type=Path, required=True)
    pinned.add_argument("--embed-output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(COMMANDS[args.command](args)))
    except PanopticImportError as error:
        print(f"coco_panoptic: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
