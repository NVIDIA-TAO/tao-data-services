# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""COCO panoptic -> semantic.class-mask: panoptic ids decode to class ids (offset, void), roles that name the same image,
exist already or collide with the void value are refused before anything is written, content duplicates are left out
of later roles (and KHAI's own role check passes), ``convert`` writes masks beside their image names, and ``attach``
pins an embed run's vectors so a snapshot passes DEFT's embedding check. Writing masks needs Pillow (in the GPU image)."""
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    from PIL import Image
except ImportError:  # optional: the mask-writing tests skip without Pillow
    Image = None

from khai.core.cv.schema import RESULT_FILE
from khai.core.cv.schema.packs import OutputFile
from khai.op.components.data import child
from khai.op.jobs.jobs import JobArtifacts
from khai.op.datasets import DatasetKind, dataset_rows, require_disjoint
from khai_data_services.ops.services import check_embeddings, snapshot_dataset
from khai_data_services.ops.importers import coco_panoptic
from khai_data_services.ops.importers.coco_panoptic import (ClassMap, PanopticImportError, PanopticSource, Spec, attach,
                                                  class_mask, convert, prepare, without_duplicates)
from khai.op.tasks import get as task

PILLOW = importlib.util.find_spec("PIL") is not None
CATEGORIES = [{"id": 0, "name": "wall", "isthing": 0}, {"id": 12, "name": "person", "isthing": 1},
              {"id": 149, "name": "flag", "isthing": 0}]
SPACE = "oneformer.swin-96.res5-gap.v1"
SIZE = (3, 4)                                     # height, width
SEGMENTS = [{"id": 1, "category_id": 0}, {"id": 300, "category_id": 12}]    # 300: the G channel is used
IDS = [[1, 1, 300, 300], [1, 0, 300, 300], [0, 0, 0, 1]]                     # 0: no segment (void)


def panoptic_rgb(segment_ids):
    """A COCO panoptic raster: each pixel's segment id spread over R, G, B."""
    ids = np.asarray(segment_ids, dtype=np.int64)
    return np.stack([ids & 0xFF, (ids >> 8) & 0xFF, (ids >> 16) & 0xFF], axis=-1).astype(np.uint8)


class SourceCase(unittest.TestCase):
    """Two COCO panoptic sources (``train``: 2 images, ``val``: 2 images) and documents naming subsets of them."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.out = self.root / "khai"
        for split, numbers in (("train", (1, 2)), ("val", (1, 2))):
            (self.root / split / "images").mkdir(parents=True)
            (self.root / split / "panoptic").mkdir(parents=True)
            for number in numbers:
                (self.root / split / "images" / f"{split}_{number}.jpg").write_bytes(f"jpeg {split} {number}".encode())
                if PILLOW:
                    Image.fromarray(panoptic_rgb(IDS)).save(self.root / split / "panoptic" / f"{split}_{number}.png")

    def tearDown(self):
        self.directory.cleanup()

    def source(self, split, *numbers):
        images = [{"id": f"{split}{number}", "file_name": f"{split}_{number}.jpg", "height": SIZE[0], "width": SIZE[1]}
                  for number in numbers]
        annotations = [{"image_id": f"{split}{number}", "file_name": f"{split}_{number}.png", "segments_info": SEGMENTS}
                       for number in numbers]
        document = self.root / f"{split}-{'-'.join(map(str, numbers))}.json"
        document.write_text(json.dumps({"images": images, "annotations": annotations, "categories": CATEGORIES}))
        return PanopticSource(document, self.root / split / "images", self.root / split / "panoptic")

    def spec(self, roles, classes=ClassMap()):
        return Spec(self.out, roles, classes)


class ClassMaskTests(unittest.TestCase):
    def test_segment_ids_across_channels_become_class_ids_and_the_rest_is_void(self):
        mask = class_mask(panoptic_rgb([[1, 300], [0, 70000]]), [(1, 0), (300, 12), (70000, 149)], 255)
        self.assertEqual(mask.tolist(), [[0, 12], [255, 149]])
        self.assertEqual(class_mask(panoptic_rgb([[1, 0]]), [(1, 1)], 0).tolist(), [[1, 0]])     # ADE's raw labels


@dataclass(frozen=True)
class Item:
    stem: str


class DuplicateTests(unittest.TestCase):
    def test_a_later_role_leaves_out_what_an_earlier_one_holds_and_keeps_its_own_duplicates(self):
        roles = {"benchmark": [Item("b1")], "proxy": [Item("p1"), Item("p2")],
                 "mining_pool": [Item("t1"), Item("t2"), Item("t3"), Item("t4")]}
        digests = {"b1": "B", "p1": "P", "p2": "B", "t1": "T", "t2": "P", "t3": "T", "t4": "B"}
        kept, excluded = without_duplicates(roles, digests)
        self.assertEqual({role: [item.stem for item in items] for role, items in kept.items()},
                         {"benchmark": ["b1"], "proxy": ["p1"], "mining_pool": ["t1", "t3"]})
        self.assertEqual(excluded["mining_pool"], [{"sample_id": "t2", "duplicate_of": "proxy/p1"},
                                                   {"sample_id": "t4", "duplicate_of": "benchmark/b1"}])


class RoleCheckTests(SourceCase):
    def test_roles_that_name_the_same_image_are_refused_before_anything_is_written(self):
        val = self.source("val", 1, 2)
        with self.assertRaisesRegex(PanopticImportError, "share 2 images"):
            prepare(self.spec({"proxy": (val,), "benchmark": (val,)}))
        self.assertFalse(self.out.exists())

    def test_an_existing_role_a_non_panoptic_document_or_a_void_collision_is_refused(self):
        (self.out / "proxy").mkdir(parents=True)
        with self.assertRaisesRegex(PanopticImportError, "exist already"):
            prepare(self.spec({"proxy": (self.source("val", 1),)}))
        bad = self.root / "bad.json"
        bad.write_text(json.dumps({"images": []}))
        with self.assertRaisesRegex(PanopticImportError, "not a COCO panoptic document"):
            prepare(self.spec({"benchmark": (PanopticSource(bad, self.root, self.root),)}))
        with self.assertRaisesRegex(PanopticImportError, "differ from void"):
            prepare(self.spec({"benchmark": (self.source("val", 2),)}, ClassMap(offset=0, void=0)))

    def test_the_command_line_reports_a_refusal_with_exit_2(self):
        val = self.source("val", 1)
        spec = self.root / "spec.json"
        spec.write_text(json.dumps({"out": str(self.out), "roles": {
            name: [{"document": str(val.document), "images": str(val.images), "masks": str(val.masks)}]
            for name in ("proxy", "benchmark")}}))
        self.assertEqual(coco_panoptic.main(["prepare", str(spec)]), 2)


@unittest.skipUnless(PILLOW, "writing masks needs Pillow (in the GPU image)")
class PrepareTests(SourceCase):
    def test_each_role_is_a_semantic_class_mask_dataset_with_its_masks_and_class_names(self):
        counts = prepare(self.spec({"proxy": (self.source("val", 1),), "benchmark": (self.source("val", 2),),
                                    "mining_pool": (self.source("train", 1, 2),)}))
        self.assertEqual(counts, {"rows": {"proxy": 1, "benchmark": 1, "mining_pool": 2},
                                  "excluded": {"proxy": 0, "benchmark": 0, "mining_pool": 0}})
        rows = [json.loads(line) for line in (self.out / "mining_pool" / "annotations.jsonl").read_text().splitlines()]
        for row in rows:
            task("segmentation.semantic.v1").validate_row(row)
            child(self.out / "mining_pool" / "images", row["file_name"])           # the loaders' containment check
        self.assertEqual(rows[0], {"sample_id": "train_1", "image_id": "train1", "file_name": "train_1.jpg",
                                   "target": {"path": "masks/train_1.png"}})
        with Image.open(self.out / "mining_pool" / "images" / "masks" / "train_1.png") as mask:
            self.assertEqual(np.array(mask).tolist(), [[0, 0, 12, 12], [0, 255, 12, 12], [255, 255, 255, 0]])
        image = self.out / "proxy" / "images" / "val_1.jpg"
        self.assertTrue(image.samefile(self.root / "val" / "images" / "val_1.jpg") and not image.is_symlink())
        names = json.loads((self.out / "proxy" / "label_map.json").read_text())
        self.assertEqual((len(names), names[0], names[12], names[149], names[1]), (150, "wall", "person", "flag", ""))

    def test_an_image_identical_to_an_earlier_roles_is_left_out_and_khai_accepts_the_roles(self):
        (self.root / "train" / "images" / "train_2.jpg").write_bytes((self.root / "val" / "images" / "val_1.jpg").read_bytes())
        counts = prepare(self.spec({"proxy": (self.source("val", 1),), "mining_pool": (self.source("train", 1, 2),)}))
        self.assertEqual(counts["rows"], {"proxy": 1, "mining_pool": 1})
        self.assertEqual(json.loads((self.out / "mining_pool" / "excluded.json").read_text()),
                         [{"sample_id": "train_2", "duplicate_of": "proxy/val_1"}])
        artifacts = JobArtifacts(self.root / "inputs", self.root / "outputs")
        roles = [dataset_rows(artifacts, snapshot_dataset(artifacts, self.out / role, DatasetKind(role, "semantic.class-mask")))
                 for role in ("proxy", "mining_pool")]
        require_disjoint(*roles)

    def test_convert_writes_each_mask_beside_its_image_name_with_the_class_map(self):
        pairs = convert(self.source("val", 1, 2), self.root / "annotations", ClassMap(offset=1, void=0))
        self.assertEqual([pair["mask"] for pair in pairs], ["val_1.png", "val_2.png"])
        with Image.open(self.root / "annotations" / "val_1.png") as mask:
            self.assertEqual(np.array(mask).tolist()[0], [1, 1, 13, 13])                 # ADE raw: category + 1


class AttachTests(SourceCase):
    def embed_output(self, ids):
        output = self.root / "embed"
        output.mkdir()
        np.save(output / OutputFile.EMBEDDINGS.value, np.eye(len(ids), 4, dtype=np.float32), allow_pickle=False)
        (output / OutputFile.SAMPLE_IDS.value).write_text(json.dumps(ids))
        (output / RESULT_FILE).write_text(json.dumps({"embedding_space": SPACE}))
        return output

    def role(self, *stems):
        dataset = self.out / "proxy"
        (dataset / "images" / "masks").mkdir(parents=True)
        rows = []
        for stem in stems:
            (dataset / "images" / f"{stem}.jpg").write_bytes(f"jpeg {stem}".encode())
            np.save(dataset / "images" / "masks" / f"{stem}.npy", np.zeros(SIZE, dtype=np.uint8))
            rows.append({"sample_id": stem, "file_name": f"{stem}.jpg", "target": {"path": f"masks/{stem}.npy"}})
        (dataset / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return dataset

    def test_pinned_vectors_pass_the_deft_embedding_check(self):
        dataset = self.role("val_1", "val_2")
        self.assertEqual(attach(dataset, self.embed_output(["val_2", "val_1"])), 2)
        row = json.loads((dataset / "annotations.jsonl").read_text().splitlines()[0])
        self.assertEqual((row["embedding"], row["embedding_space"]), ({"path": "embeddings/val_1.npy"}, SPACE))
        artifacts = JobArtifacts(self.root / "inputs", self.root / "outputs")
        reference = snapshot_dataset(artifacts, dataset, DatasetKind("proxy", "semantic.class-mask"))
        check_embeddings(artifacts, [dataset_rows(artifacts, reference)], SPACE)

    def test_a_row_without_a_vector_is_refused(self):
        dataset = self.role("val_1", "val_2")
        with self.assertRaisesRegex(PanopticImportError, "1 rows have no vector"):
            attach(dataset, self.embed_output(["val_1"]))


if __name__ == "__main__":
    unittest.main()
