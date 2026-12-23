# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan -> jobs -> edit or generate -> (verify) -> labels.

Label policy: the request is the label. With a verifier, an attribute is kept only where the verifier agrees
(otherwise ``None`` -> ``__missing__``) and a sample is dropped when its target attribute is not confirmed. Without a
verifier (``verify="none"``, e.g. when Astra checks the images downstream) every requested value is kept and the
sample is marked ``verified: false``.

Every attempt is appended to ``manifest.jsonl`` as soon as it finishes, so an interrupted run resumes where it
stopped. Same plan + pool + seed -> the same jobs, sources and prompts.
"""

import concurrent.futures as cf
import hashlib
import io
import json
import logging
import random
import threading
import time
from collections.abc import Callable
from pathlib import Path

from khai_data_services.ops.methods.augment.generation import prompts
from khai_data_services.ops.methods.augment.generation.captions import compose
from khai_data_services.ops.methods.augment.generation.clients import (
    Editor,
    EndpointError,
    Generator,
    Verifier,
    image_ext,
)
from khai_data_services.ops.methods.augment.generation.policy import (
    EDITABLE_ATTRS,
    NOT_EDITABLE_ATTRS,
    NOT_EDITABLE_VALUES,
    UNDRAWABLE,
    Policy,
)
from khai_data_services.ops.methods.augment.generation.vocab import Vocab, norm

logger = logging.getLogger(__name__)

OUTPUT_HEIGHT = 256          # generated crops are downscaled toward CCTV crop sizes
NEEDS_VISIBLE = {"shoe color": "shoe type", "shoe type": "shoe type",
                 "bottom color": "bottom type", "bottom type": "bottom type"}


def sample_seed(run_seed: int, target_index: int, k: int) -> int:
    """Stable per-sample seed; unlike ``seed*1000 + t*100 + k`` it cannot overlap between targets for any n."""
    digest = hashlib.sha256(f"{run_seed}:{target_index}:{k}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def to_jpeg(data: bytes, size: tuple[int, int] | None = None, max_height: int | None = None) -> bytes:
    """Re-encode as JPEG, optionally resized to ``size`` or down to ``max_height``."""
    from PIL import Image  # noqa: PLC0415 -- Pillow is only needed when an image is decoded

    im = Image.open(io.BytesIO(data)).convert("RGB")
    if size:
        im = im.resize(tuple(size), Image.BICUBIC)
    elif max_height and im.height > max_height:
        im = im.resize((round(im.width * max_height / im.height), max_height), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue()


class Engine:  # pylint: disable=too-many-instance-attributes
    """Runs one plan into ``out_dir``."""

    def __init__(self, vocab: Vocab, policy: Policy, out_dir, editor: Editor, generator: Generator,
                 verifier: Verifier | None = None, seed: int = 1, workers: int = 16, verify: str = "endpoint",
                 vary_person: bool = True, outfit_from_pool: bool = True, garment_cues: bool = True):
        self.vocab, self.policy, self.pool = vocab, policy, policy.pool
        self.out = Path(out_dir)
        self.seed, self.workers, self.verify = seed, workers, verify
        self.vary_person, self.outfit_from_pool, self.cues = vary_person, outfit_from_pool, garment_cues
        self.editor, self.generator = editor, generator
        self.verifier = verifier if verify == "endpoint" else None
        if verify == "endpoint" and verifier is None:
            raise ValueError("verify=endpoint needs a verifier endpoint")
        self.lock = threading.Lock()
        self.manifest = self.out / "manifest.jsonl"
        (self.out / "images").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ plan -> jobs
    def route(self, target: dict) -> str:
        """Explicit rule wins; otherwise edit editable attributes when there is a pool, else generate."""
        rule = str(target.get("rule", "auto")).upper()
        if rule in ("A", "B"):
            return rule
        if target["attr"] in NOT_EDITABLE_ATTRS or norm(target["value"]) in NOT_EDITABLE_VALUES:
            return "B"
        return "A" if self.pool and target["attr"] in EDITABLE_ATTRS else "B"

    def jobs(self, plan: dict) -> list[dict]:
        """One job per sample; rule A jobs get a source crop (shuffled, without test identities)."""
        jobs = []
        for t_index, target in enumerate(plan["targets"]):
            rule = self.route(target)
            candidates: list[dict] = []
            if rule == "A":
                attr, visible = target["attr"], NEEDS_VISIBLE.get(target["attr"])
                candidates = [r for r in self.pool
                              if norm(r["image_attributes"][attr]) != norm(target["value"])
                              and not (visible and norm(r["image_attributes"][visible]) == "not visible")
                              and ("from" not in target or norm(r["image_attributes"][attr]) == norm(target["from"]))]
                if not candidates:
                    raise ValueError(f"target {t_index} {target}: no pool image to edit")
                if target["n"] > len(candidates):
                    logger.warning("target %d: n=%d > %d candidates; sources will repeat",
                                   t_index, target["n"], len(candidates))
                random.Random(f"{self.seed}:{t_index}").shuffle(candidates)
            for k in range(target["n"]):
                job = {"sample_id": f"t{t_index}_{rule}_{k:05d}", "rule": rule, "target_index": t_index,
                       "target_attr": target["attr"], "target_value": target["value"],
                       "seed": sample_seed(self.seed, t_index, k)}
                if rule == "A":
                    job["source"] = candidates[k % len(candidates)]
                jobs.append(job)
        return jobs

    # ------------------------------------------------------------------ the two routes
    def make_edit(self, job: dict) -> tuple[bytes, dict[str, str], dict]:
        """Rule A: (edited JPEG at the source crop's size, requested values, info)."""
        src = job["source"]
        self.policy.assert_source_allowed(src)                                     # R2
        attr = job["target_attr"]
        requested = dict(src["image_attributes"])
        requested[attr] = job["target_value"]
        # R3 on the edited garment only; the rest of the photo is real and keeps its labels.
        self.policy.fix_colors(requested, random.Random(job["seed"]), fixed=frozenset({attr}), only={attr})
        prompt = prompts.edit_prompt(attr, requested, src["image_attributes"], self.cues)
        data = Path(src["image"]).read_bytes()
        edited = self.editor.edit(data, prompt, job["seed"])
        info = {"source_image": src["image"], "source_person_key": src.get("person_key"), "prompt": prompt,
                "accessory_ids": src.get("image_accessory_ids", []), "accessories": src.get("image_accessories", [])}
        return to_jpeg(edited, size=src["size"]), requested, info

    def make_generation(self, job: dict) -> tuple[bytes, dict[str, str], dict]:
        """Rule B: (generated image, requested values, info)."""
        rng = random.Random(job["seed"])
        requested = {}
        for attr in self.vocab.attrs:
            choices = [v for v in self.vocab.values[attr] if norm(v) not in UNDRAWABLE | {"barefoot"}]
            requested[attr] = rng.choice(choices)
        attr = job["target_attr"]
        requested[attr] = job["target_value"]
        if self.outfit_from_pool:
            # Outfit of a real training image with the target value: realistic colors and combinations.
            real = [r for r in self.pool if norm(r["image_attributes"].get(attr)) == norm(job["target_value"])]
            if real:
                src = rng.choice(real)
                self.policy.assert_source_allowed(src)                               # R2
                for a, v in src["image_attributes"].items():
                    if a != "viewpoint" and v and norm(v) not in UNDRAWABLE:
                        requested[a] = v
                requested[attr] = job["target_value"]
        self.policy.fix_colors(requested, rng, fixed=frozenset({attr}))             # R3
        prompts.fix_shoes(requested, rng)
        # Separate random stream: person variety does not change the sampled clothes.
        who = prompts.person_description(random.Random(job["seed"] + 7_777_777)) if self.vary_person else ""
        prompt = prompts.generation_prompt(requested, who, self.cues)
        image = self.generator.generate(prompt, prompts.NEGATIVE, job["seed"])
        return image, requested, {"prompt": prompt, "accessory_ids": [], "accessories": []}

    # ------------------------------------------------------------------ one sample
    def process(self, job: dict) -> dict:
        """Make, verify and label one sample; returns its manifest record."""
        t0 = time.time()
        rec = {k: v for k, v in job.items() if k != "source"}
        try:
            if job["rule"] == "A":
                image, requested, info = self.make_edit(job)
            else:
                image, requested, info = self.make_generation(job)
            image, verified = self._verify(job, image)
        except (EndpointError, OSError, ValueError) as exc:
            rec.update(status="error", reason=str(exc)[:300], seconds=round(time.time() - t0, 1))
            return rec
        rec.update(info)
        rec["requested"], rec["verified_by"] = requested, self.verify
        if verified is None:
            label = dict(requested)
        else:
            label = {a: (requested[a] if norm(requested[a]) == norm(verified.get(a)) else None)
                     for a in self.vocab.attrs}
            rec["verified"] = {a: verified.get(a) for a in self.vocab.attrs}
        rec["confirmed"] = [a for a in self.vocab.attrs if label[a] is not None]
        rec["seconds"] = round(time.time() - t0, 1)
        name = f"{job['sample_id']}{image_ext(image)}"
        if label[job["target_attr"]] is None:
            (self.out / "rejected").mkdir(exist_ok=True)
            (self.out / "rejected" / name).write_bytes(image)
            rec.update(status="dropped", reason=f"target not confirmed: asked {requested[job['target_attr']]}, "
                                                f"verifier saw {verified.get(job['target_attr'])}")
            return rec
        (self.out / "images" / name).write_bytes(image)
        rec.update(status="kept", image=f"images/{name}", label=label,
                   captions=compose(self.vocab, label, rec["accessories"], job["target_attr"],
                                    random.Random(job["seed"])))
        return rec

    def _verify(self, job: dict, image: bytes) -> tuple[bytes, dict[str, str] | None]:
        """(training image, verifier answers or None). Generated scenes are cropped to their one person."""
        if self.verifier is None:
            # No detector without the verifier: a generated scene is kept whole (downscaled), see run_report notes.
            return (image if job["rule"] == "A" else to_jpeg(image, max_height=OUTPUT_HEIGHT)), None
        if job["rule"] == "A":
            return image, self.verifier.label_crop(image)
        people = self.verifier.label_scene(image)
        if len(people) != 1:
            (self.out / "rejected").mkdir(exist_ok=True)
            (self.out / "rejected" / f"{job['sample_id']}_error{image_ext(image)}").write_bytes(image)
            raise EndpointError(f"expected 1 person in the generated image, found {len(people)}")
        answers, crop = people[0]
        return to_jpeg(crop, max_height=OUTPUT_HEIGHT), answers

    # ------------------------------------------------------------------ run
    def done_ids(self) -> set:
        """Sample ids already in the manifest (resume)."""
        if not self.manifest.exists():
            return set()
        return {json.loads(line)["sample_id"] for line in self.manifest.read_text().splitlines() if line}

    def run(self, plan: dict, on_record: Callable[[dict], None] | None = None) -> list[dict]:
        """Run every job not yet in the manifest; returns all manifest records."""
        done = self.done_ids()
        todo = [j for j in self.jobs(plan) if j["sample_id"] not in done]
        logger.info("%d samples to run (%d already in the manifest)", len(todo), len(done))
        with cf.ThreadPoolExecutor(self.workers) as ex, open(self.manifest, "a", encoding="utf-8") as mf:
            for rec in ex.map(self.process, todo):
                with self.lock:
                    mf.write(json.dumps(rec) + "\n")
                    mf.flush()
                if on_record:
                    on_record(rec)
        return [json.loads(line) for line in self.manifest.read_text().splitlines() if line]
