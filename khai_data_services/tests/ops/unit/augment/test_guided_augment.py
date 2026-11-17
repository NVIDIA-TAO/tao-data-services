# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for augment.guided_augment (offline: editor, generator and verifier are faked)."""

import io
import json
import random
from pathlib import Path

import urllib.error
import urllib.request

import pytest
from khai.core.cv import defaults

from khai_data_services.ops.methods.augment.generation import clients, prompts
from khai_data_services.ops.methods.augment.generation.clients import Endpoint, EndpointError
from khai_data_services.ops.methods.augment.generation.captions import compose
from khai_data_services.ops.methods.augment.generation.engine import Engine, sample_seed
from khai_data_services.ops.methods.augment.generation.export import write_dataset, write_report
from khai_data_services.ops.methods.augment.generation.pool import build_pool
from khai_data_services.ops.methods.augment.generation.policy import PlanRejected, Policy, PolicyConfig
from khai_data_services.ops.methods.augment.generation.vocab import WILDCARD, Vocab
from khai_data_services.ops.methods.augment.guided_augment import GuidedAugment, plan_from_report

PIL = pytest.importorskip("PIL.Image")

COLORS = ["__missing__", "beige", "black", "blue", "brown", "camouflage", "green", "grey", "not visible", "orange",
          "pink", "purple", "red", "white", "yellow"]
ATTRIBUTE_VOCAB = {
    "attributes": ["top outer color", "top outer type", "bottom color", "bottom type", "shoe color", "shoe type",
                   "viewpoint"],
    "id_to_value": {
        "top outer color": COLORS,
        "top outer type": ["__missing__", "camisole", "cropped jacket", "hoodie", "knee length coat", "not visible",
                           "robe", "shirt", "sweater", "t-shirt", "vest"],
        "bottom color": COLORS,
        "bottom type": ["__missing__", "dress", "jeans", "leggings", "not visible", "pants", "shorts", "skirt"],
        "shoe color": ["__missing__", "beige", "black", "blue", "brown", "green", "grey", "none", "not visible",
                       "orange", "pink", "purple", "red", "white", "yellow"],
        "shoe type": ["__missing__", "barefoot", "boots", "flip-flops", "high-heels", "not visible", "sandals",
                      "sneakers"],
        "viewpoint": ["__missing__", "back view", "front view", "side view"],
    },
}
ATTRIBUTE_VOCAB["value_to_id"] = {a: {v: i for i, v in enumerate(vals)}
                                  for a, vals in ATTRIBUTE_VOCAB["id_to_value"].items()}
ACCESSORY_VOCAB = {"unknown_id": 0, "id_to_value": ["__unknown__", "black backpack", "red bag"],
                   "value_to_id": {"__unknown__": 0, "black backpack": 1, "red bag": 2}}
TEST_KEY = "test__person_9"


def _png(w=64, h=160, color=(90, 90, 90)) -> bytes:
    buf = io.BytesIO()
    PIL.new("RGB", (w, h), color).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(name="world")
def _world(tmp_path):
    """A tiny vocabulary folder and a pool of 40 crops: 30 pants, 10 jeans; one protected identity."""
    meta = tmp_path / "vocab"
    meta.mkdir(parents=True)
    (meta / "attribute_vocab.json").write_text(json.dumps(ATTRIBUTE_VOCAB))
    (meta / "accessory_vocab.json").write_text(json.dumps(ACCESSORY_VOCAB))
    vocab = Vocab.from_dir(meta)
    pool = []
    for i in range(40):
        path = tmp_path / "crops" / f"{i}.png"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(_png())
        bottom = "pants" if i < 30 else "jeans"
        pool.append({"image": str(path), "dataset": "PA-100K", "size": [64, 160],
                     "person_key": TEST_KEY if i == 0 else f"train__person_{i}",
                     "image_attributes": {"top outer color": "red", "top outer type": "hoodie",
                                          "bottom color": "blue" if bottom == "jeans" else "black",
                                          "bottom type": bottom, "shoe color": "white", "shoe type": "sneakers",
                                          "viewpoint": "front view"},
                     "image_accessories": ["red bag"] if i % 2 else [], "image_accessory_ids": [2] if i % 2 else []})
    return {"tmp": tmp_path, "meta": meta, "vocab": vocab, "pool": pool}


def _policy(world, mode="fix"):
    return Policy(world["vocab"], world["pool"], PolicyConfig(mode=mode, test_person_keys={TEST_KEY}))


class FakeEditor:
    """Returns a recolored image of the input's size and remembers the prompts."""

    def __init__(self):
        self.prompts = []

    def edit(self, image, prompt, seed):  # pylint: disable=unused-argument
        """Fake edit."""
        self.prompts.append(prompt)
        w, h = PIL.open(io.BytesIO(image)).size
        return _png(w * 4, h * 4, (20, 40, 160))


class FakeGenerator:
    """Returns a portrait image and remembers the prompts."""

    def __init__(self):
        self.prompts = []

    def generate(self, prompt, negative, seed):  # pylint: disable=unused-argument
        """Fake generation."""
        self.prompts.append(prompt)
        return _png(576, 1024)


class FakeVerifier:
    """Confirms everything except the bottom type on every third crop."""

    def __init__(self):
        self.calls = 0

    def label_crop(self, image):  # pylint: disable=unused-argument
        """Fake crop labeling."""
        self.calls += 1
        answers = {"top outer color": "red", "top outer type": "hoodie", "bottom color": "blue",
                   "bottom type": "jeans", "shoe color": "white", "shoe type": "sneakers", "viewpoint": "front view"}
        if self.calls % 3 == 0:
            answers["bottom type"] = "pants"
        return answers

    def label_scene(self, image):
        """Fake scene labeling: one person."""
        return [(self.label_crop(image), _png(200, 500))]


def _engine(world, out, verify="none", **kwargs):
    return Engine(world["vocab"], _policy(world), out, kwargs.get("editor", FakeEditor()), kwargs.get("generator", FakeGenerator()),
                  kwargs.get("verifier"), seed=3, workers=4, verify=verify)





def test_vocab_reads_vocabulary_spelling(world):
    """Ids come from the vocabulary; spellings are normalized ('T-Shirt', 'knee-length-coat')."""
    vocab = world["vocab"]
    assert vocab.value_id("top outer type", "T-Shirt") == 9
    assert vocab.canonical("top outer type", "knee-length-coat") == "knee length coat"
    assert vocab.encode({"bottom type": "jeans"}, wildcard=WILDCARD) == [-1, -1, -1, 2, -1, -1, -1]
    with pytest.raises(ValueError):
        vocab.encode({"bottom type": "denim"})


def test_captions_mention_target_and_skip_unconfirmed(world):
    """Every caption names the target; a None label is never mentioned."""
    values = {"top outer color": "red", "top outer type": "hoodie", "bottom color": None, "bottom type": "jeans",
              "shoe color": "white", "shoe type": "sneakers", "viewpoint": "front view"}
    caps = compose(world["vocab"], values, ["red bag"], "bottom type", random.Random(0))
    assert [c["query_type"] for c in caps] == ["easy", "medium", "hard"]
    for c in caps:
        assert "jeans" in c["caption"]
        assert c["text_attr_values"][2] == WILDCARD          # bottom color unconfirmed -> never in the caption
    assert "red bag" in caps[2]["caption"] and caps[2]["text_accessories"] == ["red bag"]


# ---------------------------------------------------------------------------------------------------- policy


def test_r0_rejects_bad_plans(world):
    """Unknown attribute, unknown value, 'gray', n=0, rule C, viewpoint targets are rejected."""
    for target in ({"attr": "pants type", "value": "jeans", "n": 1}, {"attr": "bottom type", "value": "denim", "n": 1},
                   {"attr": "bottom color", "value": "gray", "n": 1}, {"attr": "bottom type", "value": "jeans", "n": 0},
                   {"attr": "bottom type", "value": "jeans", "n": 1, "rule": "C"},
                   {"attr": "viewpoint", "value": "back view", "n": 1}):
        with pytest.raises(PlanRejected):
            _policy(world).check_plan({"targets": [target]})


def test_r1_reroutes_or_rejects_shoe_edits(world):
    """Shoe edits go to generation in fix mode and reject the plan in strict mode."""
    plan = {"targets": [{"attr": "shoe type", "value": "sandals", "rule": "A", "n": 2},
                        {"attr": "bottom type", "value": "Jeans", "rule": "a", "from": "pants", "n": 2}]}
    fixed = _policy(world).check_plan(plan)
    assert [t["rule"] for t in fixed["targets"]] == ["B", "A"] and fixed["targets"][1]["value"] == "jeans"
    with pytest.raises(PlanRejected):
        _policy(world, mode="strict").check_plan(plan)


def test_r2_removes_test_identities(world):
    """The test identity is removed from the pool and refused at use time."""
    policy = _policy(world)
    assert len(policy.pool) == 39 and all(r["person_key"] != TEST_KEY for r in policy.pool)
    with pytest.raises(RuntimeError):
        policy.assert_source_allowed(world["pool"][0])


def test_r3_realistic_colors(world):
    """Pink jeans become a color real jeans have; an explicit color target is kept; rule A leaves the rest alone."""
    policy = _policy(world)
    assert set(policy.realistic_colors("bottom type", "jeans")) == {"blue"}
    req = {"top outer color": "purple", "top outer type": "hoodie", "bottom color": "pink", "bottom type": "jeans",
           "shoe color": "white", "shoe type": "sneakers", "viewpoint": "front view"}
    policy.fix_colors(req, random.Random(0), fixed=frozenset({"bottom type"}), only={"bottom type"})
    assert req["bottom color"] == "blue" and req["top outer color"] == "purple"
    req["bottom color"] = "pink"
    policy.fix_colors(req, random.Random(0), fixed=frozenset({"bottom color"}))
    assert req["bottom color"] == "pink"


# ---------------------------------------------------------------------------------------------------- engine


def test_seeds_never_overlap():
    """Per-sample seeds are distinct across targets for large n (the old t*100 + k scheme overlapped at n > 100)."""
    seeds = {sample_seed(1, t, k) for t in range(3) for k in range(500)}
    assert len(seeds) == 1500


def test_edit_jobs_use_from_and_one_attribute_prompt(world, tmp_path):
    """Rule A picks only 'from' sources (no test identity) and the prompt changes one attribute."""
    editor = FakeEditor()
    engine = _engine(world, tmp_path / "run", editor=editor)
    jobs = engine.jobs({"targets": [{"attr": "bottom type", "value": "jeans", "rule": "A", "from": "pants", "n": 5}]})
    assert all(j["source"]["image_attributes"]["bottom type"] == "pants" for j in jobs)
    assert all(j["source"]["person_key"] != TEST_KEY for j in jobs)
    rec = engine.process(jobs[0])
    assert rec["status"] == "kept" and rec["requested"]["bottom color"] == "blue"       # R3: black jeans are not real
    assert editor.prompts[0].startswith("Change the person's pants to blue denim jeans")
    out = PIL.open(tmp_path / "run" / rec["image"])
    assert out.size == (64, 160)                                                       # back to the source crop size


def test_generation_uses_real_outfit_and_person(world, tmp_path):
    """Rule B copies a real outfit with the target value and describes a person; scenes are downscaled."""
    gen = FakeGenerator()
    engine = _engine(world, tmp_path / "run", generator=gen)
    rec = engine.process(engine.jobs({"targets": [{"attr": "bottom type", "value": "jeans", "rule": "B", "n": 1}]})[0])
    assert rec["status"] == "kept" and rec["requested"]["bottom color"] == "blue"
    assert "The pedestrian is" in gen.prompts[0] and "denim fabric texture" in gen.prompts[0]
    assert PIL.open(tmp_path / "run" / rec["image"]).height == 256


def test_verifier_drops_unconfirmed_targets(world, tmp_path):
    """With a verifier, a sample whose target is not confirmed is dropped and saved to rejected/."""
    engine = _engine(world, tmp_path / "run", verify="endpoint", verifier=FakeVerifier())
    plan = {"targets": [{"attr": "bottom type", "value": "jeans", "rule": "A", "from": "pants", "n": 6}]}
    records = engine.run(plan)
    assert [r["status"] for r in records].count("dropped") == 2
    assert len(list((tmp_path / "run" / "rejected").iterdir())) == 2


def test_resume_skips_done_samples(world, tmp_path):
    """A second run of the same plan does nothing new."""
    plan = {"targets": [{"attr": "bottom type", "value": "jeans", "rule": "A", "from": "pants", "n": 3}]}
    editor = FakeEditor()
    _engine(world, tmp_path / "run", editor=editor).run(plan)
    _engine(world, tmp_path / "run", editor=editor).run(plan)
    assert len(editor.prompts) == 3


# ---------------------------------------------------------------------------------------------------- pool, export, method


def _rows(world):
    """Manifest rows of the world's pool crops (the first is of the protected identity), two captions per image."""
    rows = []
    for i, rec in enumerate(world["pool"]):
        ids = world["vocab"].encode(rec["image_attributes"])
        for caption in ("a", "b"):
            rows.append({"sample_id": f"s{i}{caption}", "file_name": Path(rec["image"]).name, "identity": rec["person_key"],
                         "caption": caption, "image_attr_values": ids, "image_accessory_ids": rec["image_accessory_ids"]})
    return rows


def test_the_pool_is_built_from_manifest_rows(world):
    """One record per image, protected identities and short crops left out, attributes decoded with the vocabulary."""
    rows = _rows(world)
    pool = build_pool(rows, world["tmp"] / "crops", world["vocab"], {TEST_KEY}, min_height=120)
    assert len(pool) == 39 and all(r["person_key"] != TEST_KEY for r in pool)
    assert pool[0]["image_attributes"]["bottom type"] == "pants" and pool[0]["image_accessories"] == ["red bag"]
    assert build_pool(rows, world["tmp"] / "crops", world["vocab"], (), min_height=161) == []


def _run_and_export(world, out):
    plan = {"plan_id": "astra-test", "targets": [
        {"attr": "bottom type", "value": "jeans", "rule": "A", "from": "pants", "n": 3},
        {"attr": "shoe type", "value": "boots", "rule": "A", "n": 2}]}
    policy = _policy(world)
    plan = policy.check_plan(plan)
    engine = Engine(world["vocab"], policy, out, FakeEditor(), FakeGenerator(), None, seed=3, workers=2, verify="none")
    records = engine.run(plan)
    rows = write_dataset(out, records, world["vocab"])
    report = write_report(out, plan, policy.report(), records, "done", [])
    return rows, report


def test_export_is_a_khai_dataset(world, tmp_path):
    """Manifest rows name images that exist, carry provenance, vocabularies are byte copies, one report line per target."""
    out = tmp_path / "run"
    rows, report = _run_and_export(world, out)
    assert rows == 15                                                   # 5 kept images x 3 captions
    manifest = [json.loads(line) for line in (out / "annotations.jsonl").read_text().splitlines()]
    assert len(manifest) == 15 and len({m["sample_id"] for m in manifest}) == 15
    for row in manifest:
        assert (out / "images" / row["file_name"]).is_file()
        assert len(row["image_attr_values"]) == 7 and len(row["text_attr_values"]) == 7
        assert row["source"] == "augment" and row["verified"] is False and row["rule"] in ("A", "B")
    assert (out / "attribute_vocab.json").read_bytes() == (world["meta"] / "attribute_vocab.json").read_bytes()
    assert report["plan_id"] == "astra-test"
    assert [t["rule"] for t in report["targets"]] == ["A", "B"]          # boots rerouted to generation (R1)
    assert any(f["rule"] == "R1" and f["action"] == "rerouted" for f in report["policy_findings"])


def test_prompt_templates():
    """Grammar and garment wording in the fixed templates."""
    values = {"top outer color": "orange", "top outer type": "hoodie", "bottom color": "blue", "bottom type": "jeans",
              "shoe color": "black", "shoe type": "boots", "viewpoint": "side view"}
    text = prompts.generation_prompt(values, "The pedestrian is an average man.")
    assert "an orange hoodie" in text and "seen from the side" in text and "cover the ankle" in text
    assert "  " not in text


HOST = "datagen.example.com"
PARAMS = {**defaults.method_params("augment", "guided_augment"), "workers": 2, "verify": "none", "allowed_hosts": [HOST],
          "edit_urls": [f"https://{HOST}/edit"], "generate_urls": [f"https://{HOST}/gen"], "allow_image_egress": True}


def _report():
    failure = lambda rank, slice_: {"kind": "attribute.violation", "rank": rank, "slice": slice_}   # noqa: E731
    return {"model": "m", "failures": [failure(2, "shoe type=boots"), failure(1, "bottom type=jeans"),
                                       failure(3, "viewpoint=back view"), failure(4, "hat=red"),
                                       {"kind": "slice", "rank": 0, "slice": "bottom type=skirt"}]}


def test_a_plan_is_made_from_the_gap_report(world):
    """Highest rank first, only attribute violations, viewpoint and unknown attributes skipped and named."""
    plan, notes = plan_from_report(_report(), world["vocab"], 5, 7)
    assert plan["targets"] == [{"attr": "bottom type", "value": "jeans", "n": 7}, {"attr": "shoe type", "value": "boots", "n": 7}]
    assert len(notes) == 2 and plan_from_report(_report(), world["vocab"], 1, 7)[0]["targets"][0]["value"] == "jeans"
    assert len(plan_from_report(_report(), world["vocab"], 1, 7)[0]["targets"]) == 1


class _Method(GuidedAugment):
    """The method with fake editor, generator and verifier instead of HTTP."""

    clients = None

    def _clients(self):
        return self.clients


def _request(world, tmp_path, **extra):
    return {"vocab_dir": str(world["meta"]), "pool": {"rows": _rows(world), "images": str(world["tmp"] / "crops")},
            "output": str(tmp_path / "out"), "protected_identities": [TEST_KEY], **extra}


def _method(editor=None, generator=None, **params):
    method = _Method({**PARAMS, **params})
    editor, generator = editor or FakeEditor(), generator or FakeGenerator()
    verifier = FakeVerifier()
    editor.endpoint = generator.endpoint = verifier.endpoint = type("E", (), {"require": lambda self, what: None})()
    method.clients = (editor, generator, verifier)
    return method


def test_the_method_makes_a_dataset_from_a_gap_report(world, tmp_path):
    """End to end with fakes: report -> plan -> samples -> dataset + run report, protected identity never a source."""
    editor, generator = FakeEditor(), FakeGenerator()
    result = _method(editor, generator, samples_per_target=4).run(_request(world, tmp_path, report=_report()), None)
    out = tmp_path / "out"
    assert result["status"] == "done" and result["kept"] == 8 and result["rows"] == 24
    assert result["dataset"] == {"manifest": str(out / "annotations.jsonl"), "images": str(out / "images")}
    report = json.loads((out / "run_report.json").read_text())
    assert [t["target_value"] for t in report["targets"]] == ["jeans", "boots"]
    assert any("verify=none" in note for note in report["notes"]) and len(editor.prompts) == 4 and len(generator.prompts) == 4
    assert all(json.loads(line)["identity"].startswith("augment__") for line in (out / "annotations.jsonl").read_text().splitlines())


def test_a_rejected_plan_is_reported_and_raises(world, tmp_path):
    """The run report records why; nothing is made."""
    plan = {"targets": [{"attr": "bottom type", "value": "denim", "n": 1}]}
    with pytest.raises(ValueError, match="rejected"):
        _method().run(_request(world, tmp_path, plan=plan), None)
    assert json.loads((tmp_path / "out" / "run_report.json").read_text())["status"] == "rejected"
    assert not (tmp_path / "out" / "annotations.jsonl").exists()


def test_images_never_leave_without_the_jobs_permission(world, tmp_path):
    """Rule A and verify=endpoint send images: refused before any call when allow_image_egress is false."""
    editor = FakeEditor()
    plan = {"targets": [{"attr": "bottom type", "value": "jeans", "rule": "A", "n": 1}]}
    with pytest.raises(ValueError, match="allow_image_egress"):
        _method(editor, allow_image_egress=False).run(_request(world, tmp_path, plan=plan), None)
    with pytest.raises(ValueError, match="allow_image_egress"):
        _method(verify="endpoint", allow_image_egress=False).run(
            _request(world, tmp_path, plan={"targets": [{"attr": "bottom type", "value": "jeans", "rule": "B", "n": 1}]}), None)
    assert editor.prompts == []


def test_a_method_without_a_plan_or_report_is_an_error(world, tmp_path):
    with pytest.raises(ValueError, match="plan or a gap report"):
        _method().run(_request(world, tmp_path), None)


def test_endpoints_must_be_https_and_allowlisted():
    with pytest.raises(EndpointError, match="https"):
        Endpoint.checked(["http://datagen.example.com"], "T", [HOST], "editor")
    with pytest.raises(EndpointError, match="allowed_hosts"):
        Endpoint.checked(["https://evil.example.org"], "T", [HOST], "editor")
    assert Endpoint.checked([f"https://{HOST.upper()}/x/"], "T", [HOST], "editor").urls == (f"https://{HOST.upper()}/x",)


def test_the_token_comes_from_the_named_variable_and_is_not_in_errors(monkeypatch):
    """The bearer token is read at request time from the Job's variable; a failure message does not contain it."""
    monkeypatch.setenv("MY_TOKEN", "s3cret-token")
    endpoint = Endpoint.checked([f"https://{HOST}"], "MY_TOKEN", [HOST], "editor")
    assert endpoint.token == "s3cret-token"
    seen = {}

    def refuse(self, req, timeout=None):
        seen["auth"] = req.get_header("Authorization")
        raise urllib.error.URLError("unreachable")

    monkeypatch.setattr(clients._OPENER, "open", refuse.__get__(clients._OPENER))
    with pytest.raises(EndpointError) as error:
        clients.request("POST", f"https://{HOST}/x", token=endpoint.token, retries=0)
    assert seen["auth"] == "Bearer s3cret-token" and "s3cret-token" not in str(error.value)


def test_a_redirect_is_never_followed():
    """A redirect could carry the token to another host."""
    handler = clients._NoRedirect()
    req = urllib.request.Request(f"https://{HOST}/x")
    with pytest.raises(urllib.error.HTTPError, match="refused"):
        handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example.org/")


def test_the_shipped_defaults_are_valid_and_closed():
    """The defaults pass the params model, expose no endpoint and send no image."""
    params = defaults.method_params("augment", "guided_augment")
    assert params["edit_urls"] == params["generate_urls"] == params["allowed_hosts"] == [] and params["allow_image_egress"] is False
