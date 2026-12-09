# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the kept samples as a khai dataset, plus ``run_report.json`` for the planner.

Layout (a khai manifest and its images folder, one row per caption like a training manifest)::

    OUT/images/<sample_id>.jpg       one file per kept image (written by the engine)
    OUT/annotations.jsonl            sample_id, file_name, identity, caption, query_type, image/text attribute values, ...
    OUT/attribute_vocab.json         byte copy of the source vocabulary (a dataset mixing the two must share ids)
    OUT/accessory_vocab.json         idem
    OUT/run_report.json              per target: attempts, kept, dropped, errors, yield, time, drop reasons, policy findings

Every row carries its provenance (``source``, ``rule``, ``target_attr``, ``target_value``, ``verified``) so mining and
evaluation can tell generated samples from real ones.
"""
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from khai_data_services.ops.methods.augment.generation.vocab import MISSING, Vocab

REPORT_VERSION = 1
MANIFEST = "annotations.jsonl"
REPORT = "run_report.json"
SOURCE = "augment"


def write_dataset(out_dir: str | Path, records: Sequence[dict[str, Any]], vocab: Vocab) -> int:
    """Write the manifest from the engine's kept records; returns the number of rows."""
    out, rows = Path(out_dir), []
    for rec in records:
        if rec.get("status") != "kept":
            continue
        image_ids = [MISSING if rec["label"][a] is None else vocab.value_id(a, rec["label"][a]) for a in vocab.attrs]
        accessory_ids = sorted(rec.get("accessory_ids", []))
        file_name = Path(rec["image"]).name
        for cap in rec["captions"]:
            rows.append({
                "sample_id": f"{rec['sample_id']}_{cap['query_type']}", "file_name": file_name,
                "identity": f"{SOURCE}__{rec['sample_id']}", "caption": cap["caption"], "query_type": cap["query_type"],
                "image_attr_values": image_ids, "text_attr_values": cap["text_attr_values"],
                # Like a real export: the full accessory list on hard queries only; rule B images have none labelled.
                "image_accessory_ids": accessory_ids,
                "text_accessory_ids": accessory_ids if cap["text_accessories"] else [],
                "source": SOURCE, "rule": rec["rule"], "target_attr": rec["target_attr"],
                "target_value": rec["target_value"], "verified": rec.get("verified_by") != "none",
            })
    (out / MANIFEST).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    for source in (vocab.attribute_path, vocab.accessory_path):
        if source:
            shutil.copyfile(source, out / Path(source).name)
    return len(rows)


def write_report(out_dir: str | Path, plan: dict[str, Any], findings: Sequence[dict[str, Any]], records: Sequence[dict[str, Any]],
                 status: str, notes: Sequence[str]) -> dict[str, Any]:
    """``run_report.json``: what happened to each target of the plan (machine-readable)."""
    per: dict[int, dict[str, Any]] = {}
    for rec in records:
        target = per.setdefault(rec["target_index"], {
            "target_index": rec["target_index"], "target_attr": rec["target_attr"], "target_value": rec["target_value"],
            "rule": rec["rule"], "attempts": 0, "kept": 0, "dropped": 0, "error": 0, "seconds_total": 0.0, "reasons": {}})
        target["attempts"] += 1
        target[rec["status"]] = target.get(rec["status"], 0) + 1
        target["seconds_total"] = round(target["seconds_total"] + rec.get("seconds", 0), 1)
        if rec.get("reason"):
            reason = rec["reason"][:160]
            target["reasons"][reason] = target["reasons"].get(reason, 0) + 1
    for target in per.values():
        target["yield"] = round(target["kept"] / target["attempts"], 3) if target["attempts"] else None
    report = {"report_version": REPORT_VERSION, "plan_id": plan.get("plan_id"), "status": status,
              "policy_findings": list(findings), "notes": list(notes), "targets": [per[k] for k in sorted(per)],
              "outputs": {"manifest": MANIFEST, "images": "images", "run_manifest": "manifest.jsonl"}}
    (Path(out_dir) / REPORT).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
