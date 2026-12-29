# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The steps of ``gap_analysis.astra_discover``: failure types a VLM (Astra) defines itself.

Which queries fail is decided as in ``astra_attribute`` (``failure_records``: the top-1 image violates an attribute the
query asks for); no failure group of the task is used to sample the failures or to name the types. From a stratified
random sample of the failing queries (round-robin over dataset / query type):

1. describe     one call per sampled query, with the reference image (the best-ranked correct one) and the retrieved
                top-1: a short free label, one sentence, a cause (``model_error``, ``label_error``, ``unclear``) and visual
                factors;
2. consolidate  one text-only call merges the free labels into ``min_types``..``max_types`` failure types, each with a
                definition (the first round only: a later round reuses the taxonomy its previous ledger carries, so the
                types keep their names across rounds, plus ``NEW`` for a failure that fits none of them);
3. assign       text-only calls in batches put every described query into one type (``OTHER``: none fits);
4. aggregate    per type: count, stratum-weighted share, estimated failures in the whole set, causes, factors, the
                attribute groups its queries violate (``task_groups``), examples and an action: ``mine``, or for a person
                ``review_labels`` (label errors reach ``label_share_for_review``) / ``check_visibility`` (unclear answers
                reach ``unclear_share``).

Every call goes through ``AstraClient`` (its retries, its rate-limit handling, no key in a cache key or on disk); the
replies are cached by their prompt and image ids, so an interrupted analysis resumes without paying twice. An empty
reply is an error, never cached. Adapted from the GAP skill's ``discover`` mode (DESIGN.md section 10 there).
"""
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from khai_data_services.ops.methods.gap_analysis.astra.astra_client import MAX_RETRIES, AstraClient, AstraError, image_data_url

PROMPT_VERSION = "astra-discover-v1"   # part of the cache key: a reply to another prompt is never reused
CAUSES = ("model_error", "label_error", "unclear")
FACTORS = ("small", "occluded", "truncated", "blurry", "dark", "crowded", "unusual_view", "similar_colors",
           "layered_clothing", "other")
OTHER, NEW = "OTHER", "NEW"           # a described failure that fits no type (first round) / no reused type (later)
TITLE = "person attribute search (text-to-image retrieval)"
VIEWS = (("ground truth", "a reference image that matches the query (the best-ranked correct image)"),
         ("prediction", "the image the model ranked first"))
MAX_TEXT_CHARS = 400


def stratum(record: Mapping[str, Any]) -> str:
    """A failing query's stratum: ``dataset / query type``."""
    dataset, query_type, _ = record["key"]
    return f"{dataset or '-'} / {query_type or '-'}"


def sample_failures(records: Sequence[Mapping[str, Any]], n: int, seed: str) -> list[Mapping[str, Any]]:
    """Up to ``n`` failing records, round-robin over the strata (each stratum shuffled with ``seed``), so a small stratum
    is not drowned by a large one."""
    strata = defaultdict(list)
    for record in sorted((r for r in records if r["failed"]), key=lambda r: r["sample_id"]):
        strata[stratum(record)].append(record)
    rng = random.Random(seed)
    for queue in strata.values():
        rng.shuffle(queue)
    chosen, names = [], sorted(strata)
    while len(chosen) < n and any(strata[name] for name in names):
        for name in names:
            if strata[name] and len(chosen) < n:
                chosen.append(strata[name].pop())
    return chosen


def describe_prompt(caption: str, hint: str = "") -> str:
    """The prompt of one describe call (the two images follow it)."""
    views = "\n".join(f"Image {n} ({role}): {note}" for n, (role, note) in enumerate(VIEWS, 1))
    return (f"TASK: describe\nYou are reviewing one failure of a {TITLE} model.\n{views}\nContext: {caption}\n"
            + (f"Note: {hint}\n" if hint else "") +
            "\nLook at the images and say what the model got wrong.\n"
            "- label: a short, general name for this kind of failure (2-6 words) that could apply to other samples too "
            "(for example \"confuses dark colours\", not \"blue shirt\")\n"
            "- what_went_wrong: one sentence about this sample\n"
            "- cause: model_error if the prediction is really wrong; label_error if the ground truth or the prediction's "
            "annotation looks wrong (the prediction may actually be fine); unclear if you cannot tell\n"
            f"- factors: visual factors that make it hard, chosen only from: {', '.join(FACTORS)} ([] if none)\n\n"
            'Reply with JSON only, no other text: {"label": "...", "what_went_wrong": "...", "cause": "model_error", "factors": []}')


def _json(text: str) -> dict[str, Any]:
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start:end + 1]) if 0 <= start < end else {}
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def parse_description(text: str) -> dict[str, Any]:
    """``{"label", "what_went_wrong", "cause", "factors", "parsed"}``; an unusable reply keeps ``parsed`` false and the cause
    ``unclear``, so it never counts as a model error."""
    data = _json(text)
    label = " ".join(str(data.get("label") or "").lower().split())[:80] or "unclear failure"
    factors = data.get("factors") if isinstance(data.get("factors"), list) else []
    return {"label": label, "what_went_wrong": str(data.get("what_went_wrong") or "")[:MAX_TEXT_CHARS],
            "cause": data.get("cause") if data.get("cause") in CAUSES else "unclear",
            "factors": [f for f in factors if f in FACTORS], "parsed": bool(data)}


def consolidate_prompt(label_counts: Sequence[tuple[str, int]], examples: Mapping[str, str], n: int, min_types: int,
                       max_types: int) -> str:
    """The prompt that merges the free labels into failure types."""
    lines = "\n".join(f'- "{label}" ({count}): {examples[label]}' for label, count in label_counts)
    return (f"TASK: consolidate\nBelow are short failure labels written for {n} failing samples of a {TITLE} model, "
            "with how often each label was used and one example sentence.\n\n"
            f"Group them into between {min_types} and {max_types} failure types. A type must be specific enough to act on, "
            "general enough to cover several labels, and defined so that a reviewer could decide whether a new failure "
            "belongs to it. Do not make a type that only one rare label uses; labels that fit no type go to a type named "
            "\"Other\".\n\nLabels:\n" + lines + "\n\n"
            'Reply with JSON only, no other text: {"types": [{"id": "T1", "name": "...", "definition": "...", "labels": ["..."]}]}')


def parse_taxonomy(text: str) -> list[dict[str, Any]]:
    """The failure types of a consolidation reply (``Other`` is implicit and dropped). ``ValueError`` when it has none."""
    types, seen = [], set()
    for n, entry in enumerate(_json(text).get("types") or [], 1):
        if not isinstance(entry, dict) or not str(entry.get("name") or "").strip():
            continue
        name = str(entry["name"]).strip()
        if name.lower() == "other":
            continue
        type_id = str(entry.get("id") or f"T{n}").strip().upper()
        if type_id in seen or type_id in (OTHER, NEW):
            type_id = f"T{n}"
        seen.add(type_id)
        types.append({"id": type_id, "name": name, "definition": str(entry.get("definition") or "").strip(),
                      "labels": [str(label).lower() for label in entry.get("labels") or []]})
    if not types:
        raise ValueError("The consolidation reply defines no failure type")
    if len({t["name"] for t in types}) != len(types):
        raise ValueError("The consolidation reply names two failure types alike")
    return types


def assign_prompt(types: Sequence[Mapping[str, Any]], batch: Sequence[Mapping[str, Any]], allow_new: bool) -> str:
    """The prompt that puts each described failure of ``batch`` into one type."""
    listing = "\n".join(f"{t['id']} {t['name']}: {t['definition']}" for t in types)
    extra = f"\n{NEW}: a failure that fits none of the types above" if allow_new else f"\n{OTHER}: a failure that fits none of them"
    rows = "\n".join(f"{d['sample_id']} | {d['label']} | {d['what_went_wrong']}" for d in batch)
    return (f"TASK: assign\nFailure types:\n{listing}{extra}\n\nFor each failure below (id | label | what went wrong), "
            "choose the one type it belongs to.\n" + rows + "\n\n"
            'Reply with JSON only, no other text: {"assignments": [{"id": "<id>", "type": "T1"}]}')


def parse_assign(text: str, valid: set[str], ids: set[str]) -> dict[str, str]:
    """``{id: type id}`` for each of ``ids``; an id the reply leaves out or puts in an unknown type is ``OTHER``."""
    got = {}
    for item in _json(text).get("assignments") or []:
        if isinstance(item, dict) and item.get("id") in ids:
            type_id = str(item.get("type") or "").strip().upper()
            got[item["id"]] = type_id if type_id in valid else OTHER
    return {key: got.get(key, OTHER) for key in ids}


def _text(text: str) -> str:
    """A reply's text; an empty one (a reasoning model that spent its whole output budget) is an error, never cached."""
    if not text.strip():
        raise AstraError("The VLM returned an empty reply (raise text_max_output_tokens for a reasoning model)")
    return text


class DiscoverClient(AstraClient):
    """``AstraClient`` for the describe, consolidate and assign calls: free-text replies, cached by their prompt and image
    ids in their own JSONL file (``{"key", "text"}`` rows), the retries and rate-limit handling of ``AstraClient._call``."""

    def __init__(self, params: Mapping[str, Any], cache_path: str | Path | None = None, api_key: str | None = None) -> None:
        super().__init__(params, None, None, api_key)
        self.text_max_output = params["text_max_output_tokens"]
        self.text_cache = Path(cache_path) if cache_path else None
        self._texts: dict[str, str] = {}
        if self.text_cache and self.text_cache.is_file():
            for line in self.text_cache.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if str(row.get("text") or "").strip():
                        self._texts.setdefault(row["key"], row["text"])

    def text_key(self, prompt: str, image_ids: Sequence[str]) -> str:
        """A stable key of a call's inputs (the model and prompt version included, the API key excluded)."""
        blob = json.dumps([self.model, PROMPT_VERSION, prompt, list(image_ids)], ensure_ascii=False)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()

    def ask(self, prompt: str, images: Sequence[tuple[str, str, str]] = (), long: bool = False, what: str = "discover",
            max_retries: int = MAX_RETRIES) -> str:
        """The reply text to ``prompt`` with ``images`` (``(label, path, image id)``; none: a text-only call). ``long`` uses
        ``text_max_output_tokens``, else ``max_output_tokens``."""
        key = self.text_key(prompt, [image_id for _, _, image_id in images])
        with self._lock:
            if key in self._texts:
                self.cache_hits += 1
                return self._texts[key]
        content = [{"type": "input_text", "text": prompt}]
        for label, path, _ in images:
            content += [{"type": "input_text", "text": label},
                        {"type": "input_image", "image_url": image_data_url(path, self.image_side), "detail": "auto"}]
        body = {"model": self.model, "max_output_tokens": self.text_max_output if long else self.max_output,
                "input": [{"role": "user", "content": content}]}
        text = self._call(body, _text, what, max_retries)
        with self._lock:
            self.calls_made += 1
            self._texts[key] = text
            if self.text_cache:
                self.text_cache.parent.mkdir(parents=True, exist_ok=True)
                with self.text_cache.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"key": key, "text": text}, ensure_ascii=False) + "\n")
        return text


def action_of(causes: Mapping[str, int], n: int, params: Mapping[str, Any]) -> str:
    """A type's action: ``check_visibility`` when its unclear answers reach ``unclear_share``, ``review_labels`` when its
    label errors reach ``label_share_for_review``, else ``mine``."""
    if n and causes["unclear"] / n >= params["unclear_share"]:
        return "check_visibility"
    if n and causes["label_error"] / n >= params["label_share_for_review"]:
        return "review_labels"
    return "mine"


def aggregate(described: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]], names: Mapping[str, Mapping[str, Any]],
              params: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row per type that described queries fell into, ``OTHER`` and ``NEW`` last. The sample is spread evenly over the
    strata, so a small stratum is over-sampled: ``share`` and ``estimated_failures`` weight each described query by
    (failing queries in its stratum) / (described queries of that stratum); ``count`` and ``share_unweighted`` are raw.
    ``priority`` is the estimated failures times the weighted share of model errors."""
    failing = [r for r in records if r["failed"]]
    population = Counter(stratum(r) for r in failing)
    picked = Counter(d["stratum"] for d in described)
    weight = {name: population[name] / picked[name] for name in picked}
    total = sum(weight[d["stratum"]] for d in described) or 1.0
    violated = {r["sample_id"]: r["violated"] for r in records}
    members = defaultdict(list)
    for d in described:
        members[d["type"]].append(d)
    rows = []
    for type_id, group in members.items():
        causes = Counter(d["cause"] for d in group)
        mass = sum(weight[d["stratum"]] for d in group)
        share = mass / total
        model_share = sum(weight[d["stratum"]] for d in group if d["cause"] == "model_error") / max(mass, 1e-12)
        estimated = round(share * len(failing))
        groups = Counter(f"{name}={value}" for d in group for name, value in violated.get(d["sample_id"], ()))
        rows.append({"id": type_id, "name": names[type_id]["name"], "definition": names[type_id]["definition"],
                     "count": len(group), "share": share, "share_unweighted": len(group) / max(1, len(described)),
                     "estimated_failures": estimated, "causes": {cause: causes[cause] for cause in CAUSES},
                     "factors": dict(Counter(f for d in group for f in d["factors"]).most_common()),
                     "task_groups": dict(groups.most_common(8)), "strata": dict(Counter(d["stratum"] for d in group).most_common(6)),
                     "labels": dict(Counter(d["label"] for d in group).most_common(8)),
                     "examples": [{"sample_id": d["sample_id"], "what_went_wrong": d["what_went_wrong"]}
                                  for d in group[:params["examples_per_type"]]],
                     "described_ids": [d["sample_id"] for d in group], "action": action_of(causes, len(group), params),
                     "priority": estimated * model_share})
    rows.sort(key=lambda r: (r["id"] in (OTHER, NEW), -r["priority"], -r["count"], r["name"]))
    return rows


def mining_queries(row: Mapping[str, Any], records: Sequence[Mapping[str, Any]], params: Mapping[str, Any]) -> list[str]:
    """The failing queries reported for a type (what ``mine`` searches from): its described queries, then the other failing
    queries that violate one of its ``task_groups_per_type`` most frequent attribute groups (hardest first, then by id),
    at most ``rows_per_type``. The second part is an approximation: only the described queries were typed."""
    main = {tuple(label.split("=", 1)) for label in list(row["task_groups"])[:params["task_groups_per_type"]]}
    ids = list(dict.fromkeys(row["described_ids"]))
    seen = set(ids)
    others = sorted((r for r in records if r["failed"] and r["sample_id"] not in seen and main & set(r["violated"])),
                    key=lambda r: (-r["hardness"], r["sample_id"]))
    ids += [r["sample_id"] for r in others]
    return ids[:params["rows_per_type"]]
