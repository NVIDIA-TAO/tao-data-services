# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A thin client of the Astra VLM (OpenAI Responses API) that checks attribute claims on a (reference, retrieved) image pair.

Standard library only (urllib; PIL is imported when an image is first sent). Every setting is a gap_analysis.astra_attribute
param of the Job; the API key is read from the environment variable the Job names (``api_key_env``) and is never written
to disk, logged or put in a cache key. Verdicts are appended to a JSONL cache, so an interrupted analysis resumes
without paying for the same call twice; images are not stored, only the model's answers.
"""
import base64
import hashlib
import io
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROMPT = """You are checking a person-retrieval result.

Description of the person we were searching for:
"{caption}"

Image A is the reference photo (the correct match for the description).
Image B is the photo that a retrieval model returned as its best match.

For each numbered claim below, decide whether it is clearly visible and true in
Image A and in Image B. Answer true or false. Answer null only if the image does
not let you tell (for example the body part is not visible or too small).

Claims:
{claims}

Reply with JSON only, no other text, in exactly this shape:
{{"claims": [{{"id": 1, "a": true, "b": false}}]}}
"""
RETRY_STATUS = (408, 409, 429, 500, 502, 503, 504)   # other 4xx will not fix themselves


class AstraError(RuntimeError):
    """A configuration problem or an unrecoverable API failure."""


def image_data_url(path: str, side: int) -> str:
    """The image at ``path`` shrunk to ``side`` pixels (longest side) as a base64 JPEG data URL."""
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((side, side))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def extract_text(payload: Mapping[str, Any]) -> str:
    """The assistant text of a Responses API payload (reasoning items skipped)."""
    if isinstance(payload.get("output_text"), str):
        return payload["output_text"]
    parts = []
    for item in payload.get("output") or []:
        if item.get("type") == "message":
            parts += [chunk["text"] for chunk in item.get("content") or []
                      if chunk.get("type") in ("output_text", "text") and chunk.get("text")]
    return "".join(parts)


def parse_verdicts(text: str, count: int) -> list[dict[str, bool | None]]:
    """One ``{"a", "b"}`` per claim (1-based ids in the reply). A malformed answer is ``None``, so it is left out of the
    statistics instead of counting as a confirmation.
    """
    verdicts = [{"a": None, "b": None} for _ in range(count)]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return verdicts
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return verdicts
    for item in data.get("claims") or [] if isinstance(data, dict) else []:
        try:
            index = int(item.get("id")) - 1
        except (AttributeError, TypeError, ValueError):
            continue
        if 0 <= index < count:
            verdicts[index] = {key: item[key] if isinstance(item.get(key), bool) else None for key in ("a", "b")}
    return verdicts


class AstraClient:
    """Verifies attribute claims for a (reference image, retrieved image) pair."""

    def __init__(self, params: Mapping[str, Any], cache_path: str | Path | None = None, seed_cache: str | Path | None = None,
                 api_key: str | None = None) -> None:
        """``params``: the Job's ``gap_analysis.astra_attribute`` params. ``cache_path``: the JSONL verdict cache (kept
        across runs); ``seed_cache``: a read-only earlier cache of the same plan (copied into ``cache_path``).
        """
        self.api_key = os.environ.get(params["api_key_env"], "") if api_key is None else api_key
        self.base_url = str(params["base_url"]).rstrip("/")
        self.model, self.max_output = params["model"], params["max_output_tokens"]
        self.timeout, self.image_side = params["timeout_s"], params["image_side"]
        self.cache_path = Path(cache_path) if cache_path else None
        self.key_name = params["api_key_env"]
        self.calls_made = self.cache_hits = 0
        self._cache, self._lock = {}, threading.Lock()
        self._load(self.cache_path)
        if seed_cache and Path(seed_cache).is_file():
            known = set(self._cache)
            self._load(Path(seed_cache))
            fresh = [{"key": key, "verdicts": self._cache[key]} for key in self._cache if key not in known]
            if fresh and self.cache_path:
                self._append(fresh)

    def _load(self, path: Path | None) -> None:
        """Read the cache lines of ``path`` that are not known yet."""
        if path and path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._cache.setdefault(row["key"], row["verdicts"])

    def _append(self, rows: Sequence[Mapping[str, Any]]) -> None:
        """Append ``rows`` to the cache file."""
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)

    def require_key(self) -> None:
        """Raises ``AstraError`` when no API key is available."""
        if not self.api_key:
            raise AstraError(f"{self.key_name} is not set: export it, or run the analysis with verify=false (metadata only)")

    def cache_key(self, caption: str, claims: Sequence[str], reference_id: str, retrieved_id: str) -> str:
        """A stable key of the inputs (the model name included, the API key excluded)."""
        blob = json.dumps([self.model, caption, list(claims), reference_id, retrieved_id], ensure_ascii=False)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()

    @staticmethod
    def build_prompt(caption: str, claims: Sequence[str]) -> str:
        """The prompt of one verification."""
        return PROMPT.format(caption=caption, claims="\n".join(f"{n}. {claim}" for n, claim in enumerate(claims, 1)))

    def _post(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """One request to the Responses API (TLS verification on; ``SSL_CERT_FILE`` selects an internal CA bundle)."""
        request = urllib.request.Request(f"{self.base_url}/responses", data=json.dumps(body).encode("utf-8"), method="POST",
                                         headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def verify(self, caption: str, claims: Sequence[str], reference_image: str, retrieved_image: str,
               reference_id: str, retrieved_id: str, retries: int = 5) -> list[dict[str, bool | None]]:
        """One ``{"a", "b"}`` per claim: ``a`` = the claim holds in the reference image, ``b`` = in the retrieved one."""
        key = self.cache_key(caption, claims, reference_id, retrieved_id)
        with self._lock:
            if key in self._cache:
                self.cache_hits += 1
                return self._cache[key]
        self.require_key()
        body = {"model": self.model, "max_output_tokens": self.max_output, "input": [{"role": "user", "content": [
            {"type": "input_text", "text": self.build_prompt(caption, claims)},
            {"type": "input_text", "text": "Image A (reference):"},
            {"type": "input_image", "image_url": image_data_url(reference_image, self.image_side)},
            {"type": "input_text", "text": "Image B (retrieved):"},
            {"type": "input_image", "image_url": image_data_url(retrieved_image, self.image_side)}]}]}
        error = None
        for attempt in range(retries):
            try:
                verdicts = parse_verdicts(extract_text(self._post(body)), len(claims))
                break
            except urllib.error.HTTPError as exc:
                error = AstraError(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}")
                if exc.code not in RETRY_STATUS:
                    raise error from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                error = exc
            time.sleep(min(60.0, 2.0 ** attempt) + random.random())
        else:
            raise AstraError(f"Astra call failed after {retries} attempts: {error}")
        with self._lock:
            self.calls_made += 1
            self._cache[key] = verdicts
            if self.cache_path:
                self._append([{"key": key, "caption": caption, "claims": list(claims), "verdicts": verdicts}])
        return verdicts
