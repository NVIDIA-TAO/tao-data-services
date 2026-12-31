# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A thin client of the Astra VLM (OpenAI Responses API) that checks attribute claims on a (reference, retrieved) image pair.

Standard library only (urllib; PIL is imported when an image is first sent). Every setting is a gap_analysis.astra_attribute
param of the Job; the API key is read from the environment variable the Job names (``api_key_env``) and is never written
to disk, logged or put in a cache key. An empty or unset key is an endpoint that needs none (khai gives a Job no key
for such an endpoint): its requests carry no ``Authorization`` header, and an endpoint that wants one refuses the first
call (HTTP 401 or 403, not retried). Verdicts are appended to a JSONL cache, so an interrupted analysis resumes
without paying for the same call twice; images are not stored, only the model's answers. Each image names its ``detail``
("auto", the API's default), which the API reference requires: a vLLM build refuses an image without it (HTTP 400).

A call that fails with a status that may fix itself (``RETRY_STATUS``), a timeout, an unreachable endpoint or a connection
dropped once the request was sent (``TRANSIENT_ERRORS``: the endpoint closed it without a reply, reset it, or cut the reply
short) is retried up to ``MAX_RETRIES`` times: after the endpoint's ``Retry-After`` when it sent one (seconds or an HTTP date), else after an
exponential backoff (``backoff_seconds``: 2 s doubled per retry, at most 60 s, half of it jitter). Each retry is logged
(WARNING) and so is the failure that ends them (ERROR). A call still rate-limited (HTTP 429) after its retries, or asked to
wait longer than ``MAX_RETRY_AFTER_SECONDS``, raises ``AstraRateLimited``: the analysis stops, and its plan resumes later.
"""
import base64
import hashlib
import http.client
import io
import json
import logging
import math
import os
import random
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from khai_data_services.ops.methods.gap_analysis.astra import usage

PROMPT_VERSION = "detailed-v1"   # part of the cache key: a verdict cached without a reason is never reused
ISSUES = ("clear", "ambiguous_value", "occluded_or_small", "low_quality", "other")
MAX_REASON_CHARS = 400
PROMPT = """You are checking a person-retrieval result.

Description of the person we were searching for:
"{caption}"

Image A is the reference photo (the correct match for the description).
Image B is the photo that a retrieval model returned as its best match.

For each numbered claim below, decide whether it is clearly visible and true in
Image A and in Image B. Answer true or false. Answer null only if the image does
not let you tell (for example the body part is not visible or too small).
Also give, for that claim only:
- reason: one or two short sentences (at most 40 words): what you see in each image
  for this attribute, and why the model may have confused them.
- issue: the main difficulty, exactly one of "clear" (easy to judge), "ambiguous_value"
  (borderline, for example similar colours or an unclear category), "occluded_or_small"
  (the body part is hidden, cropped or tiny), "low_quality" (blur, dark, overexposed,
  low resolution), "other".

Claims:
{claims}

Reply with JSON only, no other text, in exactly this shape:
{{"claims": [{{"id": 1, "a": true, "b": false, "reason": "...", "issue": "clear"}}]}}
"""
ACTIONS = ("mine", "generate")
ADVICE_PROMPT = """You advise a data-improvement loop for a person-retrieval model.

After every round the loop looks at the weak attribute groups (a group is an attribute and a value, for example
"bottom color=grey"). Between rounds it adds training data, either by mining (retrieving more real images of the group
from an unlabeled pool) or by generating (synthesizing new images of the group, which is costly and is worth it when
mining does not help). For each group below you get its model-error rate in each round, oldest first: the share of the
queries asking for the group whose top-1 image is a model error confirmed by a VLM. Data was added after every round
but the last, so the change shows what the data did.{pool}

Decide for each group which action the loop should take before the next round:
- "mine": the rate fell enough that more real data is working, or there is too little history to tell.
- "generate": the rate fell little or not at all, or rose, so real data is not fixing the group.

Groups:
{groups}

Reply with JSON only, no other text, in exactly this shape (one entry per group, its id as given):
{{"causes": [{{"id": "RC-01", "action": "mine", "reason": "one short sentence"}}]}}
"""
RETRY_STATUS = (408, 409, 429, 500, 502, 503, 504)   # other 4xx will not fix themselves
# Failures that may fix themselves besides an HTTP status: no reply in time, an unreachable endpoint (URLError), a reply that
# is not JSON, and a connection dropped after the request was sent, which urllib does not wrap in URLError
# (http.client.RemoteDisconnected and IncompleteRead are HTTPException; a reset or broken connection is ConnectionError).
# ssl.SSLError raised on its own is not added: what TLS failures are retried is unchanged (one at connect time already
# arrives as URLError, as before).
TRANSIENT_ERRORS = (urllib.error.URLError, TimeoutError, json.JSONDecodeError, http.client.HTTPException, ConnectionError)
RATE_LIMITED_STATUS = 429
MAX_RETRIES = 5                    # retries of one call after its first attempt
BACKOFF_BASE_SECONDS = 2.0         # the wait before the first retry, doubled for each next one ...
BACKOFF_MAX_SECONDS = 60.0         # ... up to this
MAX_RETRY_AFTER_SECONDS = 600.0    # a longer Retry-After ends the retries at once (the plan waits instead)
LOG = logging.getLogger(__name__)


class AstraError(RuntimeError):
    """A configuration problem or an unrecoverable API failure."""


class AstraRateLimited(AstraError):
    """The VLM endpoint still rate-limited a call (HTTP 429) after ``retries`` retries, or asked to wait
    ``retry_after`` seconds, longer than ``MAX_RETRY_AFTER_SECONDS``."""

    def __init__(self, message: str, retries: int, retry_after: float | None) -> None:
        super().__init__(message)
        self.retries, self.retry_after = retries, retry_after


def retry_after_seconds(value: str | None, now: float | None = None) -> float | None:
    """The seconds a ``Retry-After`` header asks to wait: a number of seconds or an HTTP date (a date already past is 0).
    None when it is absent, unreadable or asks for more than a day."""
    if value is None or len(value) > 64 or not value.isascii():
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        try:
            moment = parsedate_to_datetime(value.strip())
        except (TypeError, ValueError, IndexError):
            return None
        if moment is None or moment.tzinfo is None:
            return None
        seconds = max(0.0, moment.timestamp() - (time.time() if now is None else now))
    return seconds if math.isfinite(seconds) and 0 <= seconds <= 86400 else None


def backoff_seconds(retry: int, fraction: float) -> float:
    """The wait before retry ``retry`` (1-based) without a ``Retry-After``: ``BACKOFF_BASE_SECONDS * 2 ** (retry - 1)``, at
    most ``BACKOFF_MAX_SECONDS``, half of it fixed and half scaled by ``fraction`` (0 to 1), so parallel calls spread out."""
    ceiling = min(BACKOFF_MAX_SECONDS, BACKOFF_BASE_SECONDS * 2 ** (retry - 1))
    return ceiling / 2 + ceiling / 2 * min(max(fraction, 0.0), 1.0)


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


def parse_verdicts(text: str, count: int) -> list[dict[str, bool | str | None]]:
    """One ``{"a", "b", "reason", "issue"}`` per claim (1-based ids in the reply). ``a`` and ``b`` are ``None`` for a
    malformed answer, so it is left out of the statistics instead of counting as a confirmation; ``reason`` is ``""`` and
    ``issue`` ``"other"`` when the reply has none (or an issue outside ``ISSUES``).
    """
    verdicts = [{"a": None, "b": None, "reason": "", "issue": "other"} for _ in range(count)]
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
            reason, issue = item.get("reason"), item.get("issue")
            verdicts[index] = {**{key: item[key] if isinstance(item.get(key), bool) else None for key in ("a", "b")},
                               "reason": reason.strip()[:MAX_REASON_CHARS] if isinstance(reason, str) else "",
                               "issue": issue if issue in ISSUES else "other"}
    return verdicts


def parse_advice(text: str, ids: Sequence[str]) -> dict[str, dict[str, str | None]]:
    """``{id: {"action", "reason"}}`` for each of ``ids``: ``action`` is ``None`` (``reason`` ``""``) when the reply has no
    usable answer for the group (not JSON, an unknown id left out, or an action other than ``ACTIONS``), so a malformed
    answer is never read as a choice."""
    advice = {key: {"action": None, "reason": ""} for key in ids}
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return advice
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return advice
    for item in data.get("causes") or [] if isinstance(data, dict) else []:
        if isinstance(item, dict) and item.get("id") in advice and item.get("action") in ACTIONS:
            reason = item.get("reason")
            advice[item["id"]] = {"action": item["action"],
                                  "reason": reason.strip()[:MAX_REASON_CHARS] if isinstance(reason, str) else ""}
    return advice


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
        self.advice_max_output = params["advice_max_output_tokens"]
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

    def cache_key(self, caption: str, claims: Sequence[str], reference_id: str, retrieved_id: str) -> str:
        """A stable key of the inputs (the model name included, the API key excluded)."""
        blob = json.dumps([self.model, PROMPT_VERSION, caption, list(claims), reference_id, retrieved_id], ensure_ascii=False)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()

    @staticmethod
    def build_prompt(caption: str, claims: Sequence[str]) -> str:
        """The prompt of one verification."""
        return PROMPT.format(caption=caption, claims="\n".join(f"{n}. {claim}" for n, claim in enumerate(claims, 1)))

    def _post(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """One request to the Responses API (TLS verification on; ``SSL_CERT_FILE`` selects an internal CA bundle), with the
        key as a bearer token, or without an ``Authorization`` header when the key is empty."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(f"{self.base_url}/responses", data=json.dumps(body).encode("utf-8"), method="POST",
                                         headers=headers)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def verify(self, caption: str, claims: Sequence[str], reference_image: str, retrieved_image: str,
               reference_id: str, retrieved_id: str, max_retries: int = MAX_RETRIES,
               groups: Sequence[str] = ()) -> list[dict[str, bool | str | None]]:
        """One ``{"a", "b", "reason", "issue"}`` per claim: ``a`` = the claim holds in the reference image, ``b`` = in the retrieved one. A failed
        call is retried as the module docstring says; ``AstraRateLimited`` when it is still rate-limited after
        ``max_retries`` retries, ``AstraError`` for any other failure that ends them. ``groups``: the failure groups the
        claims are about (``attribute=value``), which share the call in ``usage``."""
        key = self.cache_key(caption, claims, reference_id, retrieved_id)
        with self._lock:
            if key in self._cache:
                self.cache_hits += 1
                return self._cache[key]
        body = {"model": self.model, "max_output_tokens": self.max_output, "input": [{"role": "user", "content": [
            {"type": "input_text", "text": self.build_prompt(caption, claims)},
            {"type": "input_text", "text": "Image A (reference):"},
            {"type": "input_image", "image_url": image_data_url(reference_image, self.image_side), "detail": "auto"},
            {"type": "input_text", "text": "Image B (retrieved):"},
            {"type": "input_image", "image_url": image_data_url(retrieved_image, self.image_side), "detail": "auto"}]}]}
        verdicts = self._call(body, lambda text: parse_verdicts(text, len(claims)), f"{reference_id} vs {retrieved_id}",
                              max_retries, groups)
        with self._lock:
            self.calls_made += 1
            self._cache[key] = verdicts
            if self.cache_path:
                self._append([{"key": key, "caption": caption, "claims": list(claims), "verdicts": verdicts}])
        return verdicts

    def advise(self, groups: Mapping[str, Mapping[str, Any]], max_retries: int = MAX_RETRIES,
               pool_used: float | None = None) -> dict[str, dict[str, str | None]]:
        """The next action for each group, from its model-error rates by round (a text-only call, no image):
        ``groups`` maps an id to ``{"name", "rates"}``, ``pool_used`` is the share of the mining pool already used (told
        to the VLM as context); the answer is ``parse_advice``'s. Retried like ``verify``."""
        pool = "" if pool_used is None else f"\nSo far {pool_used:.0%} of the pool of real images has been mined."
        lines = "\n".join(f"{key}. {group['name']}: " + ", ".join(f"round {n}: {rate:.3f}" for n, rate in group["rates"])
                          for key, group in groups.items())
        body = {"model": self.model, "max_output_tokens": self.advice_max_output, "input": [{"role": "user", "content": [
            {"type": "input_text", "text": ADVICE_PROMPT.format(groups=lines, pool=pool)}]}]}
        ids = list(groups)
        named = [str(group["name"]) for group in groups.values() if group.get("name")]
        advice = self._call(body, lambda text: parse_advice(text, ids), "advice", max_retries, named)
        with self._lock:
            self.calls_made += 1
        return advice

    def _call(self, body: Mapping[str, Any], parse: Any, pair: str, max_retries: int, groups: Sequence[str] = ()) -> Any:
        """``parse`` of the text one request returns (``pair`` names it in the log), retried as the module docstring says.
        Each request counts in the open ``usage`` tallies, for ``groups``: with its tokens, or without when it failed."""
        retry = 0
        while True:
            status, asked, cause, counted = None, None, None, False
            try:
                answer = self._post(body)
                usage.record(groups, *usage.tokens_of(answer))
                counted = True
                return parse(extract_text(answer))
            except urllib.error.HTTPError as exc:
                usage.record(groups)
                status, cause = exc.code, exc
                detail = exc.read().decode("utf-8", "replace")[:300]
                asked = retry_after_seconds(exc.headers.get("Retry-After") if exc.headers else None)
                error = AstraError(f"HTTP {exc.code}: {detail}")
                if exc.code in (401, 403) and not self.api_key:
                    error = AstraError(f"HTTP {exc.code} for a call without a key ({self.key_name} is empty: the endpoint wants"
                                       f" one): {detail}")
                if exc.code not in RETRY_STATUS:
                    LOG.error("Astra VLM call %s failed with HTTP %s, which is not retried", pair, exc.code)
                    raise error from exc
            except TRANSIENT_ERRORS as exc:
                if not counted:  # no answer, or one that is no JSON; an answer whose text did not parse counted already
                    usage.record(groups)
                cause, error = exc, AstraError(f"{type(exc).__name__}: {exc}")
            what = f"HTTP {status}" if status is not None else type(cause).__name__
            too_long = asked is not None and asked > MAX_RETRY_AFTER_SECONDS
            if retry >= max_retries or too_long:
                why = f"Retry-After {asked:g} s exceeds {MAX_RETRY_AFTER_SECONDS:g} s" if too_long else f"after {retry} retries"
                LOG.error("Astra VLM call %s still failed with %s %s: giving up", pair, what, why)
                if status == RATE_LIMITED_STATUS:
                    raise AstraRateLimited(f"Astra VLM calls are still rate-limited (HTTP 429) {why}: {error}", retry,
                                           asked) from cause
                raise AstraError(f"Astra call failed {why}: {error}") from cause
            retry += 1
            delay = asked if asked is not None else backoff_seconds(retry, random.random())
            LOG.warning("Astra VLM call %s got %s: retry %d of %d in %.1f s (%s)", pair, what, retry, max_retries, delay,
                        "Retry-After" if asked is not None else "exponential backoff")
            time.sleep(delay)
