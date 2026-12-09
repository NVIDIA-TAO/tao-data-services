# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standard-library HTTP clients of the editor, the generator and the (optional) verifier.

Security: an endpoint is https only and its host must be in the Job's allowlist; redirects are not followed (a token is
never sent to another host); the bearer token is read from the environment variable the Job names, at request time, and is
never logged, cached or written to an output; images are sent only when the Job allows image egress. Every request carries a
User-Agent (some proxies block Python's default one); transient failures (429/5xx, network) are retried with back-off.

APIs:

* editor    ``POST /v1/images/edit_json`` ``{"image": <base64>, "prompt", "seed"}`` -> ``{"data": [{"b64_json"}]}``
* generator ``POST /v1/images/generations`` (OpenAI images API, e.g. vLLM-Omni) -> ``{"data": [{"b64_json"}]}``
* verifier  PAS pseudo-labeling job API (``/v1/jobs``, modes ``crops`` / ``scene``)
"""
import base64
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

USER_AGENT = "khai-data-services-augment/1"
RETRY_STATUS = (429, 500, 502, 503, 504, 520, 522, 524, 530)


class EndpointError(RuntimeError):
    """An endpoint failed after retries, was refused by the Job's security settings, or returned something unusable."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect could carry the bearer token to another host: it is an error instead."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"redirect to {newurl} refused", headers, fp)


_OPENER = urllib.request.build_opener(_NoRedirect)


@dataclass(frozen=True)
class Endpoint:
    """Validated base URLs (several are load-balanced) and the name of the environment variable holding the token."""

    urls: tuple[str, ...]
    token_env: str

    @classmethod
    def checked(cls, urls: Sequence[str], token_env: str, allowed_hosts: Sequence[str], what: str) -> "Endpoint":
        """Raises ``EndpointError`` unless every URL is https and its host is allowlisted."""
        clean = []
        for url in urls:
            parts = urllib.parse.urlsplit(url)
            if parts.scheme != "https" or not parts.hostname:
                raise EndpointError(f"{what} endpoint must be an https URL")
            if parts.hostname.lower() not in {host.lower() for host in allowed_hosts}:
                raise EndpointError(f"{what} endpoint host {parts.hostname!r} is not in allowed_hosts")
            clean.append(url.rstrip("/"))
        return cls(tuple(clean), token_env)

    @property
    def token(self) -> str:
        """The bearer token ('' when the endpoint is open)."""
        return os.environ.get(self.token_env, "")

    def require(self, what: str) -> None:
        """Raises ``EndpointError`` when no URL is configured."""
        if not self.urls:
            raise EndpointError(f"no {what} endpoint is configured in the Job")


def request(method: str, url: str, body: bytes | None = None, headers: Mapping[str, str] | None = None, token: str = "",
            timeout: float = 120, retries: int = 3) -> bytes:
    """One HTTP request with retries; returns the response body."""
    headers = {"User-Agent": USER_AGENT, **(headers or {})}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(retries + 1):
        try:
            with _OPENER.open(urllib.request.Request(url, data=body, headers=headers, method=method), timeout=timeout) as reply:
                return reply.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRY_STATUS or attempt == retries:
                raise EndpointError(f"{method} {url} -> HTTP {exc.code}: {exc.read()[:300].decode(errors='replace')}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt == retries:
                raise EndpointError(f"{method} {url} -> {exc}") from exc
        time.sleep(min(5 * 2 ** attempt, 60))
    raise EndpointError(f"{method} {url}: no response")


def image_ext(data: bytes) -> str:
    """The real file type from the first bytes."""
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    raise EndpointError("response is not a JPEG, PNG or WebP image")


class _Client:
    """The shared settings of the three clients."""

    def __init__(self, endpoint: Endpoint, timeout: float, retries: int, allow_images: bool) -> None:
        self.endpoint, self.timeout, self.retries, self.allow_images = endpoint, timeout, retries, allow_images

    def _call(self, method: str, path: str, base: str, **kwargs: Any) -> bytes:
        return request(method, f"{base}{path}", token=self.endpoint.token, timeout=kwargs.pop("timeout", self.timeout),
                       retries=self.retries, **kwargs)

    def _json(self, method: str, path: str, base: str, **kwargs: Any) -> Any:
        return json.loads(self._call(method, path, base, **kwargs))

    def _may_send_images(self) -> None:
        if not self.allow_images:
            raise EndpointError("allow_image_egress is false: no image may be sent to an endpoint")


class Editor(_Client):
    """One-attribute image edits (rule A). Sends the real crop to the endpoint."""

    def edit(self, image: bytes, prompt: str, seed: int) -> bytes:
        """The edited image (PNG bytes) for one crop and one instruction."""
        self.endpoint.require("editor")
        self._may_send_images()
        body = json.dumps({"image": base64.b64encode(image).decode(), "prompt": prompt, "seed": seed}).encode()
        data = self._json("POST", "/v1/images/edit_json", self.endpoint.urls[0], body=body,
                          headers={"Content-Type": "application/json"})
        return base64.b64decode(data["data"][0]["b64_json"])


class Generator(_Client):
    """Text-to-image (rule B); sends text only. Several URLs are load-balanced: each call goes to the least busy."""

    def __init__(self, endpoint: Endpoint, timeout: float, retries: int, allow_images: bool, steps: int, guidance: float,
                 size: str) -> None:
        super().__init__(endpoint, timeout, retries, allow_images)
        self.steps, self.guidance, self.size = steps, guidance, size
        self.busy, self.lock = [0] * len(endpoint.urls), threading.Lock()

    def generate(self, prompt: str, negative: str, seed: int) -> bytes:
        """The generated image (PNG bytes)."""
        self.endpoint.require("generator")
        with self.lock:
            index = min(range(len(self.busy)), key=lambda k: self.busy[k])
            self.busy[index] += 1
        try:
            body = json.dumps({"prompt": prompt, "negative_prompt": negative, "size": self.size, "seed": seed, "n": 1,
                               "num_inference_steps": self.steps, "guidance_scale": self.guidance,
                               "extra_params": {"guardrails": False}}).encode()
            data = self._json("POST", "/v1/images/generations", self.endpoint.urls[index], body=body,
                              headers={"Content-Type": "application/json"})
        finally:
            with self.lock:
                self.busy[index] -= 1
        return base64.b64decode(data["data"][0]["b64_json"])


def _multipart(files: Sequence[tuple[str, str, bytes]], fields: Mapping[str, str]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
             for name, value in fields.items()]
    for field, filename, data in files:
        kind = {".jpg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}[image_ext(data)]
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{filename}"'
                     f'\r\nContent-Type: {kind}\r\n\r\n'.encode() + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class Verifier(_Client):
    """PAS pseudo-labeling endpoint: per-attribute answers for a crop, or person crops and answers for a scene. Sends images."""

    poll_s, timeout_s = 3.0, 1800.0

    def _job(self, image: bytes, mode: str) -> tuple[str, str]:
        self.endpoint.require("verifier")
        self._may_send_images()
        base = self.endpoint.urls[0]
        body, kind = _multipart([("images", "image" + image_ext(image), image)], {"mode": mode})
        job = self._json("POST", "/v1/jobs", base, body=body, headers={"Content-Type": kind})["job_id"]
        deadline = time.time() + self.timeout_s
        while time.time() < deadline:
            record = self._json("GET", f"/v1/jobs/{job}", base)
            if record["status"] == "succeeded":
                return base, job
            if record["status"] == "failed":
                raise EndpointError(f"verifier job {job} failed: {record.get('error')}")
            time.sleep(self.poll_s)
        raise EndpointError(f"verifier job {job} timed out")

    def label_crop(self, image: bytes) -> dict[str, str]:
        """Attribute answers for an image of exactly one person (crops mode)."""
        base, job = self._job(image, "crops")
        return self._json("GET", f"/v1/jobs/{job}/result", base, timeout=300)["attributes"]

    def label_scene(self, image: bytes) -> list[tuple[dict[str, str], bytes]]:
        """``[(attribute answers, person crop JPEG)]`` for every person detected in a scene."""
        base, job = self._job(image, "scene")
        result = self._json("GET", f"/v1/jobs/{job}/result", base, timeout=300)
        return [(person["attributes"], self._call("GET", f"/v1/jobs/{job}/people/{person['person_id']}/crop", base, timeout=300))
                for person in result["people"]]
