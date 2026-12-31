# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NeMo Relay tracing of an Astra analysis's VLM requests, with Relay's Python API, as KHAI's gateway traces its own.

An analysis is one trace: an Agent scope with an LLM span per request (a retry is a request of its own), which carries the
model, the prompt, the answer and the tokens the endpoint counted. The settings are the gateway's, read from the container's
environment:

- ``KHAI_NEMO_RELAY``: ``true`` turns tracing on (default: off).
- ``KHAI_NEMO_RELAY_OTLP_ENDPOINT``: where the spans are exported, with the credential ``AURA_OTLP_AUTHORIZATION``. Without
  either, Relay only writes its local file, ``nemo-relay/logs/events.jsonl`` in the folder ``tracing`` is given.
- ``KHAI_NEMO_RELAY_SERVICE_NAME``: the spans' service name (default ``khai``).
- ``KHAI_NEMO_RELAY_SESSION_ID``: the session the trace belongs to, such as the plan's id.

An image is recorded only as ``[image]``. The API key, request headers and the endpoint's error texts are never recorded.
Tracing never changes an analysis: without the ``nemo-relay`` package, or when Relay fails, it is logged and the requests are
sent as they would be untraced.
"""
import asyncio
import contextlib
import json
import logging
import os
import urllib.error
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

LOG = logging.getLogger(__name__)
ENABLED_ENV = "KHAI_NEMO_RELAY"
ENDPOINT_ENV = "KHAI_NEMO_RELAY_OTLP_ENDPOINT"
SERVICE_ENV = "KHAI_NEMO_RELAY_SERVICE_NAME"
SESSION_ENV = "KHAI_NEMO_RELAY_SESSION_ID"
AUTHORIZATION_ENV = "AURA_OTLP_AUTHORIZATION"
DEFAULT_SERVICE = "khai"
TRACE_NAME = "khai-gap-analysis"
LLM_SPAN = "openai.responses"
RELAY_DIR = "nemo-relay"   # Relay's configuration and its local event file
IMAGE = {"type": "input_text", "text": "[image]"}
LIFECYCLE_TIMEOUT_SECONDS = 10.0   # Relay's start, flush and close never hold an analysis longer than this each

_active: "RelayTrace | None" = None   # Relay's runtime is process-wide, and so is the trace; a Job runs one analysis


class RelayTrace:
    """The open trace of one analysis: its Agent scope, under which ``request`` records LLM spans from any thread."""

    def __init__(self, relay: Any, scope: Any, metadata: Mapping[str, str]) -> None:
        self.relay, self.scope, self.metadata = relay, scope, dict(metadata)
        self.codec = relay.codecs.OpenAIResponsesCodec()

    def start(self, body: Mapping[str, Any], what: str) -> Any:
        """The span of one request, or None (logged) when Relay fails."""
        try:
            return self.relay.llm.call(LLM_SPAN, self.relay.LLMRequest({}, without_images(body)), handle=self.scope,
                                       model_name=body.get("model"), metadata={**self.metadata, "call": what},
                                       codec=self.codec)
        except Exception as error:   # noqa: BLE001 - tracing never fails the analysis
            LOG.warning("NeMo Relay did not record VLM call %s: %s", what, type(error).__name__)
            return None

    def end(self, span: Any, payload: Any, error: BaseException | None = None) -> None:
        """End ``span`` with the endpoint's ``payload``, or as failed with a label of ``error``."""
        if span is None:
            return
        metadata = dict(self.metadata)
        if error is not None:
            metadata.update({"otel.status_code": "ERROR", "otel.status_description": error_label(error)})
        try:
            self.relay.llm.call_end(span, payload, metadata=metadata, response_codec=self.codec)
        except Exception as failure:   # noqa: BLE001 - tracing never fails the analysis
            LOG.warning("NeMo Relay did not end the span of a VLM call: %s", type(failure).__name__)


def request(body: Mapping[str, Any], what: str, send: Callable[[], Any]) -> Any:
    """``send()``, recorded as an LLM span of the open trace (``what`` names it), if there is one; its result and its errors
    are unchanged."""
    trace = _active
    if trace is None:
        return send()
    span = trace.start(body, what)
    try:
        payload = send()
    except BaseException as error:
        trace.end(span, None, error)
        raise
    trace.end(span, payload)
    return payload


@contextlib.contextmanager
def tracing(folder: Path | None) -> Iterator[None]:
    """Trace the VLM requests of the block as one trace, ``TRACE_NAME``, when the environment asks for it. ``folder``: the
    analysis's own, where Relay's files go (``RELAY_DIR``); without one there is no trace."""
    global _active   # pylint: disable=global-statement
    if folder is None or _active is not None or os.environ.get(ENABLED_ENV, "").strip().lower() != "true":
        yield
        return
    opened = _open(Path(folder) / RELAY_DIR)
    if opened is None:
        yield
        return
    activation, trace = opened
    _active, failure = trace, None
    try:
        yield
    except BaseException as error:
        failure = error
        raise
    finally:
        _active = None
        _close(activation, trace, failure)


def _open(folder: Path) -> tuple[Any, RelayTrace] | None:
    """Relay's activation and the analysis's trace, or None (logged) when Relay does not start."""
    try:
        import nemo_relay  # noqa: PLC0415 - optional package
    except ImportError:
        LOG.warning("%s=true needs the nemo-relay package; the VLM calls are not traced", ENABLED_ENV)
        return None
    activation = None
    try:
        config = _write_configuration(folder)
        activation = asyncio.run(_initialize(nemo_relay, config))
        if _failed(activation.report):
            raise RuntimeError("its activation report shows no working export")
        session = os.environ.get(SESSION_ENV, "").strip()
        metadata = {"session_id": session} if session else {}
        scope = nemo_relay.scope.push(TRACE_NAME, nemo_relay.ScopeType.Agent, metadata=metadata)
        return activation, RelayTrace(nemo_relay, scope, metadata)
    except Exception as error:   # noqa: BLE001 - tracing never fails the analysis; the type only: a text could quote the credential
        LOG.warning("NeMo Relay did not start (%s); the VLM calls are not traced", type(error).__name__)
        if activation is not None:
            _run(activation.close, "close")
        return None


async def _initialize(relay: Any, config: Path) -> Any:
    return await asyncio.wait_for(relay.plugin.initialize({"version": 1, "components": []}, additional_plugins_toml=str(config)),
                                  LIFECYCLE_TIMEOUT_SECONDS)


def _close(activation: Any, trace: RelayTrace, failure: BaseException | None) -> None:
    """End the analysis's scope, then flush its spans and stop Relay."""
    metadata = None if failure is None else {"otel.status_code": "ERROR", "otel.status_description": error_label(failure)}
    try:
        trace.relay.scope.pop(trace.scope, metadata=metadata)
    except Exception as error:   # noqa: BLE001 - tracing never fails the analysis
        LOG.warning("NeMo Relay did not end the analysis's scope: %s", type(error).__name__)
    _run(trace.relay.subscribers.flush_async, "flush")
    _run(activation.close, "close")


def _run(step: Callable[[], Any], what: str) -> None:
    async def bounded() -> None:
        await asyncio.wait_for(step(), LIFECYCLE_TIMEOUT_SECONDS)
    try:
        asyncio.run(bounded())
    except Exception as error:   # noqa: BLE001 - tracing never fails the analysis
        LOG.warning("NeMo Relay %s failed: %s", what, type(error).__name__)


def _failed(report: Any) -> bool:
    """Whether Relay's activation ``report`` has a warning or an error, or no enabled observability component."""
    diagnostics = (report.get("config") or {}).get("diagnostics") or []
    components = (report.get("resolved_config") or {}).get("components") or []
    return (any(str(item.get("level", "")).lower() in ("warning", "error") for item in diagnostics)
            or not any(item.get("kind") == "observability" and item.get("enabled") for item in components))


def _write_configuration(folder: Path) -> Path:
    """Relay's plugin configuration in ``folder`` (owner-only), which names the credential's variable, never its value."""
    logs = folder / "logs"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    logs.mkdir(mode=0o700, exist_ok=True)
    lines = ["version = 1", "[[components]]", 'kind = "observability"', "enabled = true",
             "[components.config]", "version = 4", "enable_full_payloads = true",
             "[components.config.atof]", "enabled = true",
             "[[components.config.atof.sinks]]", 'type = "file"', f"output_directory = {json.dumps(str(logs))}",
             'filename = "events.jsonl"']
    endpoint = os.environ.get(ENDPOINT_ENV, "").strip()
    if endpoint and os.environ.get(AUTHORIZATION_ENV, "").strip():
        service = os.environ.get(SERVICE_ENV, "").strip() or DEFAULT_SERVICE
        lines += ["[components.config.opentelemetry]", "enabled = true",
                  "[[components.config.opentelemetry.endpoints]]", 'type = "openinference"',
                  f"endpoint = {json.dumps(endpoint)}", 'transport = "http_binary"', f"service_name = {json.dumps(service)}",
                  "[components.config.opentelemetry.endpoints.headers]", 'x-langfuse-ingestion-version = "4"',
                  "[components.config.opentelemetry.endpoints.header_env]", f'authorization = "{AUTHORIZATION_ENV}"']
    elif endpoint:
        LOG.warning("%s is not set: NeMo Relay records the VLM calls locally only", AUTHORIZATION_ENV)
    path = folder / "plugins.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o600)
    return path


def without_images(body: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of a Responses API request whose images are only named, so no picture leaves with the trace."""
    return {**body, "input": [{**message, "content": [IMAGE if part.get("type") == "input_image" else part
                                                      for part in message["content"]]} for message in body["input"]]}


def error_label(error: BaseException) -> str:
    """The HTTP status or the type of ``error``: its text can quote the endpoint's answer."""
    return f"HTTP {error.code}" if isinstance(error, urllib.error.HTTPError) else type(error).__name__
