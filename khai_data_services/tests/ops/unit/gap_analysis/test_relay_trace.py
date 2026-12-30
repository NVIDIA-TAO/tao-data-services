# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NeMo Relay tracing of the VLM requests: off by default, one trace per analysis, and never in the analysis's way."""
import builtins
import email.message
import importlib.util
import io
import json
import os
import tempfile
import unittest
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from khai.core.cv import defaults
from khai_data_services.ops.methods.gap_analysis.astra import astra_client, relay_trace
from khai_data_services.ops.methods.gap_analysis.astra.astra_client import (
    AstraClient,
    AstraError,
)

PARAMS = {**defaults.method_params("gap_analysis", "astra_attribute"), "model": "vlm"}
ANSWER = {"id": "r", "object": "response", "model": "vlm", "status": "completed",
          "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": '{"claims": []}'}]}],
          "usage": {"input_tokens": 850, "output_tokens": 120, "total_tokens": 970}}
PICTURE = "data:image/jpeg;base64,PIXELS"
SECRET = "Basic c2VjcmV0"


def settings(**values):
    """The process's environment without the settings of a trace, plus ``values``."""
    clean = {key: value for key, value in os.environ.items() if not key.startswith(("KHAI_NEMO_RELAY", "AURA_"))}
    return mock.patch.dict(os.environ, {**clean, **values}, clear=True)


def server_error(status):
    return urllib.error.HTTPError("https://vlm.example/v1/responses", status, "error", email.message.Message(),
                                  io.BytesIO(b"PRIVATE ENDPOINT TEXT"))


def verify(client, name):
    return client.verify("a caption", ["top: red"], "a.jpg", "b.jpg", name, "other")


class TraceTests(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)
        for patch in (mock.patch.object(astra_client, "image_data_url", return_value=PICTURE),
                      mock.patch.object(astra_client.time, "sleep")):
            patch.start()
            self.addCleanup(patch.stop)

    def client(self, post):
        client = AstraClient(PARAMS, api_key="the-api-key")
        client._post = post
        return client

    def test_nothing_is_traced_or_written_unless_the_environment_asks(self):
        for values in ({}, {"KHAI_NEMO_RELAY": "false"}):
            with self.subTest(values), settings(**values), relay_trace.tracing(self.folder):
                self.assertEqual(len(verify(self.client(lambda body: ANSWER), "a")), 1)
                self.assertIsNone(relay_trace._active)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_without_the_package_the_calls_run_untraced(self):
        real = builtins.__import__

        def missing(name, *args, **kwargs):
            if name == "nemo_relay":
                raise ImportError(name)
            return real(name, *args, **kwargs)

        with settings(KHAI_NEMO_RELAY="true"), mock.patch.object(builtins, "__import__", missing), \
                self.assertLogs(relay_trace.LOG, "WARNING") as logs, relay_trace.tracing(self.folder):
            self.assertEqual(len(verify(self.client(lambda body: ANSWER), "a")), 1)
        self.assertIn("needs the nemo-relay package", logs.output[0])

    def test_a_relay_that_fails_changes_neither_the_answer_nor_the_error(self):
        relay = mock.Mock()
        relay.llm.call.side_effect = RuntimeError("relay")
        broken = relay_trace.RelayTrace(relay, "scope", {})
        with mock.patch.object(relay_trace, "_active", broken), self.assertLogs(level="WARNING"):
            self.assertEqual(relay_trace.request({"input": []}, "x", lambda: ANSWER), ANSWER)
            with self.assertRaises(AstraError):
                verify(self.client(mock.Mock(side_effect=server_error(400))), "a")
        relay.llm.call_end.assert_not_called()

    def test_images_are_only_named_and_the_request_is_unchanged(self):
        body = {"model": "m", "input": [{"role": "user", "content": [{"type": "input_text", "text": "q"},
                                                                     {"type": "input_image", "image_url": PICTURE}]}]}
        recorded = relay_trace.without_images(body)
        self.assertEqual([part["text"] for part in recorded["input"][0]["content"]], ["q", "[image]"])
        self.assertEqual(body["input"][0]["content"][1]["image_url"], PICTURE)

    def test_the_configuration_names_the_credential_and_exports_only_with_one(self):
        endpoint = {"KHAI_NEMO_RELAY_OTLP_ENDPOINT": "https://trace.example/v1/traces"}
        with settings(**endpoint, AURA_OTLP_AUTHORIZATION=SECRET, KHAI_NEMO_RELAY_SERVICE_NAME="mine"):
            path = relay_trace._write_configuration(self.folder / "with")
        text = path.read_text()
        self.assertIn('authorization = "AURA_OTLP_AUTHORIZATION"', text)
        self.assertIn('service_name = "mine"', text)
        self.assertNotIn(SECRET, text)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        with settings(**endpoint), self.assertLogs(relay_trace.LOG, "WARNING"):
            self.assertNotIn("opentelemetry", relay_trace._write_configuration(self.folder / "without").read_text())


@unittest.skipUnless(importlib.util.find_spec("nemo_relay"), "needs the nemo-relay package")
class RealRelayTests(TraceTests):
    """The same analysis against the real package, read back from Relay's local event file."""

    def events(self):
        path = self.folder / relay_trace.RELAY_DIR / "logs" / "events.jsonl"
        text = path.read_text()
        for private in ("PIXELS", "the-api-key", "PRIVATE ENDPOINT TEXT", SECRET):
            self.assertNotIn(private, text)
        return [json.loads(line) for line in text.splitlines()]

    def test_parallel_calls_are_spans_of_one_trace_with_their_tokens(self):
        client = self.client(lambda body: ANSWER)
        with settings(KHAI_NEMO_RELAY="true", KHAI_NEMO_RELAY_SESSION_ID="plan-1"), relay_trace.tracing(self.folder), \
                ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda n: verify(client, f"img-{n}"), range(24)))
        self.assertIsNone(relay_trace._active)
        events = self.events()
        (root,) = [e for e in events if e["name"] == "khai-gap-analysis" and e["scope_category"] == "start"]
        started = [e for e in events if e["category"] == "llm" and e["scope_category"] == "start"]
        ended = [e for e in events if e["category"] == "llm" and e["scope_category"] == "end"]
        self.assertEqual((len(started), len(ended)), (24, 24))
        self.assertEqual({e["parent_uuid"] for e in started}, {root["uuid"]})
        self.assertEqual({e["metadata"]["session_id"] for e in (root, *started, *ended)}, {"plan-1"})
        self.assertEqual({e["metadata"]["call"] for e in started}, {f"img-{n} vs other" for n in range(24)})
        self.assertEqual({e["data"]["usage"]["input_tokens"] for e in ended}, {850})

    def test_a_retried_request_is_a_failed_span_and_then_a_good_one(self):
        with settings(KHAI_NEMO_RELAY="true"), self.assertLogs(astra_client.LOG, "WARNING"), relay_trace.tracing(self.folder):
            verify(self.client(mock.Mock(side_effect=[server_error(503), ANSWER])), "a")
        ended = [e["metadata"] for e in self.events() if e["category"] == "llm" and e["scope_category"] == "end"]
        self.assertEqual([m["otel.status_code"] for m in ended], ["ERROR", "OK"])
        self.assertEqual(ended[0]["otel.status_description"], "HTTP 503")

    def test_an_analysis_that_fails_ends_its_trace_as_failed(self):
        with settings(KHAI_NEMO_RELAY="true"), self.assertRaisesRegex(ValueError, "bad"), relay_trace.tracing(self.folder):
            raise ValueError("bad")
        end = self.events()[-1]
        self.assertEqual((end["name"], end["metadata"]["otel.status_code"]), ("khai-gap-analysis", "ERROR"))


if __name__ == "__main__":
    unittest.main()
