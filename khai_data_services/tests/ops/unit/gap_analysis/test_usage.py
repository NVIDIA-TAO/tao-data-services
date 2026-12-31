# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a gap analysis used of its VLM: the tally of its requests and tokens, in all and for each group."""

import email.message
import io
import json
import threading
import unittest
import urllib.error
from unittest import mock

from khai.core.cv import defaults
from khai_data_services.ops.methods.gap_analysis.astra import astra_client, usage
from khai_data_services.ops.methods.gap_analysis.astra.astra_client import AstraClient

PARAMS = {**defaults.method_params("gap_analysis", "astra_attribute"), "api_key_env": "ASTRA_TEST_KEY"}
VERDICTS = {"output_text": json.dumps({"claims": [{"id": 1, "a": True, "b": False}, {"id": 2, "a": True, "b": True}]})}


def answered(input_tokens, output_tokens, text=VERDICTS["output_text"]):
    """A Responses API answer with its usage."""
    return {"output_text": text, "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens}}


def http_error(code):
    return urllib.error.HTTPError("https://vlm.example/v1/responses", code, "error", email.message.Message(),
                                  io.BytesIO(b"busy"))


class TallyTests(unittest.TestCase):
    def test_a_request_about_several_groups_shares_its_tokens_and_keeps_the_sums(self):
        tally = usage.Usage()
        tally.add(["top=red", "shoe=black", "hat=none"], 1000, 20)
        tally.add(["top=red"], 500, 7)
        used = tally.as_dict()
        self.assertEqual((used["calls"], used["input_tokens"], used["output_tokens"]), (2, 1500, 27))
        self.assertEqual(used["by_group"], {
            "hat=none": {"calls": 1, "input_tokens": 333, "output_tokens": 6},
            "shoe=black": {"calls": 1, "input_tokens": 333, "output_tokens": 7},
            "top=red": {"calls": 2, "input_tokens": 834, "output_tokens": 14},
        })
        self.assertEqual(sum(row["input_tokens"] for row in used["by_group"].values()), 1500)

    def test_a_request_about_no_group_counts_only_in_all(self):
        tally = usage.Usage()
        tally.add([], 40, 2)
        self.assertEqual(tally.as_dict(), {"calls": 1, "input_tokens": 40, "output_tokens": 2, "by_group": {}})

    def test_the_tokens_of_an_answer_from_either_api(self):
        self.assertEqual(usage.tokens_of({"usage": {"input_tokens": 9, "output_tokens": 2}}), (9, 2))
        self.assertEqual(usage.tokens_of({"usage": {"prompt_tokens": 9, "completion_tokens": 2}}), (9, 2))
        self.assertEqual(usage.tokens_of({"usage": {"input_tokens": -1, "output_tokens": True}}), (0, 0))
        self.assertEqual(usage.tokens_of({"output_text": "{}"}), (0, 0))
        self.assertEqual(usage.tokens_of(["no", "object"]), (0, 0))

    def test_only_the_open_tallies_count_and_from_every_thread(self):
        usage.record(["top=red"], 5, 5)   # no tally open: nothing to count in
        with usage.collect() as tally:
            threads = [threading.Thread(target=usage.record, args=(["top=red"], 10, 1)) for _ in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        usage.record(["top=red"], 5, 5)   # closed: no more
        self.assertEqual(tally.as_dict()["by_group"]["top=red"], {"calls": 8, "input_tokens": 80, "output_tokens": 8})


class ClientTests(unittest.TestCase):
    """``AstraClient`` counts each request it sends in the open tallies, for the groups of its claims."""

    def calls(self, *outcomes, groups=("top=red", "shoe=black")):
        replies = list(outcomes)

        def post(_, body):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        client = AstraClient(PARAMS, api_key="k")
        with usage.collect() as tally, mock.patch.object(AstraClient, "_post", post), \
                mock.patch.object(astra_client, "image_data_url", return_value="data:"), \
                mock.patch.object(astra_client.time, "sleep"), self.assertNoLogs(astra_client.LOG, "ERROR"):
            client.verify("c", ["top: red", "shoe: black"], "a.jpg", "b.jpg", "a", "b", groups=list(groups))
        return tally.as_dict()

    def test_an_answered_request_counts_its_tokens_for_its_groups(self):
        used = self.calls(answered(1200, 31))
        self.assertEqual((used["calls"], used["input_tokens"], used["output_tokens"]), (1, 1200, 31))
        self.assertEqual(used["by_group"]["top=red"], {"calls": 1, "input_tokens": 600, "output_tokens": 16})

    def test_a_retried_request_counts_each_attempt_and_the_tokens_of_the_answer(self):
        used = self.calls(http_error(503), http_error(429), answered(1200, 31))
        self.assertEqual((used["calls"], used["input_tokens"], used["output_tokens"]), (3, 1200, 31))
        self.assertEqual(used["by_group"]["shoe=black"]["calls"], 3)

    def test_an_answer_whose_text_is_no_json_still_counts_its_tokens(self):
        used = self.calls(answered(1000, 50, text="not json"))   # its claims stay undecided; it is not asked again
        self.assertEqual((used["calls"], used["input_tokens"], used["output_tokens"]), (1, 1000, 50))

    def test_a_body_that_is_no_json_counts_as_a_request_without_tokens(self):
        bad_body = json.JSONDecodeError("Expecting value", "<html>", 0)   # from _post: no usage to read
        used = self.calls(bad_body, answered(1200, 31))
        self.assertEqual((used["calls"], used["input_tokens"], used["output_tokens"]), (2, 1200, 31))

    def test_an_answer_from_the_cache_is_no_request(self):
        client = AstraClient(PARAMS, api_key="k")
        with mock.patch.object(AstraClient, "_post", return_value=answered(1200, 31)), \
                mock.patch.object(astra_client, "image_data_url", return_value="data:"):
            client.verify("c", ["top: red"], "a.jpg", "b.jpg", "a", "b", groups=["top=red"])
            with usage.collect() as tally:
                client.verify("c", ["top: red"], "a.jpg", "b.jpg", "a", "b", groups=["top=red"])
        self.assertEqual(tally.as_dict()["calls"], 0)

    def test_the_advice_call_counts_for_the_groups_it_asks_about(self):
        client = AstraClient(PARAMS, api_key="k")
        answer = answered(300, 40, text=json.dumps({"causes": [{"id": "RC-01", "action": "mine", "reason": "r"}]}))
        with usage.collect() as tally, mock.patch.object(AstraClient, "_post", return_value=answer):
            client.advise({"RC-01": {"name": "top=red", "rates": [(1, 0.4)]}})
        self.assertEqual(tally.as_dict()["by_group"], {"top=red": {"calls": 1, "input_tokens": 300, "output_tokens": 40}})


if __name__ == "__main__":
    unittest.main()
