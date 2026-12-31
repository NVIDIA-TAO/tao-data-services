# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a gap analysis used of its VLM: the requests and their tokens, in all and for each failure group.

``collect()`` opens the tally of one analysis; every ``AstraClient`` request made while it is open (from any thread)
counts in it. A request that checks several groups gives each of them one call and an equal share of its tokens (the
remainder to the first ones), so the groups add up to the requests that named groups. A request without groups (the
discover calls) counts only in the total. A request that failed counts as a call without tokens; an answer taken
from the cache is no request.

The tally is the analysis result's ``provenance.model_usage``: ``{"calls", "input_tokens", "output_tokens",
"by_group": {"<attribute>=<value>": {"calls", "input_tokens", "output_tokens"}}}``.
"""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
import threading
from typing import Any

FIELDS = ("calls", "input_tokens", "output_tokens")


def tokens_of(response: Mapping[str, Any]) -> tuple[int, int]:
    """(input, output) tokens of one response: the Responses API's ``usage.input_tokens`` and ``output_tokens``, or
    Chat Completions' ``prompt_tokens`` and ``completion_tokens``; 0 for what it does not say."""
    usage = response.get("usage") if isinstance(response, Mapping) else None
    if not isinstance(usage, Mapping):
        return 0, 0

    def number(*names: str) -> int:
        for name in names:
            value = usage.get(name)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
        return 0

    return number("input_tokens", "prompt_tokens"), number("output_tokens", "completion_tokens")


def _shares(total: int, parts: int) -> list[int]:
    """``total`` in ``parts`` equal integer shares, the remainder to the first ones."""
    base, rest = divmod(total, parts)
    return [base + (1 if index < rest else 0) for index in range(parts)]


class Usage:
    """The tally of one analysis. Thread-safe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total = dict.fromkeys(FIELDS, 0)
        self.by_group: dict[str, dict[str, int]] = {}

    def add(self, groups: Sequence[str], input_tokens: int, output_tokens: int) -> None:
        """One request that checked ``groups`` (none: a request about no group)."""
        named = list(dict.fromkeys(groups))
        with self._lock:
            self.total["calls"] += 1
            self.total["input_tokens"] += input_tokens
            self.total["output_tokens"] += output_tokens
            if not named:
                return
            shares = zip(named, _shares(input_tokens, len(named)), _shares(output_tokens, len(named)))
            for group, inputs, outputs in shares:
                row = self.by_group.setdefault(group, dict.fromkeys(FIELDS, 0))
                row["calls"] += 1
                row["input_tokens"] += inputs
                row["output_tokens"] += outputs

    def as_dict(self) -> dict[str, Any]:
        """``provenance.model_usage``."""
        with self._lock:
            groups = {name: dict(row) for name, row in sorted(self.by_group.items())}
            return {**self.total, "by_group": groups}


_open: list[Usage] = []
_open_lock = threading.Lock()


@contextmanager
def collect() -> Iterator[Usage]:
    """The tally of the requests made until it closes. Nested tallies each count every request."""
    usage = Usage()
    with _open_lock:
        _open.append(usage)
    try:
        yield usage
    finally:
        with _open_lock:
            _open.remove(usage)


def record(groups: Sequence[str], input_tokens: int = 0, output_tokens: int = 0) -> None:
    """Count one request in every open tally (none open: nothing is counted)."""
    with _open_lock:
        tallies = list(_open)
    for usage in tallies:
        usage.add(groups, input_tokens, output_tokens)
