# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a mine component takes from the round: the seeds the route step sent to it (``routed_seeds``), and the
packless neighbour selector's refusal of PAS rows (they need the deterministic_v2 mine, bound to the model's
``embed`` Job)."""
from types import SimpleNamespace
from unittest import mock

import pytest

from khai_data_services.ops import mining
from khai_data_services.ops.mining import DETERMINISTIC_V2_SELECTOR, routed_seeds

MINE = DETERMINISTIC_V2_SELECTOR


def decision(component_id, *ids):
    component = {"component_id": component_id, "version": 1} if component_id else None
    return {"failure_id": f"failure-{ids[:1]}", "component": component, "query_sample_ids": list(ids)}


def test_the_seeds_are_the_queries_routed_to_this_mine_each_once_in_order():
    routing = {"decisions": [decision(MINE, "q3", "q1"), decision(None, "q9"), decision("augment.other", "q8"),
                             decision(MINE, "q1", "q2")]}
    assert routed_seeds(routing, MINE) == ("q3", "q1", "q2")
    assert routed_seeds({"decisions": [decision(None, "q9")]}, MINE) == ()


def pas_row(key):
    return {"sample_id": key, "dataset": "A", "query_type": "easy", "caption": "black top", "image_attr_values": [1]}


def test_the_packless_selector_refuses_pas_rows():
    rows = {"proxy": {"p1": pas_row("p1")}, "mining_pool": {"t1": pas_row("t1")}}
    request = {"report": {}, "routing": {}, "configuration": {}, "proxy": "proxy", "pool": "mining_pool",
               "heldout": []}

    def snapshot(artifacts, ref, role=None):
        return {"role": ref, "format": "retrieval.identities"}, rows[ref]

    with mock.patch.object(mining, "dataset_rows", snapshot), mock.patch.object(mining, "require_disjoint"), \
            pytest.raises(ValueError, match="deterministic-v2"):
        mining.AnnotatedNeighborSelector(()).invoke_with_context(request, SimpleNamespace(artifacts=None))
