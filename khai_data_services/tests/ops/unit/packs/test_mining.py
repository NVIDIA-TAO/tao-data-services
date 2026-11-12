# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Embedding-neighbor mining (``data_gear/mining``): cosine threshold, top-K, stable identity and vector checks."""
import unittest

import numpy as np

from khai_data_services.ops.methods.mining import embedding
from khai_data_services.ops.methods.mining import select_neighbors
from support import resolved
class MiningTests(unittest.TestCase):
    POLICY = {**resolved().method("mining").params, "top_k": 2, "max_samples": 2, "similarity_threshold": 0.7}   # complete params

    def vectors(self, values, space="encoder-v1"):
        return {key: embedding({"embedding": value, "embedding_space": space}, "encoder-v1") for key, value in values.items()}

    def test_cosine_threshold_top_k_and_stable_identity(self):
        queries = self.vectors({"proxy-a": [1, 0]})
        result = select_neighbors(queries, self.vectors({"a": [10, 0], "b": [1, 1], "c": [-1, 0]}), self.POLICY)
        self.assertEqual([row["sample_id"] for row in result], ["a", "b"])
        self.assertEqual((result[0]["similarity"], result[0]["query_sample_id"]), (1, "proxy-a"))
        # 513 candidates cross the chunk boundary, with ties resolved by ID.
        ties = self.vectors({f"{n:04}": [1, 0] for n in reversed(range(513))})
        self.assertEqual([row["sample_id"] for row in select_neighbors(queries, ties, self.POLICY)], ["0000", "0001"])
        self.assertEqual(select_neighbors({}, ties, self.POLICY), [])

    def test_each_candidate_keeps_its_most_similar_query(self):
        queries = self.vectors({"q1": [1, 0], "q2": [0, 1]})
        result = select_neighbors(queries, self.vectors({"x": [1, .2]}), {**self.POLICY, "similarity_threshold": 0})
        self.assertEqual(result[0]["query_sample_id"], "q1")

    def test_mixed_spaces_dimensions_and_invalid_vectors_are_rejected(self):
        for record in [{"embedding": [1, 0], "embedding_space": "encoder-v2"}, {"embedding": [0, 0], "embedding_space": "encoder-v1"},
                       {"embedding": [float("nan"), 0], "embedding_space": "encoder-v1"}, {"embedding": {"path": "v.npy"}, "embedding_space": "encoder-v1"}]:
            with self.subTest(record=record), self.assertRaises(ValueError):
                embedding(record, "encoder-v1")
        with self.assertRaisesRegex(ValueError, "dimensions"):
            select_neighbors(self.vectors({"q": [1, 0]}), self.vectors({"a": [1, 0, 0]}), self.POLICY)
        np.testing.assert_allclose(embedding({"embedding": [3, 4], "embedding_space": "encoder-v1"}, "encoder-v1"), [.6, .8])


if __name__ == "__main__":

    unittest.main()
