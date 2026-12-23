# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Embedding-neighbor mining (``data_gear/mining``): cosine threshold, top-K, stable identity and vector checks."""
import unittest
from unittest import mock

import numpy as np

from khai.core.errors import ValidationError
from khai.op.vectors import unit
from khai_data_services.ops.methods.mining import embedding
from khai_data_services.ops.methods.mining import KnnEmbedding, select_neighbors
from khai_data_services.ops.methods.mining.knn_embedding import Blocks
from khai_data_services.ops.methods.mining.utils import cosine_scores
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

    def test_neighbor_selection_respects_top_k_threshold_merging_and_ties(self):
        knn = resolved().method("mining").params                       # complete knn_embedding params, as a Job carries them
        queries = {"q1": unit([1, 0]), "q2": unit([0, 1])}
        pool = {"a": unit([1, 0]), "b": unit([1, 0.1]), "c": unit([0, 1]), "d": unit([-1, 0])}
        matches = select_neighbors(queries, pool, {**knn, "top_k": 2, "max_samples": 10, "similarity_threshold": 0.5})
        self.assertEqual([m["sample_id"] for m in matches], ["a", "c", "b"])
        self.assertEqual([m["query_sample_id"] for m in matches], ["q1", "q2", "q1"])
        self.assertEqual(len(select_neighbors(queries, pool, {**knn, "top_k": 2, "max_samples": 1, "similarity_threshold": 0.5})), 1)
        self.assertEqual(select_neighbors(queries, {}, {**knn, "top_k": 1, "max_samples": 1, "similarity_threshold": 0}), [])
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            select_neighbors(queries, {"x": unit([1, 0, 0])}, {**knn, "top_k": 1, "max_samples": 1, "similarity_threshold": 0})
        with self.assertRaises(ValidationError):            # incomplete params: nothing is filled in from defaults
            select_neighbors(queries, pool, {"top_k": 2, "max_samples": 1, "similarity_threshold": 0.5})
        with self.assertRaisesRegex(ValueError, "nonzero"):
            unit([0, 0])

    def test_each_candidate_keeps_its_most_similar_query(self):
        queries = self.vectors({"q1": [1, 0], "q2": [0, 1]})
        result = select_neighbors(queries, self.vectors({"x": [1, .2]}), {**self.POLICY, "similarity_threshold": 0})
        self.assertEqual(result[0]["query_sample_id"], "q1")

    def shared_vectors(self):
        """Queries and a pool whose samples share vectors: 5 pool rows per image (more than top_k), two images with
        one vector, opposite vectors, queries equal to pool images and two queries with one vector.
        """
        rng = np.random.default_rng(7)
        images = rng.standard_normal((40, 8))
        images[1] = images[0]
        images[2] = -images[3]
        pool = {f"{n:03}": images[n % 40] for n in range(200)}
        queries = {f"q{n}": images[n] if n < 5 else rng.standard_normal(8) for n in range(12)}
        queries["q-copy"] = queries["q7"]
        return self.vectors(queries), self.vectors(pool)

    def test_without_a_cap_every_querys_top_k_is_kept(self):
        queries = self.vectors({"q1": [1, 0], "q2": [0, 1]})
        candidates = self.vectors({"a": [1, .1], "b": [1, .2], "c": [.1, 1], "d": [.2, 1]})
        capped = select_neighbors(queries, candidates, {**self.POLICY, "similarity_threshold": -1.0})
        uncapped = select_neighbors(
            queries, candidates, {**self.POLICY, "similarity_threshold": -1.0, "max_samples": None}
        )
        self.assertEqual(
            (len(capped), sorted(row["sample_id"] for row in uncapped)), (2, ["a", "b", "c", "d"])
        )

    def test_samples_sharing_a_vector_match_the_one_by_one_search(self):
        queries, pool = self.shared_vectors()
        for params in [{"top_k": 3}, {"top_k": 7, "similarity_threshold": 0.2}, {"top_k": 300, "chunk_size": 9}]:
            policy = {**self.POLICY, "max_samples": 1000, "similarity_threshold": -1.0, **params}
            with self.subTest(params=params):
                self.assertEqual(KnnEmbedding(policy).select(queries, pool), one_by_one(queries, pool, policy))

    def test_each_distinct_vector_is_scored_once_in_block_products(self):
        """Regression: the search scored one query at a time against every pool row (hours per DEFT round on a large
        pool); each pass must score all distinct queries against a block of distinct pool vectors in one product.
        """
        queries, pool = self.shared_vectors()   # 13 query rows with 11 vectors; 200 pool rows with 39 vectors
        products, scores = [], Blocks.scores

        def counted(blocks):
            for start, block in scores(blocks):
                products.append(block.shape)
                yield start, block

        policy = {**self.POLICY, "top_k": 3, "max_samples": 1000, "similarity_threshold": -1.0, "chunk_size": 16}
        with mock.patch.object(Blocks, "scores", counted):
            result = select_neighbors(queries, pool, policy)
        self.assertEqual(products, [(11, 16), (11, 16), (11, 7)] * 2)   # two passes: cut-offs, then the pairs
        self.assertEqual(result, one_by_one(queries, pool, policy))

    def test_mixed_spaces_dimensions_and_invalid_vectors_are_rejected(self):
        for record in [{"embedding": [1, 0], "embedding_space": "encoder-v2"}, {"embedding": [0, 0], "embedding_space": "encoder-v1"},
                       {"embedding": [float("nan"), 0], "embedding_space": "encoder-v1"}, {"embedding": {"path": "v.npy"}, "embedding_space": "encoder-v1"}]:
            with self.subTest(record=record), self.assertRaises(ValueError):
                embedding(record, "encoder-v1")
        with self.assertRaisesRegex(ValueError, "dimensions"):
            select_neighbors(self.vectors({"q": [1, 0]}), self.vectors({"a": [1, 0, 0]}), self.POLICY)
        np.testing.assert_allclose(embedding({"embedding": [3, 4], "embedding_space": "encoder-v1"}, "encoder-v1"), [.6, .8])


def one_by_one(queries, candidates, params):
    """The search scored one query and one pool sample at a time: the reference for the block search."""
    top = {}
    for query in sorted(queries):
        hits = [(float(cosine_scores(candidates[key][None], queries[query])[0]), key) for key in sorted(candidates)]
        top[query] = sorted((hit for hit in hits if hit[0] >= params["similarity_threshold"]),
                            key=lambda pair: (-pair[0], pair[1]))[:params["top_k"]]
    best = {}
    for query, hits in top.items():
        for similarity, key in hits:
            current = best.get(key)
            if current is None or (-similarity, query) < (-current["similarity"], current["query_sample_id"]):
                best[key] = {"sample_id": key, "similarity": similarity, "query_sample_id": query}
    return sorted(best.values(), key=lambda row: (-row["similarity"], row["sample_id"]))[:params["max_samples"]]


if __name__ == "__main__":

    unittest.main()
