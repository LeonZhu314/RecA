import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from methods.profile_models import ALSProfile, rp3beta


class ProfileModelTests(unittest.TestCase):
    def test_als_contributions_sum_to_held_out_scorer(self):
        factors = np.array([[1, 0], [1, 1], [0, 1], [0.5, 1]], dtype=np.float32)
        als = ALSProfile(factors, 8, 0.5)
        profiles = sparse.csr_matrix([[1, 0, 1, 0], [0, 0, 0, 0]])
        scores = als.score_batch(profiles)
        contribution = als.contributions([0, 2])
        np.testing.assert_allclose(contribution([0]) + contribution([2]), scores[0], atol=1e-6)
        np.testing.assert_allclose(scores[1], 0)

    def test_graph_transition_and_popularity_penalty(self):
        train = sparse.csr_matrix([[1, 1, 0], [1, 1, 1], [0, 1, 0]])
        graph = rp3beta(train, beta=1)
        self.assertAlmostEqual(graph[0, 1], (1/2 + 1/3) / 2 / 3)
        self.assertAlmostEqual(graph[0, 2], (1/3) / 2)
        np.testing.assert_array_equal(graph.diagonal(), 0)
