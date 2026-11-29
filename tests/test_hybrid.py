import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from methods.hybrid import DEPTH, HybridRanker, candidate_features


class MockBooster:
    def predict(self, features, num_threads):
        return -features[:, 1] - 1


class HybridTests(unittest.TestCase):
    def test_five_generators_and_filters_before_retrieval(self):
        size = DEPTH + 8
        profile = sparse.csr_matrix(([1.0], ([0], [0])), shape=(1, size))
        excluded = np.zeros((1, size), bool)
        excluded[:, :DEPTH] = True
        models = []
        for i in range(5):
            matrix = np.zeros((size, size), np.float32)
            matrix[0, :DEPTH] = 2
            matrix[0, DEPTH + i] = 1
            models.append(matrix)
        rows, items, features = candidate_features(models, profile, excluded)
        np.testing.assert_array_equal(items, DEPTH + np.arange(5))
        np.testing.assert_array_equal(rows, np.zeros(5))
        np.testing.assert_array_equal(features[:, :10:2], np.eye(5))
        scores = HybridRanker(models, MockBooster()).predict(profile, excluded)
        np.testing.assert_array_equal(np.flatnonzero(np.isfinite(scores)), items)
        self.assertLess(scores.max(), 0)
        self.assertFalse(np.isfinite(HybridRanker(models, MockBooster()).predict(profile, ~np.zeros_like(excluded))).any())
