"""Unit test untuk sisrek.metrics — verifikasi kalkulasi metrik secara manual."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sisrek.metrics import (
    gini, hit_rate_at_k, map_at_k, mrr_at_k, ndcg_at_k, recall_at_k,
)


class RecallTest(unittest.TestCase):
    def test_perfect(self):
        self.assertEqual(recall_at_k(np.array([1, 2, 3]), {1, 2, 3}, 3), 1.0)

    def test_half(self):
        self.assertAlmostEqual(recall_at_k(np.array([1, 2, 3]), {2, 9}, 10), 0.5)

    def test_none_in_cutoff(self):
        self.assertEqual(recall_at_k(np.array([1, 2, 3]), {3}, 2), 0.0)

    def test_empty_target(self):
        self.assertEqual(recall_at_k(np.array([1, 2, 3]), set(), 10), 0.0)


class NdcgTest(unittest.TestCase):
    def test_perfect(self):
        self.assertAlmostEqual(ndcg_at_k(np.array([5, 6]), {5, 6}, 10), 1.0)

    def test_rank2_hit(self):
        # satu item relevan di rank 2: DCG = 1/log2(3), IDCG = 1
        self.assertAlmostEqual(ndcg_at_k(np.array([1, 5]), {5}, 10), 1 / np.log2(3))

    def test_no_hit(self):
        self.assertAlmostEqual(ndcg_at_k(np.array([1, 2, 3]), {9}, 10), 0.0)


class HitRateTest(unittest.TestCase):
    def test_hit(self):
        self.assertEqual(hit_rate_at_k(np.array([1, 2, 3]), {3}, 3), 1.0)

    def test_miss(self):
        self.assertEqual(hit_rate_at_k(np.array([1, 2, 3]), {9}, 3), 0.0)

    def test_outside_cutoff(self):
        self.assertEqual(hit_rate_at_k(np.array([1, 2, 3]), {3}, 2), 0.0)


class MrrTest(unittest.TestCase):
    def test_first_rank(self):
        self.assertAlmostEqual(mrr_at_k(np.array([5, 1, 2]), {5}, 10), 1.0)

    def test_second_rank(self):
        self.assertAlmostEqual(mrr_at_k(np.array([1, 5, 2]), {5}, 10), 0.5)

    def test_no_hit(self):
        self.assertAlmostEqual(mrr_at_k(np.array([1, 2, 3]), {9}, 10), 0.0)


class MapTest(unittest.TestCase):
    def test_perfect(self):
        self.assertAlmostEqual(map_at_k(np.array([1, 2, 3]), {1, 2, 3}, 3), 1.0)

    def test_empty_target(self):
        self.assertAlmostEqual(map_at_k(np.array([1, 2, 3]), set(), 10), 0.0)


class GiniTest(unittest.TestCase):
    def test_uniform_zero(self):
        self.assertAlmostEqual(gini(np.array([5, 5, 5, 5])), 0.0)

    def test_concentrated(self):
        self.assertAlmostEqual(gini(np.array([0, 0, 0, 12])), 0.75)

    def test_empty(self):
        self.assertAlmostEqual(gini(np.array([])), 0.0)


if __name__ == "__main__":
    unittest.main()
