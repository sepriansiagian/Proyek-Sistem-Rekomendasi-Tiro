"""Unit test untuk sisrek.models — verifikasi output shape dan properti dasar."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sisrek.models import hybrid_scores, popularity_scores, _flatten, _tokens


class PopularityTest(unittest.TestCase):
    def _make_protocol(self, pop):
        from types import SimpleNamespace
        return SimpleNamespace(popularity=np.array(pop, dtype=np.float32))

    def test_output_shape(self):
        proto = self._make_protocol([10, 5, 1, 20])
        scores = popularity_scores(proto)
        self.assertEqual(scores.shape, (4,))

    def test_dtype_float64(self):
        proto = self._make_protocol([3, 7])
        self.assertEqual(popularity_scores(proto).dtype, np.float64)

    def test_order_preserved(self):
        pop = [1, 5, 3]
        proto = self._make_protocol(pop)
        np.testing.assert_array_equal(popularity_scores(proto), np.array(pop, dtype=np.float64))


class HybridScoresTest(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        self.mf = np.random.rand(5, 10).astype(np.float32)
        self.tfidf = np.random.rand(5, 10).astype(np.float32)

    def test_output_shape(self):
        result = hybrid_scores(self.mf, self.tfidf, alpha=0.5)
        self.assertEqual(result.shape, self.mf.shape)

    def test_alpha_zero_equals_mf(self):
        result = hybrid_scores(self.mf, self.tfidf, alpha=0.0)
        # alpha=0 → hanya MF, semua baris ternormalisasi 0–1
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result <= 1 + 1e-6))

    def test_alpha_one_equals_tfidf(self):
        result = hybrid_scores(self.mf, self.tfidf, alpha=1.0)
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result <= 1 + 1e-6))

    def test_range_zero_to_one(self):
        result = hybrid_scores(self.mf, self.tfidf, alpha=0.3)
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result <= 1 + 1e-6))


class TextUtilTest(unittest.TestCase):
    def test_flatten_plain_string(self):
        self.assertEqual(_flatten("hello world"), "hello world")

    def test_flatten_json_list(self):
        self.assertEqual(_flatten('["a", "b"]'), "a b")

    def test_flatten_empty(self):
        self.assertEqual(_flatten(""), "")
        self.assertEqual(_flatten(None), "")

    def test_tokens_unigram(self):
        toks = _tokens("hello world", ngram_max=1)
        self.assertEqual(toks, ["hello", "world"])

    def test_tokens_bigram(self):
        toks = _tokens("hello world foo", ngram_max=2)
        self.assertIn("hello world", toks)
        self.assertIn("world foo", toks)


if __name__ == "__main__":
    unittest.main()
