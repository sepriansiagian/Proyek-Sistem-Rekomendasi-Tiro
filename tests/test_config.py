"""Sanity test untuk sisrek.config — pastikan konstanta protokol tidak berubah."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sisrek.config import (
    CUTOFFS, HEAD_SHARE, K, LONG_TAIL_MAX, POOL, RELEVANCE_MIN, SEED,
    FORBIDDEN_ITEM_FIELDS, ALLOWED_ITEM_FIELDS,
)


class ConfigConstantsTest(unittest.TestCase):
    def test_seed_frozen(self):
        self.assertEqual(SEED, 42)

    def test_k_frozen(self):
        self.assertEqual(K, 10)

    def test_relevance_min_frozen(self):
        self.assertEqual(RELEVANCE_MIN, 4.0)

    def test_long_tail_max_frozen(self):
        self.assertEqual(LONG_TAIL_MAX, 5)

    def test_head_share_frozen(self):
        self.assertAlmostEqual(HEAD_SHARE, 0.20)

    def test_pool_size(self):
        self.assertGreaterEqual(POOL, K)

    def test_cutoffs_contains_k(self):
        self.assertIn(K, CUTOFFS)

    def test_forbidden_fields_not_in_allowed(self):
        self.assertFalse(FORBIDDEN_ITEM_FIELDS & set(ALLOWED_ITEM_FIELDS),
                         "Kolom terlarang tidak boleh ada di ALLOWED_ITEM_FIELDS")

    def test_item_id_in_allowed(self):
        self.assertIn("item_id", ALLOWED_ITEM_FIELDS)


if __name__ == "__main__":
    unittest.main()
