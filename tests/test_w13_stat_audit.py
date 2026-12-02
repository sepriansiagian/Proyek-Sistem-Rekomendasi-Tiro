"""Tests for make_w13_stat_audit.py (Holm table and post-hoc model choice).

Run: python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_w13_stat_audit as A  # noqa: E402


class HolmTableTests(unittest.TestCase):
    def test_flags_only_conclusions_that_flip(self):
        stats = pd.DataFrame({"metric": ["ndcg@10", "ndcg@10", "recall@10"],
                              "wilcoxon_p": [0.001, 0.03, 0.5]})
        out = A.holm_table(stats)
        # 3 tests: 0.001*3 = 0.003 stays significant; 0.03*2 = 0.06 flips; 0.5 stays not significant.
        self.assertEqual(out["conclusion_changes"].tolist(), [False, True, False])
        self.assertTrue(pd.isna(out.loc[2, "wilcoxon_p_holm_ndcg"]))  # recall is outside the NDCG family


class BestConfigTests(unittest.TestCase):
    def test_tie_break_matches_w12_rule(self):
        grid = pd.DataFrame({"experiment": ["E5", "E5", "E5", "E4"], "name": ["a", "b", "c", "d"],
                             "gamma": [4, 2, 8, 0], "alpha": [0, 0, 0, 0], "beta": [3, 0, 0, 0],
                             "ndcg@10": [0.009, 0.009, 0.008, 0.02], "recall@10": [0.01, 0.01, 0.02, 0.03]})
        # E4 is ignored; a and b tie on NDCG and Recall, so the smaller weight sum (b) wins.
        self.assertEqual(A.best_accuracy_config(grid)["name"], "b")


if __name__ == "__main__":
    unittest.main()
