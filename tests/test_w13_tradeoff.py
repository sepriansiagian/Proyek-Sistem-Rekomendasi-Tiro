"""Tests for make_w13_tradeoff.py (Pareto front, labels, figure).

Run: python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_w13_tradeoff as T  # noqa: E402


def grid(rows):
    return pd.DataFrame(rows, columns=["name", T.EXPOSURE, T.NDCG])


class ParetoTests(unittest.TestCase):
    def test_dominated_points_are_dropped(self):
        g = grid([("a", 0.1, 0.009), ("b", 0.3, 0.008), ("c", 0.2, 0.007),  # c is dominated by b
                  ("d", 0.5, 0.006), ("e", 0.1, 0.008)])                    # e is dominated by a
        self.assertEqual(T.pareto_front(g, T.EXPOSURE, T.NDCG)["name"].tolist(), ["a", "b", "d"])

    def test_exact_tie_keeps_one_point(self):
        g = grid([("a", 0.2, 0.008), ("b", 0.2, 0.008)])
        self.assertEqual(len(T.pareto_front(g, T.EXPOSURE, T.NDCG)), 1)

    def test_same_x_keeps_the_higher_y(self):
        g = grid([("low", 0.2, 0.007), ("high", 0.2, 0.008)])
        self.assertEqual(T.pareto_front(g, T.EXPOSURE, T.NDCG)["name"].tolist(), ["high"])


class LabelTests(unittest.TestCase):
    def test_fractional_weights_are_not_truncated(self):
        row = {"experiment": "E4", "gamma": 0.0, "alpha": 2.5, "beta": 13.5, "name": "x"}
        self.assertEqual(T.label(row), "E4 (g0, a2.5, b13.5)")


class RealGridTests(unittest.TestCase):
    """Checks on the committed W12 grid, so a regenerated grid that breaks the story is noticed."""

    @classmethod
    def setUpClass(cls):
        import json
        cls.grid = pd.read_csv(T.GRID)
        cls.selection = json.loads(T.SELECTION.read_text(encoding="utf-8"))

    def test_final_model_is_on_both_fronts(self):
        summary = T.summarise(self.grid, self.selection)
        self.assertTrue(summary["final"]["on_exposure_front"])
        self.assertTrue(summary["final"]["on_lt_recall_front"])

    def test_figure_is_valid_svg_with_every_point(self):
        import xml.etree.ElementTree as ET
        svg = T.svg_figure(self.grid, self.selection)
        root = ET.fromstring(svg)
        tips = [el.text for el in root.iter("{http://www.w3.org/2000/svg}title")]
        self.assertGreaterEqual(sum("NDCG@10" in (t or "") for t in tips), len(self.grid))


if __name__ == "__main__":
    unittest.main()
