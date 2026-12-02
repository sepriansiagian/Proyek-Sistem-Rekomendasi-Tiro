"""Tests for the W13 safeguards: one-time test opening, freeze integrity, Holm correction, CLI rules.

Run: python -m unittest discover -s tests -v
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_w13_final as T  # noqa: E402


class HolmTests(unittest.TestCase):
    def test_hand_computed(self):
        # sorted p: 0.01, 0.02, 0.04 -> 3*0.01, max(0.03, 2*0.02), max(0.04, 1*0.04)
        self.assertEqual([round(p, 10) for p in T.holm([0.04, 0.01, 0.02])], [0.04, 0.03, 0.04])

    def test_monotone_and_capped(self):
        adj = T.holm([0.5, 0.001, 0.6, 0.3])
        self.assertEqual(adj[2], 1.0)  # 0.6 cannot drop below the earlier step 2*0.5 = 1.0
        self.assertLessEqual(max(adj), 1.0)
        order = sorted(range(4), key=lambda i: [0.5, 0.001, 0.6, 0.3][i])
        self.assertEqual([adj[i] for i in order], sorted(adj))

    def test_none_is_skipped(self):
        self.assertEqual(T.holm([None, 0.02, 0.01]), [None, 0.02, 0.02])


class OneTimeMarkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_second_claim_is_refused(self):
        T.claim_test_run(self.tmp, {"opened_at": "2026-12-09T00:00:00+00:00", "git_commit": "abc1234"})
        with self.assertRaises(SystemExit) as ctx:
            T.claim_test_run(self.tmp, {"opened_at": "later"})
        self.assertIn("already opened", str(ctx.exception))
        # The original record is kept, not overwritten.
        record = json.loads((self.tmp / T.MARKER).read_text(encoding="utf-8"))
        self.assertEqual(record["git_commit"], "abc1234")


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.frozen = json.loads(T.FREEZE.read_text(encoding="utf-8"))

    def test_current_tree_matches_freeze(self):
        self.assertEqual(T.integrity_problems(self.frozen), [])

    def copy_tree(self, with_reverification=True):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        for name in T.FROZEN_CODE:
            shutil.copy(ROOT / name, tmp / name)
        (tmp / "configs").mkdir()
        shutil.copy(T.SEARCH_SPACE, tmp / "configs" / T.SEARCH_SPACE.name)
        if with_reverification and T.REVERIFY.is_file():
            shutil.copy(T.REVERIFY, tmp / "configs" / T.REVERIFY.name)
        return tmp

    def write_reverification(self, root, all_match):
        record = {"all_match": all_match,
                  "code_sha256_12": {name: T.W.sha(root / name) for name in T.FROZEN_CODE}}
        (root / "configs" / T.REVERIFY.name).write_text(json.dumps({"records": [record]}), encoding="utf-8")

    def test_changed_model_code_is_detected(self):
        tmp = self.copy_tree()
        with (tmp / "cp3_models.py").open("a", encoding="utf-8") as fh:
            fh.write("\n# tuned after freeze\n")
        problems = T.integrity_problems(self.frozen, root=tmp)
        self.assertEqual(len(problems), 1)
        self.assertIn("cp3_models.py", problems[0])

    def test_reverified_code_is_accepted(self):
        tmp = self.copy_tree(with_reverification=False)
        with (tmp / "cp3_models.py").open("a", encoding="utf-8") as fh:
            fh.write("\n# refactor that keeps the frozen metrics\n")
        self.write_reverification(tmp, all_match=True)
        self.assertEqual(T.integrity_problems(self.frozen, root=tmp), [])

    def test_failed_reverification_is_not_accepted(self):
        tmp = self.copy_tree(with_reverification=False)
        with (tmp / "cp3_models.py").open("a", encoding="utf-8") as fh:
            fh.write("\n# change that moved the metrics\n")
        self.write_reverification(tmp, all_match=False)
        problems = T.integrity_problems(self.frozen, root=tmp)
        self.assertTrue(any("cp3_models.py" in p for p in problems))

    def test_data_is_still_checked_when_code_is_skipped(self):
        changed = {**self.frozen, "provenance": {**self.frozen["provenance"], "data_sha256_12": "000000000000"}}
        problems = T.integrity_problems(changed, check_code=False)
        self.assertEqual(len(problems), 1)
        self.assertIn("train/validation", problems[0])


class ValidationTestOrderTests(unittest.TestCase):
    valid = pd.DataFrame({"user_id": ["u1"], "item_id": ["i1"], "timestamp": [100]})

    def test_test_before_validation_fails(self):
        test = pd.DataFrame({"user_id": ["u1"], "item_id": ["i2"], "timestamp": [50]})
        with self.assertRaises(AssertionError):
            T.check_after_validation(self.valid, test)

    def test_shared_pair_fails(self):
        test = pd.DataFrame({"user_id": ["u1"], "item_id": ["i1"], "timestamp": [200]})
        with self.assertRaises(AssertionError):
            T.check_after_validation(self.valid, test)

    def test_clean_split_passes(self):
        test = pd.DataFrame({"user_id": ["u1"], "item_id": ["i2"], "timestamp": [200]})
        self.assertTrue(T.check_after_validation(self.valid, test)["test_after_validation"])


class CliTests(unittest.TestCase):
    def setUp(self):
        quiet = contextlib.redirect_stderr(io.StringIO())  # argparse prints usage on error
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_open_test_requires_explicit_fit_on(self):
        with self.assertRaises(SystemExit):
            T.parse_args(["--open-test", "--test-file", "x.csv"])

    def test_open_test_requires_test_file(self):
        with self.assertRaises(SystemExit):
            T.parse_args(["--open-test", "--fit-on", "train"])

    def test_rehearsal_fits_on_train(self):
        self.assertEqual(T.parse_args(["--rehearsal"]).fit_on, "train")
        with self.assertRaises(SystemExit):
            T.parse_args(["--rehearsal", "--fit-on", "train+validation"])

    def test_reverify_code_takes_a_reason_only(self):
        self.assertEqual(T.parse_args(["--reverify-code", "refactor"]).reverify_code, "refactor")
        with self.assertRaises(SystemExit):
            T.parse_args(["--reverify-code", "x", "--fit-on", "train"])

    def test_modes_are_exclusive(self):
        with self.assertRaises(SystemExit):
            T.parse_args(["--rehearsal", "--open-test"])


if __name__ == "__main__":
    unittest.main()
