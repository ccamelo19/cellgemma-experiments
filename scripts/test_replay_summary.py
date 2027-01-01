import json
import unittest
from pathlib import Path

from notebooks.build_walkthrough import build
from scripts.replay_summary import runs, sensitivity


class ReplaySummaryTests(unittest.TestCase):
    def test_source_and_walkthrough_agree(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/00_feedback_results.ipynb"
        notebook = json.loads(path.read_text())
        self.assertEqual(notebook, build())
        scope = {}
        code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        exec(code[0], scope)
        for run, rows in runs():
            self.assertEqual(scope["runs"][str(run["limit"])]["errors"], rows)
            self.assertEqual(run["exchange_vs_fixed_changed"][1], 0)
            self.assertEqual(rows["LV10 072"]["exchange"], rows["LV10 072"]["fixed"])

    def test_excluding_duplicate_does_not_reverse_decision(self):
        checks = list(sensitivity())
        self.assertEqual(len(checks), 8)
        for omitted, pop, candidate, control, value in checks:
            with self.subTest(omitted=omitted, population=pop, control=control):
                self.assertGreater(candidate, value)
