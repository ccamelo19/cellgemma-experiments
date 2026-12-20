import json
import unittest

from validation_summary import METRICS, condition_errors, report, summarize


class ValidationSummaryTests(unittest.TestCase):
    def setUp(self):
        self.archive = json.loads(METRICS.read_text())["saved_single_agent_decoder_benchmark"]

    def test_archive(self):
        data = report(self.archive)
        self.assertEqual(data["overall"]["conditions"], 28)
        self.assertEqual(data["overall"]["beats_both"], 15)
        self.assertEqual(data["by_panel_size"][4]["beats_both"], 0)
        self.assertEqual(data["by_panel_size"][5]["beats_both"], 15)

    def test_repeated_runs_do_not_reweight_conditions(self):
        rows = self.archive["by_group"]
        first = rows[0]
        second = next(r for r in rows if r["condition"] != first["condition"])
        baseline = summarize(list(condition_errors(dict(by_group=[first, second],
                             matched_groups=2, matched_conditions=2)).values()))
        repeat = dict(first, regime="repeat")
        duplicate = summarize(list(condition_errors(dict(by_group=[first, second, repeat],
                              matched_groups=3, matched_conditions=2)).values()))
        self.assertEqual(baseline, duplicate)

    def test_tie_is_not_a_win(self):
        data = summarize([(4, 1, 1, 2)])
        self.assertEqual(data["beats_both"], 0)
        self.assertEqual(data["ties_best"], 1)

    def test_incomplete_or_invalid(self):
        rows = self.archive["by_group"]
        row = rows.pop()
        with self.assertRaises(ValueError):
            condition_errors(self.archive)
        rows.append(row)
        row["metrics"]["mean_delta_shared"]["raw"]["mae_ln"] = float("nan")
        with self.assertRaises(ValueError):
            condition_errors(self.archive)
