import json
import os
import unittest
from pathlib import Path

from retest_archive import METRICS, retest

ROOT = Path(os.environ.get("TAHOE_ARCHIVE", METRICS.parents[1] / "experiments/tahoe_drug_screen"))


@unittest.skipUnless(ROOT.exists(), "Requires archived predictions and validation tables")
class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.archive = json.loads(METRICS.read_text())["saved_single_agent_decoder_benchmark"]

    def test_fixed_panel(self):
        result = retest(ROOT, self.archive)
        self.assertEqual(len(result["common_genes"]), 4)
        self.assertEqual(result["original"]["conditions"], 28)
        self.assertEqual(result["common"]["conditions"], 28)
        self.assertEqual(result["common"]["mae_ln"]["raw"], 0.459316)
        self.assertEqual(result["common"]["beats_both"], 14)
        self.assertEqual(result["reduced_before"]["conditions"], 17)
        self.assertEqual(result["reduced_after"]["beats_both"], 14)

    def test_changed_reference_is_rejected(self):
        self.archive["by_group"][0]["metrics"]["mean_delta_shared"]["raw"]["mae_ln"] += 1
        with self.assertRaisesRegex(ValueError, "differ from the archive"):
            retest(ROOT, self.archive)
