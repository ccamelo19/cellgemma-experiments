"""Regression checks for the public freeze and score commands."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class ReplayTests(unittest.TestCase):
    def test_outcome_mutation(self):
        runner = Path(__file__).resolve().with_name("replay.py")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "initial.tsv").write_text("Geneid\ta\ng\t1\n")
            (root / "design.tsv").write_text(
                "sample_id\tpopulation\tarm\ttime_hours\trole\n"
                "a\tCD8\tshared\t0\tinitial\n"
                "b\tCD8\tWT\t12\toutcome\n"
            )
            predictions = []
            errors = []
            for value in (1, 15):
                (root / "outcome.tsv").write_text(f"Geneid\tb\ng\t{value}\n")
                frozen = f"frozen-{value}.json"
                score = f"score-{value}.json"
                subprocess.run([sys.executable, str(runner), "freeze", "initial.tsv",
                                "design.tsv", frozen, "--units", "RPKM"], cwd=root, check=True)
                predictions.append((root / frozen).read_bytes())
                subprocess.run([sys.executable, str(runner), "score", frozen,
                                "outcome.tsv", "design.tsv", score], cwd=root, check=True)
                errors.append(json.loads((root / score).read_text())["by_sample"][0]["mae_log1p"])
            self.assertEqual(predictions[0], predictions[1])
            self.assertEqual(errors[0], 0)
            self.assertGreater(errors[1], 0)

    def test_missing_gene_rejected(self):
        from replay import evaluate, freeze

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            design = root / "design.tsv"
            design.write_text(
                "sample_id\tpopulation\tarm\ttime_hours\trole\n"
                "a\tCD8\tshared\t0\tinitial\n"
                "b\tCD8\tWT\t12\toutcome\n"
            )
            initial = root / "initial.tsv"
            outcome = root / "outcome.tsv"
            initial.write_text("Geneid\ta\ng\t1\nh\t1\n")
            outcome.write_text("Geneid\tb\ng\t1\nh\t15\n")
            frozen = json.loads(json.dumps(freeze(initial, design, "RPKM")))
            del frozen["predictions"][0]["predicted_expression"]["h"]
            with self.assertRaisesRegex(ValueError, "entire measured gene panel"):
                evaluate(frozen, outcome, design)
