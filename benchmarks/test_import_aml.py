import gzip
import json
import tempfile
import unittest
from pathlib import Path

from import_aml import DAY_ZERO, H24, import_initial


class ImportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dest = self.root / "out"
        for ids in DAY_ZERO.values():
            for gsm in ids:
                self.write(gsm, "features.tsv", "id1\tA\tGene Expression\nid2\tA\tGene Expression\n")
                self.write(gsm, "barcodes.tsv", "a\nb\n")
                self.write(gsm, "matrix.mtx", "%%MatrixMarket matrix coordinate integer general\n"
                           "2 2 2\n1 1 3\n1 2 5\n")

    def write(self, gsm, name, data):
        (self.root / f"GSM{gsm}_test_{name}.gz").write_bytes(gzip.compress(data.encode()))

    def test_only_starts_and_full_panel(self):
        for ids in H24.values():
            for gsm in ids:
                self.write(gsm, "matrix.mtx", "forbidden")
        import_initial(self.root, self.dest)
        header, first, second = (self.dest / "initial.tsv").read_text().splitlines()
        self.assertEqual(len(header.split()), 11)
        self.assertEqual(first.split(), ["id1"] + ["8"] * 10)
        self.assertEqual(second.split(), ["id2"] + ["0"] * 10)
        self.assertEqual(len(json.loads((self.dest / "inputs.json").read_text())["files"]), 30)

    def test_reject_panel_drift(self):
        self.write(8037177, "features.tsv", "id1\tB\tGene Expression\nid2\tA\tGene Expression\n")
        with self.assertRaisesRegex(ValueError, "panel"):
            import_initial(self.root, self.dest)
        self.assertFalse(self.dest.exists())
