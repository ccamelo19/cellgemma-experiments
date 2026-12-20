import json
import unittest

from scripts.audit_interaction_inputs import DATA, audit


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(DATA.read_text())

    def test_counts(self):
        result = audit(self.data)
        self.assertEqual(result["both_complete"], 7)
        self.assertEqual(result["complete_trajectories"], 0)
        self.assertEqual(result["skipped"], 13)
        self.assertEqual(set(result["pairs_per_arm"].values()), {5})

    def test_changed_summary(self):
        self.data["summary"][0]["engaged_pct"] += 1
        with self.assertRaisesRegex(ValueError, "engaged_pct"):
            audit(self.data)

    def test_duplicate(self):
        self.data["trajectories"].append(self.data["trajectories"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit(self.data)
