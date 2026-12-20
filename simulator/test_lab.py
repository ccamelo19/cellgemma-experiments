"""Run the browser's actual numeric code with Node and compare with Python."""
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "benchmarks"))
from synthetic import State, trajectory

HTML = (HERE / "lab.html").read_text()
ENGINE = HTML.split('<script id="engine">')[1].split("</script>")[0]
EXAMPLE = json.loads((HERE / "example.json").read_text())


def run(env):
    script = ENGINE + '\nconsole.log(JSON.stringify(simulate(JSON.parse(process.argv[1]))));'
    return subprocess.run(["node", "-e", script, json.dumps(env)],
                          capture_output=True, text=True)


@unittest.skipUnless(shutil.which("node"), "Node required for browser model tests")
class SimulatorTests(unittest.TestCase):
    def test_example_and_phase_boundaries(self):
        embedded = HTML.split('id="example">')[1].split("</script>")[0]
        self.assertEqual(json.loads(embedded), EXAMPLE)
        rows = json.loads(run(EXAMPLE).stdout)
        self.assertEqual(len(rows), 51)
        self.assertEqual([rows[i]["phase"] for i in (0, 12, 13, 30, 31, 50)],
                         [0, 1, 2, 2, 3, 3])
        self.assertAlmostEqual(rows[13]["x"], 0.15 + 0.12 * (0.95 - 0.15))
        self.assertAlmostEqual(rows[13]["a"], rows[12]["a"] +
                               0.04 * (rows[12]["b"] - rows[12]["a"]) +
                               0.12 * (0.95 - rows[12]["a"]))

    def test_python_parity(self):
        for ab, ba in ((0.1, 0.2), (0, 0.2), (0.5, 0.5), (0, 0)):
            env = dict(EXAMPLE, exchange=[ab, ba], phases=EXAMPLE["phases"][:1])
            states = trajectory(State(*env["initial"], 1, ab, ba), 12)
            for row, state in zip(json.loads(run(env).stdout), states, strict=True):
                self.assertEqual((row["step"], row["a"], row["b"]), (state.step, state.a, state.b))

    def test_disabled_exchange(self):
        for row in json.loads(run(dict(EXAMPLE, exchange=[0, 0])).stdout):
            self.assertEqual((row["a"], row["b"]), (row["x"], row["y"]))

    def test_rejected_inputs(self):
        for change in (dict(version=2), dict(outcome=[0, 0]), dict(initial=[True, 1]),
                       dict(exchange=[1, 0]), dict(phases=[]), dict(phases=[None]),
                       dict(phases=[dict(EXAMPLE["phases"][0], steps=10001)])):
            with self.subTest(change=change):
                result = run(dict(EXAMPLE, **change))
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")


@unittest.skipUnless(shutil.which("node"), "Node required for geometry tests")
class SpatialTests(unittest.TestCase):
    def points(self, layout, radius):
        script = ENGINE + '\nconsole.log(JSON.stringify(neighborhoods(process.argv[1], Number(process.argv[2]))));'
        return json.loads(subprocess.check_output(["node", "-e", script, layout, str(radius)]))

    def test_layout_comparison(self):
        import math
        positions = set()
        for layout, covered in (("mixed", 126), ("split", 24), ("sectors", 47)):
            points = self.points(layout, 22)
            coords = {(p["x"], p["y"]) for p in points}
            self.assertEqual(len(coords), 126)
            self.assertTrue(all(math.hypot(*pos) <= 100 for pos in coords))
            if positions:
                self.assertEqual(coords, positions)
            positions = coords
            self.assertEqual(sum(p["group"] == "A" for p in points), 63)
            self.assertEqual(sum(p["other"] > 0 for p in points), covered)
            for p in points:
                def distance(q):
                    return math.hypot(p["x"] - q["x"], p["y"] - q["y"])
                other = [q for q in points if q["group"] != p["group"]]
                nearest = points[p["nearest"] - 1]
                self.assertIn(nearest, other)
                self.assertAlmostEqual(distance(nearest), min(map(distance, other)))
                self.assertAlmostEqual(p["distance"], distance(nearest))

    def test_radius_limits_exclude_self(self):
        for radius, counts in ((0, (0, 0)), (200, (62, 63))):
            for p in self.points("mixed", radius):
                self.assertEqual((p["same"], p["other"]), counts)
