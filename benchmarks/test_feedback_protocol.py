"""Cross-check the public notebook and all feedback scoring paths."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.compare_engines import compare_engines
from benchmarks.replay_cellgemma_offline import format_batch_markdown, score_batch_export
from benchmarks.score_cellgemma import format_summary_table, score_trajectories
from notebooks.build_feedback import build
from simulator.cellgemma_loop import Response


class FeedbackProtocol(unittest.TestCase):
    def test_scoped_cache_and_current_run_only(self):
        calls = []
        with tempfile.TemporaryDirectory() as tmp, patch(
            "simulator.cellgemma_loop.residual", side_effect=lambda text, *args: text
        ):
            base = Path(tmp) / "cache.json"
            base.write_text('{"old": "unversioned"}')

            def backend(limit, rev="A", quantized=True):
                def generate(prompt):
                    calls.append(limit)
                    return {"text": str(limit), "tokens": limit}
                generate.cache_config = dict(revision=rev, limit=limit, four_bit=quantized)
                return Response(["A","B"], {"A":0,"B":0}, {"A":"A test","B":"B test"},
                                {}, generate, channels=[("A","B"),("B","A")], cache_path=base)

            x = np.array([1.,2.])
            small = backend(4096)
            small(x, 0)
            small(x, 1)
            resumed = backend(4096)
            self.assertEqual(resumed(x, 0), "4096")
            self.assertEqual(len(resumed.cache), 1)
            self.assertEqual(backend(8192)(x, 0), "8192")
            backend(8192, rev="B")(x, 0)
            backend(8192, quantized=False)(x, 0)
            self.assertEqual(calls, [4096, 4096, 8192, 8192, 8192])
            self.assertEqual(json.loads(base.read_text()), {"old":"unversioned"})

    def test_notebook_can_load_scorer_in_main(self):
        notebook = build()
        path = Path(__file__).parents[1] / "notebooks/CellGemma_Feedback.ipynb"
        self.assertEqual(json.loads(path.read_text()), json.loads(notebook))
        scope = {"__name__":"__main__"}
        source, = ["".join(c["source"]) for c in json.loads(notebook)["cells"]
                   if "Load frozen scorer" in c["source"][0]]
        exec(compile(source, "notebook scorer", "exec"), scope)
        self.assertTrue(callable(scope["score_trajectories"]))

    def setUp(self):
        self.genes = ["g1", "g2", "g3"]
        self.pops = ["aml", "lv10"]
        x = np.array([[1.,2.,3.],[3.,2.,1.]])
        self.actual = y = x + 0.5
        self.traj = dict(off=np.stack([x,x]), fixed=np.stack([x,x+0.2]),
                         exchange=np.stack([x,x+0.45]),
                         first_receives=np.stack([x,[y[0],x[1]]]),
                         second_receives=np.stack([x,[x[0],y[1]]]))

    def test_better_one_way_blocks_exchange(self):
        score = score_trajectories(self.traj, self.actual, self.genes, self.pops)
        comparison = compare_engines(self.traj, self.actual, self.genes, self.pops)
        self.assertIn("one_way", format_summary_table(score))
        self.assertEqual(score["wins"], 0)
        for entry in score["per_population"] + comparison["per_population"]:
            self.assertEqual(entry["metrics"]["one_way"]["full_mae"], 0)
        for entry in comparison["per_population"]:
            self.assertFalse(entry["candidate_summary"]["cellgemma_raw"]["strict_gate_pass"])

    def test_require_both_directions_and_matching_steps(self):
        for bad in [dict(first_receives=None), dict(second_receives=self.traj["exchange"]),
                    dict(first_receives=self.traj["first_receives"][[0,0,1]])]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                score_trajectories({**self.traj, **bad}, self.actual, self.genes, self.pops)

    def test_batch_reports_one_way_and_duplicate_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            pair_ids = ["PARCEV__LV10_2441", "PARCHW__LV10_2441"]
            np.savez(path/"batch.npz", genes=self.genes, populations=self.pops,
                     pair_ids=pair_ids, **{k:np.stack([v,v]) for k,v in self.traj.items()})
            names = [f"GSM{acc}:{p}" for acc in (8037185,8037188) for p in self.pops]
            (path/"out.tsv").write_text("Geneid\t" + "\t".join(names)+"\n" +
                "".join(g+"\t1\t2\t1\t2\n" for g in self.genes))
            report = score_batch_export(path/"batch.npz", path/"out.tsv")
            self.assertIn("one_way", report["controls"])
            self.assertIn("one_way", report["per_population"][0]["metrics"])
            self.assertIn("GSM8037188", format_batch_markdown(report))
