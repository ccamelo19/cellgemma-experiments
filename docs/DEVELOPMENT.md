# Run and verify CellDuo

## Inspect the published results

From the repository root, use Python 3.12 or newer. These commands use the standard library and the files in this repository.

```sh
python scripts/replay_summary.py --sensitivity
python scripts/validation_summary.py
python benchmarks/compare_replay.py
```

The first command checks the two archived CellGemma comparisons and re-averages the CytoSig scores with different duplicate exclusions. The second summarises the historical single-agent controls. The third compares the older numerical models. A failed scientific comparison is a valid script result.

## Run the test suites

Use Linux with system Python, Node.js for the browser simulator tests and Bubblewrap for the isolated prediction tests. The isolation scripts use `/usr/bin/python` and expect a compatible Linux filesystem layout. Run from the repository root.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B -m unittest discover -s simulator
python -B -m unittest discover -s benchmarks
python -B -m unittest discover -s scripts
```

The two tests that use local GSE254282 day-zero files skip when those files are absent. Synthetic fixtures cover the same interfaces. GPU inference is separate. Follow the [notebook guide](../notebooks/README.md) for the optional Colab path.

## Where to look

| Question | Code |
|---|---|
| How are sender signals selected and responses cached? | [CellGemma loop](../simulator/cellgemma_loop.py) |
| How are signed response profiles combined with ligand and receptor expression? | [CytoSig operator](../simulator/pairwise_cytosig.py) |
| How do multiple neighbours contribute? | [Spatial rollout](../simulator/spatial_rollout.py) |
| What can the prediction process see? | [Frozen replay](../benchmarks/frozen_replay.py) · [Isolated launcher](../benchmarks/freeze_isolated.sh) |
| Which controls must the forecast beat? | [Scorer](../benchmarks/score_cellgemma.py) · [Regression tests](../benchmarks/test_feedback_protocol.py) |

The CellGemma cache separates token limits, model revisions, precision and decoding settings. An unversioned cache is left untouched. Exports include only responses used during that run. The notebook records the model revision resolved at launch. For a new independent study, preselect and verify the revision before scoring.

## Credits

This fork combines the original CellGemma experiments, independent replay checks by [ccamelo19](https://github.com/ccamelo19) and simulator code based on [nminusonee/CellduoReplay at a992e79](https://github.com/nminusonee/CellduoReplay/tree/a992e79b7e2985d9fa2e76eb66558991c89f01f4). The verified local snapshot was `1454e65`. The [upstream project](https://github.com/nminusonee/CellduoReplay) has continued to evolve. Results, release numbers and performance benchmarks from that project belong to their respective versions.

See the [Cell Replay Lab](licenses/cell-replay-lab.txt) and [CellduoReplay](licenses/cellduo-replay.txt) licence notices for the imported software. The [CellGemma model](https://huggingface.co/google/cellgemma-e4b), [CytoSig](https://github.com/data2intelligence/CytoSig), [OmniPath](https://omnipathdb.org/) and [GEO data sources](../benchmarks/manifest.tsv) have their own terms. Model weights, raw matrices and external prior downloads are excluded from this release.
