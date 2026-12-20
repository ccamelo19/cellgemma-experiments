# Cell Replay Lab

**Can a simulation predict what a lab will measure when two cell populations share an environment?**

Cell Replay Lab is a research project and evaluation harness for exploring that question. The goal is to start with the recorded conditions of an experiment, predict how gene expression changes in each population, then compare those predictions with measurements held back from the simulation.

The current benchmarks cover baseline predictions and synthetic tests. Reproducing real co-culture outcomes remains an open question.

## Run in Google Colab or Kaggle

Open a Colab link and choose **Run all**. For Kaggle, download the notebook from GitHub, import the `.ipynb` in a notebook session, and enable Internet.

| Notebook | Colab | Output |
|---|---|---|
| [02 · Co-culture controls](notebooks/02_coculture_controls.ipynb) | [Open in Colab](https://colab.research.google.com/github/nminusonee/cellgemma-experiments/blob/main/notebooks/02_coculture_controls.ipynb) | CSV and chart for three numerical models |
| [03 · Runtime check](notebooks/03_runtime_check.ipynb) | [Open in Colab](https://colab.research.google.com/github/nminusonee/cellgemma-experiments/blob/main/notebooks/03_runtime_check.ipynb) | GPU and public configuration diagnostics in JSON |

## Run the synthetic simulator

Download [lab.html](simulator/lab.html) using GitHub’s **Download raw file** button and open it in a browser. The example runs immediately, entirely offline. No account, GPU, server, or package installation is needed.

1. Edit the two starting values and the fraction each receives from the other.
2. Add or remove phases. Each phase sets a duration, a target for each value, and the fraction of the remaining distance to move per step.
3. Select **Run simulation**. Drag the slider to inspect any step. Dashed lines show the same schedule with exchange disabled.
4. Export the trajectory as CSV or save the environment as JSON. Drag a saved file onto the import area to reproduce the run. See [example.json](simulator/example.json).

Each population is represented by one dimensionless number. Targets are external inputs to a toy equation and are unrelated to held-out measurements. The output is synthetic and cannot be used as a biological prediction or a benchmark submission.

### Explore distance in the dish

Choose **Spatial layout** in the same file to compare three arrangements of 63 points per group on the same six rings. Pick any point or move the position slider to inspect its nearest neighbor from the other group, and export the layout as CSV.

## Explore the project

- [Project overview](docs/PROJECT.md) explains what a replay should show.
- [Benchmark protocol](benchmarks/PROTOCOL.md) describes the public GEO datasets (`GSE168405`, `GSE243039`, `GSE264477`) and evaluation rules.
- [Model reference](docs/model_reference.md) documents CellGemma input/output formatting notes.

Compare saved predictions against the best control in each group offline with:

```sh
python -B benchmarks/compare_replay.py
```

Run the local unit tests from the repository root:

```sh
python -B -m unittest discover -s benchmarks
python -B -m unittest discover -s simulator  # requires Node.js to test the embedded JS
```

## Earlier CellGemma Stress-Test & Diagnostics

The earlier single-agent Tahoe-100M, K562 CRISPR, and heuristic tumor–T-cell stress tests (and their zero-GPU reproducible failure-mode audit) have been moved to a dedicated standalone repository:

- **[nminusonee/cellgemma-diagnostics](https://github.com/nminusonee/cellgemma-diagnostics)**
