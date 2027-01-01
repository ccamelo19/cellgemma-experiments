# CellDuo

**Does two-way communication help predict how gene expression changes when two cell populations share a culture?**

CellDuo starts with a gene expression profile for each population. It predicts how both profiles change, then compares those forecasts with measurements taken later. One model uses **CellGemma E4B** to predict how a cell population responds to a signal from its partner. The other uses **CytoSig** reference profiles measured in cytokine experiments.

[**Open the results in Colab ↗**](https://colab.research.google.com/github/ccamelo19/cellgemma-experiments/blob/main/notebooks/00_feedback_results.ipynb)  ·  [Read the results](docs/RESULTS.md)  ·  [Propose a collaboration](docs/PROJECT.md)

![Two populations start with measured RNA profiles. A fixed-sender model reuses day-zero signals. A two-way model updates both senders before comparison with the same held-out measurements.](docs/feedback.svg)

## What did the pilot show?

We tested CellGemma on one human acute myeloid leukaemia (AML) and T-cell pair from [GSE254282](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE254282). In the 4,096-token run, the two-way model predicted both 24-hour profiles slightly more accurately than carrying day-zero values forward. **We have yet to show that feedback itself improves accuracy.** The T-cell forecast matched the fixed-sender control exactly, and a simple midpoint predicted the AML profile more accurately.

| Population | Day zero | Fixed sender | Two-way | Best control |
|---|---:|---:|---:|---|
| AML | 0.231733 | 0.231708 | 0.231708 | 0.230118 · midpoint |
| T cells | 0.152545 | 0.151943 | 0.151943 | 0.151943 · fixed sender |

Lower mean absolute error is better. The [4,096-token run](benchmarks/reports/cellgemma_4096.json) scored all 36,601 features in log1p CPM. Five of seven model responses hit the token limit. Labels were inferred. The [full report](docs/RESULTS.md) covers both runs, the separate CytoSig benchmark and the duplicate sample check.

## Try it

The [results notebook](notebooks/00_feedback_results.ipynb) lets you switch between runs and controls on a CPU. For the same comparison in a terminal, run the following from the repository root with Python 3.12 or newer. It uses the saved scores and the standard library.

```sh
python scripts/replay_summary.py
```

| I want to… | Start here |
|---|---|
| Test a new paired dataset | [Collaboration brief](docs/PROJECT.md) · [Evaluation protocol](benchmarks/PROTOCOL.md) |
| Run CellGemma on a GPU | [Notebook guide](notebooks/README.md) · [Feedback loop](simulator/cellgemma_loop.py) |
| Inspect the mechanistic model | [CytoSig operator](simulator/pairwise_cytosig.py) · [Spatial simulation](simulator/spatial_rollout.py) |
| Explore a synthetic example | [Download the offline simulator](https://raw.githubusercontent.com/ccamelo19/cellgemma-experiments/main/simulator/lab.html) and open the saved HTML file |
| Reproduce the checks | [Setup and tests](docs/DEVELOPMENT.md) · [Roadmap](ROADMAP.md) |
| Find the original 13 experiment rounds | [Archive guide](docs/archive/README.md) · [Independent reanalysis](docs/AUDIT_AND_REPLAY.md) |

## Work with us

We’re looking for a group with **paired baseline and follow-up RNA measurements for both populations**, ideally across several donors. A public accession or a short description of the study design is enough to [propose a study](docs/PROJECT.md#start-with-the-design). Please keep private data out of GitHub.

This research prototype builds on [George Valatka’s CellduoReplay](https://github.com/nminusonee/CellduoReplay) and uses [Google’s CellGemma E4B](https://huggingface.co/google/cellgemma-e4b). The [upstream replay archive](https://github.com/nminusonee/cellduo-replays) tracks separate experiments. [Code and data credits](docs/DEVELOPMENT.md#credits) · [Quick guide for AI agents](AGENTS.md)
