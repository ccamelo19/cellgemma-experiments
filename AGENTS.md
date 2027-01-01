# CellDuo at a glance

CellDuo tests whether modelling two-way communication improves forecasts of gene expression in co-culture. Starting from day-zero RNA profiles, it updates both populations simultaneously. A fixed-sender control lets each receiver change while its partner keeps sending the original signal. Comparing those forecasts tests whether feedback adds predictive value.

This research fork contains a [CellGemma E4B feedback loop](simulator/cellgemma_loop.py), a [CytoSig model](simulator/pairwise_cytosig.py) and scoring tools. In the saved 24-hour AML and T-cell example, neither CellGemma run beat every control in either population. The runs share one donor pair, use inferred labels and include truncated generations. The eight-pair CytoSig study has seven distinct endpoint libraries. Independent validation is open.

- Start with [the walkthrough](notebooks/00_feedback_results.ipynb) or run `python scripts/replay_summary.py` offline.
- See [results](docs/RESULTS.md) and [collaboration goals](docs/PROJECT.md). Keep outcomes separate until predictions are frozen.
- [Earlier single-agent experiments](docs/archive/README.md) and [upstream CellduoReplay](https://github.com/nminusonee/CellduoReplay) have separate results. Attribute each finding to its own experiment.
