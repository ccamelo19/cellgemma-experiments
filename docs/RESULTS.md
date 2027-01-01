# What did the two populations tell us?

**The pilot found a small improvement over unchanged expression. It did not establish that reciprocal feedback adds predictive value.** The decisive comparison holds the sending partner at day zero while allowing the receiver to change. If that forecast is just as accurate, feedback has yet to earn its place.

[Explore the scores in Colab](https://colab.research.google.com/github/ccamelo19/cellgemma-experiments/blob/main/notebooks/00_feedback_results.ipynb) · [Scoring protocol](../benchmarks/PROTOCOL.md) · [Propose a study](PROJECT.md)

## CellGemma on one donor pair

Both CellGemma development runs used the same [GSE254282](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE254282) pair. The initial profiles represent PAPZCL AML and LV10 072 T cells. The evaluator inferred the population labels in the mixed 24-hour sample [GSM8037180](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8037180) by similarity to the starting profiles. This may favour predictions close to baseline.

We scored the mean absolute error (MAE) across all 36,601 measured features on the log1p counts-per-million scale. Smaller is better. The two-way prediction must beat every available control in both populations. Comparisons use unrounded scores.

| Population | Run | Day zero | Fixed sender | Two-way | Best control | Result |
|---|---|---:|---:|---:|---:|---|
| AML | [2,048](../benchmarks/reports/cellgemma_2048.json) | 0.231733 | 0.233298 | 0.233298 | 0.230118 midpoint | Loss |
| T cells | [2,048](../benchmarks/reports/cellgemma_2048.json) | 0.152545 | 0.152534 | 0.152534 | 0.152534 fixed | Tie |
| AML | [4,096](../benchmarks/reports/cellgemma_4096.json) | 0.231733 | 0.231708 | 0.231708 | 0.230118 midpoint | Loss |
| T cells | [4,096](../benchmarks/reports/cellgemma_4096.json) | 0.152545 | 0.151943 | 0.151943 | 0.151943 fixed | Tie |

### Why a good-looking prediction can be misleading

At 4,096 tokens, 2,584 T-cell features changed from day zero. **Zero** differed from the fixed-sender forecast. The model predicted change without a measurable contribution from updating the sender. Only three AML features changed from baseline. All three had the correct direction, so the saved directional precision was 1.0. Its denominator was three, even though the metric is called P@20. The [scorer](../benchmarks/score_cellgemma.py) considers up to 20 nonzero changes.

| Setting | Earlier run | Later run |
|---|---:|---:|
| Generation limit | 2,048 tokens | 4,096 tokens |
| Available channels | 6 | 31 |
| Maximum channels used per receiver | 2 | 1 |
| Expression threshold | Unspecified | 0.5 |
| Truncated generations | 3 / 7 | 5 / 7 |
| Features differing from fixed sender, AML / T cells | 2 / 0 | 3 / 0 |

Both runs used two synchronous updates, 4-bit CellGemma E4B and the PARSE decoder. An update has no calibrated duration. Channel selection and filtering changed between runs, so a difference cannot be attributed to the token budget alone. Truncation can distort the decoded rankings. Neither run is independent confirmation.

Each linked JSON contains model and export identifiers, settings, change counts and the saved score report. The forecasts and held-out matrices stay outside Git. We checked both exports against their original measurements with the current scorer. The saved scores reproduced exactly. The walkthrough recomputes comparisons from those scores.

## CytoSig on eight nominal pairs

This is a separate mechanistic model. The [registration](../benchmarks/GSE254282.md) specifies the inputs, inferred labels, priors and prediction hash. The [sample report](../benchmarks/reports/GSE254282.json) includes all four AML donors crossed with both T-cell donors. The candidate beat the 99% scaling control in both populations, but other controls were better.

| Population | CytoSig v2 MAE | Best control MAE | Best control |
|---|---:|---:|---|
| AML | 0.2661362 | 0.2370105 | Midpoint |
| T cells | 0.1776501 | 0.1774086 | Pooled persistence |

### Duplicate library

The raw count matrices and barcode lists for `GSM8037185` and `GSM8037188` are byte-identical after decompression. These two donor labels correspond to one measured library. They can yield different population summaries because the classifier uses different day-zero references for each label. The identity of the correct donor remains unresolved.

The original scores retain both labels. Re-averaging saved errors after dropping either label, or both, gives the following **post hoc** sensitivity check. Each entry is candidate MAE minus the best remaining control. Positive values favour the control.

| Omitted | Pairs retained | AML | T cells |
|---|---:|---:|---:|
| Neither | 8 | +0.0291258 | +0.0002415 |
| GSM8037185 | 7 | +0.0272913 | +0.0000005 |
| GSM8037188 | 7 | +0.0296358 | +0.0000020 |
| Both | 6 | +0.0275806 | +0.0000023 |

The strict decision stays the same. After exclusions, swapping the partner produces a slightly lower T-cell error. These small differences are descriptive. The runs share donors and the genes are not independent replicates.

```sh
python scripts/replay_summary.py --sensitivity
```

## Other evidence

- The [mouse melanoma](../benchmarks/reports/GSE264477.json) and [human assembloid](../benchmarks/reports/GSE168405.json) JSON files contain frozen control comparisons. Their role is to establish baselines.
- The [historical single-agent audit](AUDIT_AND_REPLAY.md#do-the-saved-predictions-beat-simple-baselines) found that CellGemma beat two simple baselines on 15 of 28 conditions, falling to 14 of 28 on a common gene panel. This experiment evaluates a different task.
- The [upstream Phase 32 results](https://github.com/nminusonee/cellduo-replays/blob/e8db26d/experiments/phase32_gse254282/gse254282_stage_b_report.json) use a different simulator and metric. They reuse GSE254282, so they do not count as an independent study for this fork.
