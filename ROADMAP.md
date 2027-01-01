# CellDuo research roadmap

**Current phase · Independent validation.** The first replay exercises the full workflow. The evidence is still limited to development data. A useful next study would pair the same receiver with more than one partner and measure both sides separately.

## Next experiment

1. Identify a previously unused, two-sided study. Record any overlap with existing data, model training and [upstream studies](https://github.com/nminusonee/cellduo-replays/blob/main/BURN_TABLE.md).
2. Agree on the primary endpoint, independent biological units, a meaningful margin relative to assay variation and rules for missing or truncated predictions.
3. Freeze each model, configuration and control on the same inputs. Record the prediction hashes before the evaluator accesses the outcomes.
4. Ask whether feedback improves on fixed senders and whether the correct partner improves on a swapped partner. Report all comparisons by population and donor.

[Propose a collaboration](docs/PROJECT.md) · [Evaluation protocol](benchmarks/PROTOCOL.md)

## Development checks still open

- Test the 8,192-token configuration with 31 channels and the 0.5 expression threshold using the corrected cache. Record completion, repetition stops and the number of changed features.
- Run the CellGemma feedback batch across the four AML and two LV10 donors. Resolve the duplicated library or retain an explicit sensitivity analysis. The current eight-pair score table belongs to CytoSig.
- Check inferred GSE254282 population labels against independently supplied identities if available. Keep this study in the development set.
- Recover the exact priors and verify the contact and time labels before drawing conclusions from historical PDAC comparisons.

## Experiment record

| Date | Evidence | Outcome |
|---|---|---|
| 2026-12-20 | [Saved single-agent audit](docs/AUDIT_AND_REPLAY.md) | 15 of 28 conditions beat both baselines, 14 on a common panel |
| 2026-12-21 | [Frozen CytoSig v2 replay](benchmarks/GSE254282.md) | Neither primary population beat all controls |
| 2026-12-23 | [CellGemma, 2,048 tokens](benchmarks/reports/cellgemma_2048.json) | One donor pair, 3 of 7 generations truncated |
| 2026-12-24 | [CellGemma, 4,096 tokens](benchmarks/reports/cellgemma_4096.json) | Same pair, 5 of 7 truncated, T-cell prediction tied fixed sender |
| 2027-01-01 | [Replay audit](docs/RESULTS.md) | Reproduced both saved score reports and checked duplicate sensitivity. Added regression tests for cache reuse, one-way controls and notebook scoring. |
