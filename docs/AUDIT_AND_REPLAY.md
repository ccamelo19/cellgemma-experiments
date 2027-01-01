# Saved-run audit and expression replay

## Audit of the 13 historical rounds

Run `python -B scripts/verify_all_claims.py` with the tracked raw JSON files in place.
This regenerates [the canonical metrics](../scripts/verified_metrics.json) on CPU.

- **Stop evidence.** Round 3 saved a cap-based flag and no engine finish reason.
  Each of its three factorial comparisons has 30 unknown combination statuses.
  Rounds 10–12 and direct CD8 Stage A retain documented engine-based flags;
  Round 13 retains the engine reason itself. The JSON includes counts and evidence
  per arm. One COLO 205 input/seed is the only completed match across all three
  factorial arms in any comparison. Its score interaction is −0.065, compared
  with −0.197 across all 30 matched seeds. Five of the nine direct CD8 comparisons
  have one completed seed pair each. Four have zero. These subsets are
  descriptive and can select for outputs that tend to terminate.
- **Experimental units.** The paired tests are summaries of variation across
  model inputs. Each tumor line draws ten inputs from two to three wells on one
  plate. The direct CD8 test draws ten inputs from one donor. Mixed-well
  pseudobulks cannot be assigned to a single well. The verifier tabulates
  effects for identifiable single-well inputs and equal-weights wells where
  two or more are represented. Hs 766T has three eligible inputs from
  one well. No comparison has two wells represented by single-well inputs. The audit includes a per-gene decomposition of the score
  interaction, including the clipped CD274 penalty.
- **Decoder baselines.** Saved single-agent predictions are joined by recorded
  cell line, compound label and dose to the archived A549, COLO 205 and HT-29
  measurements and the published top/bottom extracts of the Tahoe ranking.
  XRK3F2 is excluded because the queried salt form differs. Measured log2 fold
  changes are converted to natural-log units before computing MAE. Results include
  gene coverage, Spearman correlation, direction agreement and an across-drug
  view stratified by source, line and gene. The constant mean baseline is recovered
  to saved precision from Round 10's decoded values minus residuals for five
  tracked genes. Twelve HLA-C records yield zero in both fields and disagree
  with the dominant baseline. This count is reported alongside the reconstructed
  values. Scores are descriptive because the archive is selected and model
  training overlap is possible.
- **Round 13 deduplication.** The archive supports paired raw/deduplicated
  scoring for COLO 205 with Afatinib only. For the five genes with the mean
  baseline, R0 raw MAE is 0.072, deduplicated MAE is 0.075 and mean-baseline MAE
  is 0.079. Deduplication lowers five-gene MAE in four other regimes.
  The 11-gene Pearson improvement in R0 and the five-gene MAE increase answer
  different questions.

## First replay results

The scientific test is whether a simulator can predict measured expression
from initial population profiles and recorded external conditions. The first
implemented prediction keeps the initial mean expression fixed. The score
is mean absolute error per gene in log1p units, averaged over outcome samples.
For an unchanged-state predictor, endpoint error equals change error relative
to that same initial mean. Full sample-level results and hashes are recorded
in the baseline files.

| Public study | Primary endpoint | Population | Persistence MAE |
| --- | --- | --- | ---: |
| [GSE264477](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264477) WT | 12 h | Melanoma | 0.08109 |
| GSE264477 WT | 12 h | CD8 | 0.10691 |
| GSE264477 OVA | 12 h | Melanoma | 0.10032 |
| GSE264477 OVA | 12 h | CD8 | 0.10795 |
| [GSE168405](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE168405) | Day 4 | Epithelium | 0.49950 |
| GSE168405 | Day 4 | Stroma | 0.48380 |

GSE264477 is a mouse melanoma–CD8 co-culture. It measures T cells interacting
with a cancer cell line. Its 35,976 genes are scored on log1p RPKM, with shared
CD8 time-zero profiles across WT and OVA. The 6 h profiles are secondary
outcomes. Each time/arm/population group has two outcome samples. Replicate
labels are used to join matrix columns to GEO and do not establish pairing
across harvests.

GSE168405 models human endometrial differentiation in an established
assembloid. Use it as a development dataset for the endometriosis study
track. Evidence specific to endometriosis requires a disease-labeled dataset.
The importer sums counts by sample and broad population for each of three
patients at day 0 and day 4, then the scorer uses log1p counts per million.
Population labels follow the published EpS and SS clusters. The transitional
population and dasatinib arm are excluded from this first replay. The
comparison uses 20,697 genes. The day-4 medium change is a known external
condition for future predictors. [Rawlings et al., Figure 3](https://elifesciences.org/articles/69603/figures#fig3)

These scores establish the first reference point for prediction. They give no
estimate of the accuracy of a coupled simulator or its ability to replace
wet-lab measurements. Scores use different measurement units and gene sets
across the two studies.

## Reproduce the baseline

Download the three files listed for GSE264477 and GSE168405 in
[the source manifest](../benchmarks/manifest.tsv) and verify the SHA-256 hashes.
Use new output paths for each replay run.

```sh
python -B benchmarks/import_tcell.py GSE264477_Tumor.T.RPKM.csv.gz tcell
python -B benchmarks/import_assembloid.py GSE168405_assembloid_counts.csv.gz GSE168405_assembloid_metadata.csv.gz endo

python -B benchmarks/replay.py freeze tcell/initial.tsv benchmarks/GSE264477.samples.tsv tcell-frozen.json --units RPKM
python -B benchmarks/replay.py freeze endo/initial.tsv endo/samples.tsv endo-frozen.json --units counts

python -B benchmarks/replay.py score tcell-frozen.json tcell/outcome.tsv benchmarks/GSE264477.samples.tsv tcell-score.json
python -B benchmarks/replay.py score endo-frozen.json endo/outcome.tsv endo/samples.tsv endo-score.json

diff -u benchmarks/GSE264477.persistence.json tcell-score.json
diff -u benchmarks/GSE168405.persistence.json endo-score.json
```

Give the predictor only the initial expression and design metadata. Keep
outcome values in the evaluator workspace. The freeze and score commands
are independent entry points. See the [isolated replay procedure](../benchmarks/PROTOCOL.md#frozen-replay)
and [current roadmap](../ROADMAP.md).

## Do the saved predictions beat simple baselines?

Run `python -B scripts/validation_summary.py` from the repository root.
This reanalyzes the saved single-agent errors in
[verified_metrics.json](../scripts/verified_metrics.json). It requires no
checkpoint. It does not rerun inference or verify the source measurements.

Of the archived single-agent groups, 52 had a measurement match and 68
were unmatched. The 52 matches represent 28 distinct combinations of cell
line, compound and dose. For each condition, average the raw decoder MAEs
over its saved source/regime groups, then give every condition equal weight.
This prevents frequently repeated conditions from dominating the result.
Use only genes scored by all three methods in that condition.
Lower mean absolute error in natural-log fold change is better.

| Shared genes | Conditions | CellGemma MAE | No change | Reconstructed mean shift | Strict wins over both |
|---|---:|---:|---:|---:|---:|
| 4 | 11 | 0.665218 | 0.657890 | 0.656937 | 0 |
| 5 | 17 | 0.319522 | 0.342554 | 0.333594 | 15 |
| Combined | 28 | 0.455331 | 0.466436 | 0.460622 | 15 |

The model tied the better baseline once and lost 12 times at archived
precision. The modest aggregate gain over the mean shift depends on the
mix of conditions. The two panel sizes represent different sets of
conditions, so this split cannot isolate the effect of an extra gene.
The archive is selected, the mean shift is reconstructed, and training
overlap is possible. These are retrospective single-agent comparisons.
They do not establish prospective accuracy or validate cell–cell dynamics.

### Retest on a common gene panel

Run `python -B scripts/retest_archive.py` from the root of a full checkout.
It reconstructs the archived scores from the 13 saved result files and four
validation tables and stops on any mismatch with the stored decoder benchmark.
The second pass scores the same 28 conditions on the intersection of genes
shared by every matched group and both reference methods.

| Comparison | CellGemma MAE | No change | Mean shift | Wins over both |
|---|---:|---:|---:|---:|
| Original panels | 0.455331 | 0.466436 | 0.460622 | 15/28 |
| Common four genes | 0.459316 | 0.472756 | 0.465570 | 14/28 |

The common panel comprises B2M, CD274, HLA-A and HLA-B. The model tied
the stronger baseline once and lost 13 times. Of the 17 conditions that
originally included HLA-C, 14 still beat both controls after removing it.
The fifth gene alone therefore cannot explain the split between subsets.
This is a retrospective sensitivity check using the original scoring code.
It does not involve new model inference or an independent test dataset.
