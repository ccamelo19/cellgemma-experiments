# Development controls, 19 December 2026

Freeze before scoring. Prior persistence results are public. These studies are
development data with unknown training overlap. No fitting or parameter selection.
Use the existing importers, log1p RPKM for mouse, log1p CPM for human. Require every
initial gene at every endpoint. Any missing sample, gene or nonfinite value
invalidates the comparison. Record per-sample errors and equal-weight sample
means per population, arm and time. Patients receive equal weight. Treat mouse
replicates as separate observations with unknown pairing. WT and OVA share CD8
inputs. Six hours is secondary. Primary endpoints are 12 and 96 hours.

Compare pooled persistence, patient-specific persistence where available,
independent relaxation toward each population's initial gene-wise median,
a direct endpoint midpoint of the two initial population means, and symmetric
exchange with each direction removed in turn. Use patient-specific starts for
human dynamics. For mouse use arm means. Normalize elapsed time by the primary
horizon. Use unit rates and exact linear solutions. Independent relaxation
retains exp(-t) of deviation from the median. Exchange uses the exact solution
in synthetic.py. These are numerical controls with arbitrary time scale.
External conditions are indexed by arm only. There is no calibrated medium effect.

Primary metric is full-panel endpoint MAE, equivalent to MAE of changes
relative to a common initial profile. Secondary metrics use changes relative
to each sample's corresponding start, with exact three-way sign agreement
and tie-averaged Spearman (undefined for constant vectors). Report sample
range as descriptive variability. With two mouse samples or three human
donors per group, reserve inference for independent confirmation. Flag a
method for follow-up only if primary MAE is strictly lower than every
uncoupled control in each population and arm. Assay-level acceptance
thresholds require independent reproducibility estimates.

## Reproduction

Use Python 3.12+ and Linux Bubblewrap with the system Python under /usr.
After the import steps in [the replay notes](../docs/AUDIT_AND_REPLAY.md),
run from the repository root. The freeze process sees the system runtime,
three scripts, the sample sheet and the initial matrix. The full design includes
sample counts, which the numerical controls ignore. Strip outcome-derived
metadata before exposing a design to learned models.

```sh
sh benchmarks/freeze_controls.sh tcell/initial.tsv benchmarks/GSE264477.samples.tsv RPKM > mouse.json
sh benchmarks/freeze_controls.sh endo/initial.tsv endo/samples.tsv counts > human.json
python -B benchmarks/score_controls.py mouse.json benchmarks/GSE264477.samples.tsv tcell/outcome.tsv > mouse.tsv
python -B benchmarks/score_controls.py human.json endo/samples.tsv endo/outcome.tsv > human.tsv
diff benchmarks/GSE264477.controls.tsv mouse.tsv
diff benchmarks/GSE168405.controls.tsv human.tsv
```

## Results

Prediction SHA-256 values from Python 3.14.10 were
`b77ddda0f2644865e154381c721cb6073c33c0f27105aded406ed675b75f4a62` (mouse)
and `7bc3d7a4878ea86b2500d8907dff9d342a936b55f2b5b749e882954829a5a402` (human).
All 138 sample-method scores covered the entire panel. All 22 pooled errors
reproduced the archived values. The first receiving population is CD8 for
mouse and epithelium for human. Each single-direction ablation fixes the
other population at baseline. The two mouse replicates make their median
equal to their mean, so independent relaxation duplicates persistence there.

| Primary group | Pooled | Patient | Independent | Midpoint | Exchange |
|---|---:|---:|---:|---:|---:|
| WT CD8 | .10691 | — | .10691 | .16904 | .15413 |
| OVA CD8 | .10795 | — | .10795 | .17166 | .15659 |
| WT melanoma | .08109 | — | .08109 | .14886 | .13240 |
| OVA melanoma | .10032 | — | .10032 | .16216 | .14650 |
| Epithelium | .49950 | .48725 | .46679 | .54051 | .52433 |
| Stroma | .48380 | .47435 | .45530 | .55589 | .53612 |

Simple exchange increases MAE in all six primary groups. This comparison
tests a particular mixing rule. CellGemma inference remains pending.

## Compare a replay with the archived controls

Run these from the repository root. Only the Python standard library and
checked-in score files are needed. No model weights or raw matrices are read.

```sh
python -B benchmarks/compare_replay.py
python -B benchmarks/compare_replay.py --model first_receives
python -B benchmarks/compare_replay.py --model second_receives
```

Each command validates all 138 control rows against the sample IDs, group
labels, panel sizes and pooled errors in the two persistence reports.
It writes group means and sample ranges as TSV on stdout. The summary on
stderr counts only primary groups. A negative delta means lower mean MAE
than the best of pooled, patient (where available), independent and direct.
Tied controls are listed together. Both one-way variants and full exchange
improved **0 of 6** primary groups each. These are descriptive comparisons
of the saved controls. They do not measure CellGemma performance.

For an independently scored candidate, supply one study at a time.

```sh
python -B benchmarks/compare_replay.py --study GSE264477 --model trial --candidate trial.tsv
```

Use a tab-separated header with the columns below. Include one row for every
outcome, even secondary times. For a format example, see the rows labelled
`exchange` in [the mouse scores](GSE264477.controls.tsv).

- Copy `population`, `arm`, `hours`, `sample` and `genes` from the matching reference row.
- Set `model` to the supplied name. Use the same name on every row.
- Supply finite, nonnegative `mae` in the study's log1p units at the scorer's
  precision of up to eight decimal places. Additional columns are ignored.

Invalid files exit with an error before any table is printed. A valid comparison
exits successfully even if the candidate loses. The follow-up decision applies
only to the selected study or studies. Score files alone cannot prove that a
candidate used the correct gene identities or kept outcomes hidden. Preserve
the frozen predictions and verify the full panel separately.
