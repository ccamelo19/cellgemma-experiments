# Agent handoff for the two-population replay

Start with [the audit and replay notes](docs/AUDIT_AND_REPLAY.md). Take the
first open task with its dependencies met. Record inputs, source hashes,
commands, results and unresolved assumptions in your handoff.

- [x] Reproduce the historical totals and audit stop evidence, experimental
  units and saved decoder baselines. Preserve historical raw generations.
- [x] Replay the unchanged-state baseline on GSE264477 and GSE168405.
  Import real matrices, separate initial expression from outcomes, freeze
  predictions and retain scores and source hashes.
- [x] **Synthetic runner.** Implement simultaneous updates for two abstract
  populations that read the same prior state. Use synthetic dynamics with
  a known solution. Test identity with feedback disabled, population-order
  invariance, restart equivalence, and convergence as the time step shrinks.
- [x] **Evaluator and controls.** Add an independent-population predictor
  and a direct endpoint predictor. Extend score coverage, direction and
  ranking on identical gene masks. Extend the held-out mutation test to each predictor and isolate
  outcome files from model processes. Preserve the persistence reference
  and compare methods per outcome sample and population.
- [x] **Freeze the replay protocol.** Specify the input panel, transforms,
  missing-value policy, failure accounting, evaluation thresholds and
  expected uncertainty before evaluating new fitted predictors. Treat WT
  and OVA as arms of one study with shared CD8 initialization. For endometrium,
  compare donor-specific initialization with the pooled persistence baseline
  using matched metadata and equal donor weighting. Document unknown training
  overlap and track any dataset used to tune decisions as development data.
- [ ] **Model compatibility.** Check the deployed CellGemma revision, supported
  species and gene IDs, expression scale and stop handling. The melanoma–CD8
  benchmark uses mouse genes. Treat unsupported cases explicitly and evaluate
  the compatible human endometrial input separately.
- [ ] **Outcome replay.** Freeze code, configs and predictions before scoring.
  Predict both populations at all observation times in one run per arm. Keep
  6 h mouse measurements out of simulator state. Give coupled and uncoupled
  models identical external conditions, then ablate each direction of coupling
  and compare stability and error against the baselines.
- [ ] **Disease-specific data.** Find an independent endometriosis study with
  disease labels, measured initialization and subsequent outcomes. For a
  T-cell malignancy claim, source a dedicated T-cell cancer dataset. Treat
  melanoma–CD8 co-culture as the first cancer–immune replay. Record a blocked
  condition if independently measured initial profiles cannot be established.
- [ ] **Independent confirmation.** Choose an unused study before tuning
  further. Freeze an evaluation protocol and define acceptable prediction
  error relative to assay reproducibility for the intended use case. Have
  another agent reproduce the score tables from immutable inputs.

## 2026-12-19 synthetic replay

Run `python -B benchmarks/synthetic.py` and
`python -B -m unittest discover -s benchmarks -v` from the repository root.
Eight checks passed, including a CLI regression where changing a held-out
RPKM value from 1 to 15 increased error and preserved identical frozen bytes.

The deterministic fixture starts at (0, 1) with both rates 1. Each population
moves toward its counterpart using the previous snapshot. At dimensionless
time 1 the exact gap is exp(−2). Maximum absolute error fell from 0.017611
at 8 steps to 0.001060 at 128 steps. A JSON restart reproduced every state.
There are no external inputs or fitted biological rates in this check.
Runner SHA-256 is `7cecd958051fa42d8314056df80e330df22aadb5372fc7fa1fe673b3e315e569`.

The scorer now requires the entire measured panel and finite predictions.
A regression test covers dropping the difficult gene. Next implement failure
accounting, direction and ranking, and process-level outcome isolation.

## Development controls and disease data

See [the protocol and comparison](benchmarks/PROTOCOL.md) for replay commands,
hashes, assumptions and results. Run `python -B -m unittest discover -s benchmarks`.
The next model needs an independent, nondegenerate mouse control and verified
species support. The [model card](https://huggingface.co/google/cellgemma-e4b)
describes human gene tokens and dataset-specific perturbation prediction.
No local checkpoint or mean-shift decoder was found. Verify a pinned revision,
gene overlap and supported conditions before attempting inference.

- [GSE243039](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243039)
  provides disease-labeled human stromal time courses. The new sample sheet
  maps 40 GEO titles into eight day-zero inputs and 32 outcomes across days
  2, 4, 6 and 8. Retrieve GSE243039_normalized_all_counts.csv.gz from GEO
  (FTP DNS failed here). Verify column identities, donor pairing and the
  normalization reference before freezing a separate single-population
  replay. Check whether normalization used future observations. Avoid
  feeding normalized values into the raw-count importer.
- [GSE227274](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE227274)
  covers human T-cell acute lymphoblastic leukemia. The six-hour inhibitor
  comparison lacks a verified time-zero profile. Keep it contrast-only
  pending independently measured initialization.

## 20 December 2026

The isolated controls now exclude cell counts before prediction. Both
replays reproduced all 138 scores byte for byte. See PROTOCOL.md for updated
hashes. The public [Kaggle Keras version 1](https://www.kaggle.com/models/keras/cellgemma/Keras/cellgemma_e4b/1)
is a candidate for a compatibility check. Verify tokenizer and decoder
artifacts against the original model before using it. Kaggle notebook access
requires authentication. GSE243039 matrix retrieval remains blocked by DNS.

## Local checkpoint smoke test, 20 December 2026

[CPU instructions](docs/LOCAL_INFERENCE.md). The downloaded E4B model ran
all 42 layers on the bundled Tahoe A549 example, control 0, Panobinostat
0.5 uM. The prompt had 4128 tokens, SHA-256
`5cb1de4c2b35f8cabef09cd5ca4ad1a730c981d4c3f9739ad567a3e8e3a79b97`.
Greedy generation hit the 12-token cap with
`+HSP90AA1 -MDM2 +H1-0 -CA12 +H3-3B -SMAD3`. All six were decoded.
The local report was checked in Firefox. The sandbox denies TCP sockets,
so the launcher request handlers were tested in memory. The run used all
queries during prefill. Compare token IDs, logits, decoder
output and stopping with Transformers before using any downstream scores.
