# Notebook guide

## Start with the saved results

[**00 · Does feedback improve the forecast?**](https://colab.research.google.com/github/ccamelo19/cellgemma-experiments/blob/main/notebooks/00_feedback_results.ipynb) runs on a CPU without account tokens or dataset downloads. Select **Run all**. Switch the control from `off` to `fixed` and rerun the plot cell. For local use, open [the notebook](00_feedback_results.ipynb) in Jupyter with Matplotlib installed. Regenerate it with `python notebooks/build_walkthrough.py`.

| Other notebooks | Purpose |
|---|---|
| [01 · Single-agent validation](01_cellgemma_validation.ipynb) | Compare saved predictions across 28 conditions and check gene coverage |
| [02 · Co-culture controls](02_coculture_controls.ipynb) | Reproduce the earlier numerical control comparison |
| [03 · Runtime check](03_runtime_check.ipynb) | Inspect a runtime before loading model weights |

Notebooks 01–03 use network access. The first two refer to a pinned historical revision.

## Generate a new CellGemma forecast

[CellGemma Feedback](CellGemma_Feedback.ipynb) is the GPU workflow. The source notebook prompts for `day0.json.gz`. It contains no built-in samples. Use only data cleared for the chosen compute environment. Keep follow-up measurements outside the prediction workspace.

For a human baseline count table with unique feature IDs in `Geneid`, gene symbols in `symbol` and sample columns `A` and `B`, use the matching PARSE vocabulary from the model checkpoint. Run these commands from the repository root after [installing the dependencies](../docs/DEVELOPMENT.md#run-the-test-suites). Replace the paths and column names with the actual inputs.

```sh
python benchmarks/intake_pair.py --input ../baseline.tsv \
  --id-col Geneid --symbol-col symbol --units counts \
  --pop-a AML --cols-a A --pop-b LV10 --cols-b B \
  --vocab ../model/decoders/parse/mean_delta_global.json \
  --out ../day0.json.gz --qc-out ../intake_qc.json
python notebooks/build_feedback.py --bundle ../day0.json.gz --out ../colab
```

1. Review input units, coverage and the populations in `intake_qc.json`. The generated notebook in `../colab` embeds the baseline and should stay outside Git.
2. Use a GPU runtime for inference. The notebook downloads the checkpoint. Defaults are two updates, 4,096 new tokens, the `tme31` channel set and a 0.5 expression threshold. Keep the controls enabled.
3. Save the NPZ, model revision and printed SHA-256 digest before evaluating outcomes. Check generation lengths and repetition stops. The limits are experimental. A longer token budget alone may still leave incomplete results.
4. Score in a separate environment. A labelled endpoint JSON should contain `genes`, `populations` and an `endpoint` array in matching order with shape `(2, number_of_genes)` in log1p CPM.

```sh
python benchmarks/replay_cellgemma_offline.py audit ../cellgemma_feedback.npz
python benchmarks/score_cellgemma.py ../cellgemma_feedback.npz ../endpoint.json --json ../scores.json
```

For the multi-donor workflow, see [the batch builder](build_batch_eval.py) and [the batch scorer](../benchmarks/replay_cellgemma_offline.py). The batch notebook defaults to Drive checkpointing. Review its storage settings before running. The [duplicate sample caveat](../docs/RESULTS.md#duplicate-library) applies to GSE254282.
