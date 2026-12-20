# Local Tahoe inference

The CPU runner targets the downloaded google/cellgemma-e4b revision
`6212145e0131d3744171739ea5232afc6aaa7c76` under
`~/Downloads/cellgemma-e4b`. Keep its .snapshot.json manifest.
The runtime uses Python 3, NumPy and memory-mapped BF16 shards with float32
arithmetic. An optimized BLAS implementation is strongly recommended.
Large prompts can cause substantial disk traffic and memory pressure.

Run `bash benchmarks/run_cell.sh` from the repository root for the loopback
interface. The local machine also has a shortcut `bash ~/Run-CellGemma.sh`
that selects its available OpenBLAS library. The browser can import a
Tahoe-normalized profile, change the treatment description and export results.
The last successful browser run replaces the previous home-directory report.

For a terminal-only run with the bundled example, use

```sh
bash benchmarks/run_cell.sh --index 0 --tokens 12 --output sample.json
```

The companion sample.html opens offline. Use --profile with the JSON exported
by the interface to change starting values. Use --treatment with a quoted
multiline Tahoe description. The tokenizer implements the checkpoint's
added tokens and BPE for the example prompt format. General Unicode inputs
and parity with the Transformers implementation remain unverified.

A short generation is a smoke test. Stop reason length means truncation.
The decoder depends on the number of up and down entries. Genes without
generated residuals retain the clamped mean-shift baseline. The supplied
Tahoe control and treatment establish a single perturbation query. Neither
the human assembloid nor mouse co-culture replay has a validated decoder or
time calibration here. Keep those measurements outside the inference path.
