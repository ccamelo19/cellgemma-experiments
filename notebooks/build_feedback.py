"""Create a portable notebook. A packed baseline copy must live outside git."""
import argparse
import base64
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


REGISTERED_GSE254282_HASHES = [
    "e728c9b882150810fe9904159a7314a65e3c0e3e97dfd6b64c88636f8c618ac1",
    "ac54cbc886659f2e1823dfd1709c24c001d52ccc162a54cbe872f5c639b9cf06",
]


def pack(folder, mean_file):
    paths = [folder / name for name in ("initial.tsv", "inputs.json")]
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    if hashes != REGISTERED_GSE254282_HASHES:
        raise ValueError("Expected registered day-zero input hashes")
    panel = json.loads(paths[1].read_text())["features"]
    vocabulary = json.loads(mean_file.read_text())
    symbols = [r[1].upper() for r in panel]
    counts = Counter(symbols)
    names = [g if g in vocabulary and counts[g] == 1 else "" for g in symbols]
    with paths[0].open() as f:
        rows = csv.reader(f, delimiter="\t")
        ids = next(rows)[1:]
        raw = np.asarray([row[1:] for row in rows], dtype=float).T
    profiles = np.log1p(raw * (1e6 / raw.sum(axis=1, keepdims=True)))
    donors = [["GSM8037178", "GSM8037179"], ["GSM8037176"]]
    # Mean of log CPM followed by a single normalization to common library size.
    pair = np.expm1([profiles[[ids.index(i) for i in group]].mean(0) for group in donors])
    states = np.log1p(pair * (1e6 / pair.sum(axis=1, keepdims=True)))
    obj = dict(ids=[r[0] for r in panel], symbols=names, cpm_log=states.tolist(),
               donors=donors, labels=["PAPZCL AML", "LV10 072"], input_sha256=hashes,
               vocabulary_sha256=hashlib.sha256(mean_file.read_bytes()).hexdigest())
    return gzip.compress(json.dumps(obj, separators=(",", ":")).encode(), mtime=0)


def _header_subtitle(data):
    if not data:
        return "**Two-population co-culture · day zero only (source edition)**"
    payload = json.loads(gzip.decompress(data))
    labels = payload.get("labels")
    if isinstance(labels, list) and len(labels) == 2:
        pair_label = f"{labels[0]} × {labels[1]}"
        study = payload.get("study")
        if study:
            return f"**{study} · {pair_label} · day zero only**"
        if payload.get("input_sha256") == REGISTERED_GSE254282_HASHES:
            return f"**GSE254282 · {pair_label} · day zero only**"
        return f"**{pair_label} · day zero only**"
    return "**Two-population co-culture · day zero only**"


def _validate_bundle_bytes(data):
    payload = json.loads(gzip.decompress(data))
    for key in ("ids", "symbols", "cpm_log", "labels"):
        if key not in payload:
            raise ValueError(f"Bundle missing required key '{key}'")
    x = np.asarray(payload["cpm_log"], dtype=float)
    names = payload["symbols"]
    ids = payload["ids"]
    labels = payload["labels"]
    if (x.shape != (2, len(names)) or len(names) != len(ids)
            or len(set(ids)) != len(ids) or len(labels) != 2
            or not np.isfinite(x).all() or (x < 0).any()
            or not np.allclose(np.expm1(x).sum(1), 1e6)):
        raise ValueError("Invalid day0.json.gz bundle payload")
    mapped = [g for g in names if g]
    if len(set(mapped)) != len(mapped):
        raise ValueError("Duplicate mapped symbols in bundle payload")
    return payload


def build(data=None):
    cells = []
    def cell(kind, body):
        c = dict(cell_type=kind, id=f"loop-{len(cells)}", metadata={},
                 source=body.strip().splitlines(keepends=True))
        if kind == "code":
            c.update(outputs=[], execution_count=None)
        cells.append(c)
    def code(body):
        cell("code", body)
    def md(body):
        cell("markdown", body)
    subtitle = _header_subtitle(data)
    md(f"""# CellDuo · Two-way feedback
{subtitle}

Select **Runtime → Change runtime type → GPU** and **Run all**. Start with two steps.
One shared CellGemma processes both populations. The first run downloads the checkpoint.
If access is restricted, accept the model terms on Hugging Face and set a private
Colab secret named `HF_TOKEN`, then enable USE_HF_SECRET. No Drive mount or dataset download is required for the packed edition.

This is a software experiment on baseline day-zero expression data. Each step is an abstract update.
RNA is a signal proxy. No measurement of secretion, physical contact, killing or elapsed hours is implied.
The PARSE decoder and log1p CPM scale are an uncalibrated combination.""")
    code("""%pip -q install -U transformers accelerate bitsandbytes safetensors huggingface_hub""")
    code("""STEPS = 2 # @param {type:"integer"}
TOKEN_LIMIT = 4096 # @param {type:"integer"}
CHANNEL_PRESET = "tme31" # @param ["tme31", "legacy6"]
TOP_K_CHANNELS = 1 # @param {type:"integer"}
ASSAY = "direct" # @param ["direct", "transwell"]
SUBTRACT_AUTOCRINE = True # @param {type:"boolean"}
EXPRESSED_ONLY = True # @param {type:"boolean"}
MIN_EXPR_GATE = 0.5 # @param {type:"number"}
RUN_SENDER_PERMUTATION = True # @param {type:"boolean"}
SAVE_CACHE_TO_DRIVE = False # @param {type:"boolean"}
SMOKE_TEST = False # @param {type:"boolean"}
FOUR_BIT = True # @param {type:"boolean"}
ONE_WAY = True # @param {type:"boolean"}
EFFECTIVE_TOKEN_LIMIT = min(TOKEN_LIMIT, 512) if SMOKE_TEST else TOKEN_LIMIT
EFFECTIVE_MIN_EXPR_GATE = float(MIN_EXPR_GATE) if EXPRESSED_ONLY else 0.0
assert STEPS >= 2 and EFFECTIVE_TOKEN_LIMIT > 0 and TOP_K_CHANNELS >= 1 and EFFECTIVE_MIN_EXPR_GATE >= 0.0
import os
from google.colab import files, userdata
CACHE_PATH = '/content/cellgemma_cache.json'
if SAVE_CACHE_TO_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    CACHE_PATH = '/content/drive/MyDrive/cellgemma_cache.json'
USE_HF_SECRET = False # @param {type:"boolean"}
if USE_HF_SECRET:
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
import torch
assert torch.cuda.is_available(), 'Choose a GPU runtime'
print(torch.cuda.get_device_name(),
      f'| token limit: {EFFECTIVE_TOKEN_LIMIT}' + (' (SMOKE_TEST)' if SMOKE_TEST else ''),
      f'| preset: {CHANNEL_PRESET} | top_k: {TOP_K_CHANNELS} | min_expr_gate: {EFFECTIVE_MIN_EXPR_GATE}')""")
    md("""## 1 · Load the simulation and baseline
The source below runs locally in the notebook runtime. It never reads an endpoint matrix.
The portable edition includes two derived starting profiles. The source edition asks for the baseline .json.gz.""")
    source = (ROOT / "simulator/cellgemma_loop.py").read_text()
    code("# @title Load simulation engine\n"+source)
    cells[-1]["metadata"]["cellView"] = "form"
    code("# @title Load day-zero profiles\nimport base64, gzip, inspect\n" + (
        "packed = base64.b64decode(\"\"\"\n"+base64.encodebytes(data).decode()+"\"\"\")" if data else
        "packed, = files.upload().values()  # upload day0.json.gz only") + """
payload = json.loads(gzip.decompress(packed))
initial, panel, pairs, active_channels, active_contact_only = prepare_channels(
    payload, preset=CHANNEL_PRESET
)
names = [payload['symbols'][i] for i in panel]
n_contact = int(np.asarray(active_contact_only, dtype=bool).sum())
n_soluble = len(active_channels) - n_contact
print(payload['labels'], initial.shape, len(panel), 'mapped symbols')
print(f"Preset '{CHANNEL_PRESET}': {len(active_channels)} active channels "
      f"({n_soluble} soluble, {n_contact} contact-dependent)")
_msg_kwargs = {'subtract_autocrine': SUBTRACT_AUTOCRINE} if 'subtract_autocrine' in inspect.signature(messages).parameters else {}
for i in (0, 1):
    scores = messages(initial[i], initial[1-i], pairs, **_msg_kwargs)
    ranked = sorted(
        [(f"{lig}->{rec}" + (" [contact]" if is_c else ""), round(float(sc), 4))
         for (lig, rec), is_c, sc in zip(active_channels, active_contact_only, scores)
         if sc > 0],
        key=lambda item: (-item[1], item[0]),
    )
    print(f"Top incoming to {payload['labels'][i]} (top {min(10, len(ranked))} of {len(ranked)} nonzero):",
          ranked[:10])""")
    cells[-1]["metadata"]["cellView"] = "form"
    md("""## 2 · One shared model
Each receiver sees its strongest incoming channel(s). The decoder converts the generated
ranks to a residual. Only the gated residual changes the state. Unmapped features stay fixed.
Greedy generation and prompt caching allow like-for-like comparisons. A short generation
can distort ranks. Inspect truncation counts before interpreting the plots.""")
    code("""revision, means, kg, weights, generate = load_colab(EFFECTIVE_TOKEN_LIMIT, FOUR_BIT)
if set(names) - means.keys():
    raise ValueError('Decoder vocabulary has changed')
backend = Response(names, means, kg, weights, generate,
                   channels=active_channels, cache_path=CACHE_PATH)
print('Loaded checkpoint', revision, f'| channels={len(active_channels)} ({CHANNEL_PRESET}) | cache={backend.cache_path}')""")
    code("""modes = ['off', 'fixed', 'exchange']
if ONE_WAY:
    for m in ('first_receives', 'second_receives'):
        if m in MODES:
            modes.append(m)
if RUN_SENDER_PERMUTATION:
    if 'sender_permutation' in MODES:
        modes.append('sender_permutation')
    else:
        print("WARNING: RUN_SENDER_PERMUTATION=True requested, but 'sender_permutation' is not in MODES; skipping.")
tw_warning = transwell_mask_warning(ASSAY, active_contact_only)
masked_contact_channels = [
    f"{lig}->{rec}"
    for (lig, rec), is_c in zip(active_channels, active_contact_only)
    if is_c
]
if tw_warning:
    print('=' * 72)
    print(tw_warning)
    print('=' * 72)
elif ASSAY == 'transwell':
    print(f"ASSAY='transwell': masking {len(masked_contact_channels)}/{len(active_channels)} "
          f"contact-dependent channel(s): {masked_contact_channels}")
def _respond(state, channel):
    update = np.zeros_like(state)
    update[panel] = backend(state[panel], channel)
    return update
states, events = {}, []
for mode in modes:
    history, evs = rollout(
        initial, [[0, 1], [1, 0]], pairs, _respond,
        mode=mode, steps=STEPS, top_k_channels=TOP_K_CHANNELS,
        assay=ASSAY, contact_only=active_contact_only,
        subtract_autocrine=SUBTRACT_AUTOCRINE,
        min_expr_gate=EFFECTIVE_MIN_EXPR_GATE,
    )
    states[mode] = history
    for e in evs:
        ligand, receptor = active_channels[e["channel"]]
        events.append(dict(mode=mode, ligand=ligand, receptor=receptor, **e))
summary = truncation_summary(backend.cache)
truncated = summary['truncated']
print(
    summary['unique_calls'], 'unique calls,', truncated, 'truncated,',
    f"max_tokens={summary.get('max_tokens')},",
    f"min_unique_word_ratio={summary.get('min_unique_word_ratio')}",
    f"| preset={CHANNEL_PRESET}, top_k={TOP_K_CHANNELS}, assay={ASSAY}, "
    f"subtract_autocrine={SUBTRACT_AUTOCRINE}, min_expr_gate={EFFECTIVE_MIN_EXPR_GATE}, modes={modes}"
)
if summary['warning']:
    print(summary['warning'])
    print('Incomplete responses. Treat this run as a plumbing check only.')
if not np.array_equal(states['exchange'][1], states['fixed'][1]):
    raise RuntimeError('First-step control mismatch')""")
    md("""## 3 · Does feedback change the trajectory?
**Off** holds both profiles constant. **Fixed** lets receivers respond to unchanged senders.
**Exchange** updates both senders and receivers. **Sender permutation** shuffles sender gene indices as a specificity control.
**One-way** arms enable one receiver at a time. If fixed and exchange overlap,
feedback has little effect here. These differences are simulated changes, not accuracy scores.""")
    code("""import matplotlib.pyplot as plt
import pandas as pd
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for i, ax in enumerate(axes):
    for mode, history in states.items():
        ax.plot(range(STEPS+1), np.abs(history[:,i]-initial[i]).mean(1), 'o-', label=mode)
    ax.set(title=payload['labels'][i], xlabel='Simulation step', ylabel='Mean absolute change (log1p CPM)',
           xticks=range(STEPS+1))
    ax.legend()
plt.tight_layout()
plt.show()
print('Final feedback difference per population', np.abs(states['fixed'][-1]-states['exchange'][-1]).mean(1))
for i, label in enumerate(payload['labels']):
    delta = states['exchange'][-1, i] - initial[i]
    syms = np.array(payload['symbols'])
    up_idx = np.argsort(delta)[::-1][:10]
    dn_idx = np.argsort(delta)[:10]
    print(f"\\nTop predicted changes — {label} (exchange vs. day 0):")
    print("  Up:  ", [(str(syms[j] or payload['ids'][j]), round(float(delta[j]), 4)) for j in up_idx if delta[j] > 0])
    print("  Down:", [(str(syms[j] or payload['ids'][j]), round(float(delta[j]), 4)) for j in dn_idx if delta[j] < 0])
display(pd.DataFrame(events))""")
    md("""## 4 · Export the run
Save full precision trajectories, generation records, settings, feature IDs and hashes.
No endpoint data or credentials are included.""")
    code("""import transformers
summary = truncation_summary(backend.cache)
metadata = dict(model='google/cellgemma-e4b', revision=revision, decoder='parse',
    steps=STEPS, limit=EFFECTIVE_TOKEN_LIMIT, channel_preset=CHANNEL_PRESET,
    top_k_channels=TOP_K_CHANNELS, assay=ASSAY,
    subtract_autocrine=SUBTRACT_AUTOCRINE, expressed_only=EXPRESSED_ONLY,
    min_expr_gate=EFFECTIVE_MIN_EXPR_GATE, run_sender_permutation=RUN_SENDER_PERMUTATION,
    modes=list(modes), smoke_test=SMOKE_TEST, four_bit=FOUR_BIT,
    truncated=summary['truncated'], truncated_keys=summary['truncated_keys'],
    truncation_warning=summary['warning'],
    max_tokens=summary.get('max_tokens'),
    min_unique_word_ratio=summary.get('min_unique_word_ratio'),
    channels=list(active_channels),
    contact_only=[bool(c) for c in active_contact_only],
    events=events, generations=backend.cache, torch=torch.__version__,
    transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
    simulator_sha256='SOURCE_HASH', baseline_sha256=hashlib.sha256(packed).hexdigest(),
    labels=payload['labels'], donors=payload.get('donors', []), ids=payload['ids'])
path = Path('cellgemma_feedback.npz')
np.savez_compressed(
    path,
    genes=np.array(payload['ids']),
    populations=np.array(payload['labels']),
    symbols=np.array(payload['symbols']),
    metadata=json.dumps(metadata),
    **states,
)
print(
    f"Export summary: {summary['unique_calls']} unique calls, {summary['truncated']} truncated, "
    f"max_tokens={summary.get('max_tokens')}, min_unique_word_ratio={summary.get('min_unique_word_ratio')}, "
    f"limit={EFFECTIVE_TOKEN_LIMIT}, preset={CHANNEL_PRESET}, top_k={TOP_K_CHANNELS}, assay={ASSAY}, "
    f"subtract_autocrine={SUBTRACT_AUTOCRINE}, min_expr_gate={EFFECTIVE_MIN_EXPR_GATE}, smoke_test={SMOKE_TEST}"
)
if summary['warning']:
    print(summary['warning'])
print('SHA-256', hashlib.sha256(path.read_bytes()).hexdigest())
files.download(str(path))""".replace("SOURCE_HASH", hashlib.sha256(source.encode()).hexdigest()))
    md("""## 5 · Optional: Score Against a Held-Out Wet-Lab Endpoint
Upload a held-out endpoint `.npz` (key `endpoint`, shape `(2, n_genes)`) or `.json` (key `endpoint` or `cpm_log`).
This runs strictly *after* predictions are exported and hashed above.""")
    scorer_src = (ROOT / "benchmarks/score_cellgemma.py").read_text()
    # Notebook kernels also set __name__ to "__main__". Exclude the CLI.
    scorer_src = scorer_src.split("\ndef main(", 1)[0]
    code("# @title Load frozen scorer\n" + scorer_src)
    cells[-1]["metadata"]["cellView"] = "form"
    code("""EVALUATE_ENDPOINT = False # @param {type:"boolean"}
if EVALUATE_ENDPOINT:
    ep_name, ep_bytes = next(iter(files.upload().items()))
    ep_path = Path(ep_name)
    ep_path.write_bytes(ep_bytes)
    endpoint = _load_endpoint(ep_path)
    report = score_trajectories(states, endpoint, payload['ids'], payload['labels'])
    print(format_summary_table(report))
else:
    print('Skipped endpoint evaluation (set EVALUATE_ENDPOINT=True to score a held-out lab file).')""")
    return json.dumps(dict(nbformat=4, nbformat_minor=5, metadata=dict(accelerator="GPU",
        kernelspec=dict(name="python3", display_name="Python 3", language="python")), cells=cells), indent=1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="?", type=Path,
                        help="Legacy mode: registered day-zero inputs directory")
    parser.add_argument("means", nargs="?", type=Path,
                        help="Legacy mode: PARSE decoder mean_delta_global.json")
    parser.add_argument("out_pos", nargs="?", type=Path,
                        help="Legacy mode: output directory outside git")
    parser.add_argument("--bundle", type=Path, default=None,
                        help="Bundle mode: pre-packed day0.json.gz from intake_pair.py or prior pack")
    parser.add_argument("--out", dest="out_opt", type=Path, default=None,
                        help="Bundle mode: output directory outside git")
    parser.add_argument("--filename", default="CellGemma_Feedback.ipynb",
                        help="Output notebook filename (default: CellGemma_Feedback.ipynb)")
    parser.add_argument("--update-source", action="store_true",
                        help="In --bundle mode, also refresh notebooks/CellGemma_Feedback.ipynb")
    args = parser.parse_args(argv)

    if (not args.filename or Path(args.filename).name != args.filename
            or args.filename in (".", "..")):
        parser.error("--filename must be a plain filename without directory separators")

    if args.bundle is not None:
        if any(p is not None for p in (args.inputs, args.means, args.out_pos)):
            parser.error("Do not combine --bundle with positional arguments")
        if args.out_opt is None:
            parser.error("--bundle requires --out <out_dir>")
        out_dir = args.out_opt
        if out_dir.resolve().is_relative_to(ROOT):
            parser.error("Choose an output directory outside git")
        data = args.bundle.read_bytes()
        _validate_bundle_bytes(data)
        out_dir.mkdir(exist_ok=True, parents=True)
        bundle_copy = out_dir / "day0.json.gz"
        if args.bundle.resolve() != bundle_copy.resolve():
            bundle_copy.write_bytes(data)
        (out_dir / args.filename).write_text(build(data))
        if args.update_source:
            (ROOT / "notebooks/CellGemma_Feedback.ipynb").write_text(build())
        return 0

    if args.out_opt is not None:
        parser.error("--out can only be used with --bundle")
    if args.inputs is None or args.means is None or args.out_pos is None:
        parser.error("Provide either <inputs> <means> <out> or --bundle <day0.json.gz> --out <out>")
    if args.out_pos.resolve().is_relative_to(ROOT):
        parser.error("Choose an output directory outside git")
    data = pack(args.inputs, args.means)
    args.out_pos.mkdir(exist_ok=True, parents=True)
    (args.out_pos / "day0.json.gz").write_bytes(data)
    (args.out_pos / args.filename).write_text(build(data))
    (ROOT / "notebooks/CellGemma_Feedback.ipynb").write_text(build())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
