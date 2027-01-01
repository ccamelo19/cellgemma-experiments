"""Create a portable, resumable multi-pair Colab batch evaluation notebook.

Packs all day-zero AML × LV10 donor pairs from GSE254282 (or any matching
inputs directory with initial.tsv, inputs.json, and samples.tsv) into a single
T4-safe, Drive-checkpointed Google Colab notebook that exports a standardized
multi-pair trajectory archive (cellgemma_gse254282_8pairs.npz).

A packed baseline copy must live outside git.
"""

from __future__ import annotations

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
POPULATIONS = ("AML", "LV10")
DEFAULT_NOTEBOOK_FILENAME = "CellGemma_GSE254282_Batch.ipynb"
EXPORT_NPZ_FILENAME = "cellgemma_gse254282_8pairs.npz"


def _clean_donor_name(population: str, donor: str) -> str:
    """Normalize donor IDs (e.g. 'LV10_072' -> '072' for lv10)."""
    cleaned = donor.strip()
    if population == "lv10" and cleaned.upper().startswith("LV10_"):
        cleaned = cleaned[5:]
    if not cleaned:
        raise ValueError(f"Empty donor identifier for population {population!r}")
    return cleaned


def _validate_batch_payload(payload: dict) -> dict:
    """Validate a packed multi-donor batch payload."""
    required = (
        "ids",
        "symbols",
        "populations",
        "aml_donors",
        "lv10_donors",
        "aml_profiles",
        "lv10_profiles",
        "pairs",
    )
    for key in required:
        if key not in payload:
            raise ValueError(f"Batch payload missing required key {key!r}")

    ids = payload["ids"]
    symbols = payload["symbols"]
    if len(ids) == 0 or len(ids) != len(symbols) or len(set(ids)) != len(ids):
        raise ValueError("Invalid feature IDs or symbols in batch payload")
    mapped = [g for g in symbols if g]
    if len(set(mapped)) != len(mapped):
        raise ValueError("Duplicate mapped symbols in batch payload")

    if list(payload["populations"]) != list(POPULATIONS):
        raise ValueError(f"Expected populations {list(POPULATIONS)}, got {payload['populations']!r}")

    aml_donors = payload["aml_donors"]
    lv10_donors = payload["lv10_donors"]
    if not aml_donors or not lv10_donors:
        raise ValueError("Batch payload must contain at least one AML donor and one LV10 donor")

    n_genes = len(ids)
    for group_name, donors, prof_map in (
        ("AML", aml_donors, payload["aml_profiles"]),
        ("LV10", lv10_donors, payload["lv10_profiles"]),
    ):
        for donor in donors:
            if donor not in prof_map:
                raise ValueError(f"Missing {group_name} profile for donor {donor!r}")
            vec = np.asarray(prof_map[donor], dtype=float)
            if (vec.shape != (n_genes,) or not np.isfinite(vec).all()
                    or (vec < 0).any() or not np.allclose(np.expm1(vec).sum(), 1e6)):
                raise ValueError(f"Invalid normalized log1p CPM profile for {group_name} donor {donor!r}")

    pairs = payload["pairs"]
    expected_n = len(aml_donors) * len(lv10_donors)
    if len(pairs) != expected_n:
        raise ValueError(f"Expected {expected_n} pairs, got {len(pairs)}")
    pair_ids = [p["pair_id"] for p in pairs]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("Duplicate pair_id in batch payload")
    for p in pairs:
        if p["aml_donor"] not in payload["aml_profiles"] or p["lv10_donor"] not in payload["lv10_profiles"]:
            raise ValueError(f"Pair {p['pair_id']!r} references unknown donor")
    return payload


def pack_batch(inputs_dir: Path, mean_file: Path) -> bytes:
    """Pack all day-zero AML × LV10 donor pairs into a deterministic gzipped JSON blob.

    Technical replicates per donor are averaged in log1p CPM space, converted
    via expm1, renormalized to a 1e6 library size, and transformed back with
    log1p — matching build_feedback.py's exact normalization.
    """
    inputs_dir = Path(inputs_dir)
    mean_file = Path(mean_file)
    required_files = ("initial.tsv", "inputs.json", "samples.tsv")
    paths = {name: inputs_dir / name for name in required_files}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input file: {path}")

    input_sha256 = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in paths.items()
    }
    vocabulary_sha256 = hashlib.sha256(mean_file.read_bytes()).hexdigest()

    panel = json.loads(paths["inputs.json"].read_text(encoding="utf-8"))["features"]
    vocabulary = json.loads(mean_file.read_text(encoding="utf-8"))
    ids = [r[0] for r in panel]
    symbols_raw = [r[1].upper() for r in panel]
    counts = Counter(symbols_raw)
    names = [g if g in vocabulary and counts[g] == 1 else "" for g in symbols_raw]

    with paths["initial.tsv"].open(newline="", encoding="utf-8") as f:
        rows = csv.reader(f, delimiter="\t")
        header = next(rows)
        sample_cols = [c.strip() for c in header[1:]]
        gene_ids = []
        raw_rows = []
        for row in rows:
            gene_ids.append(row[0].strip())
            raw_rows.append(row[1:])
    if gene_ids != ids:
        raise ValueError("Feature IDs in initial.tsv do not match inputs.json")

    raw = np.asarray(raw_rows, dtype=float).T  # shape: (n_samples, n_genes)
    if raw.size == 0 or not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("initial.tsv contains empty, non-finite, or negative values")
    totals = raw.sum(axis=1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError("initial.tsv contains a sample with zero total counts")
    profiles = np.log1p(raw * (1e6 / totals))

    aml_groups: dict[str, list[str]] = {}
    lv10_groups: dict[str, list[str]] = {}
    with paths["samples.tsv"].open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            time_h = (row.get("time_hours") or "0").strip()
            if time_h != "0":
                continue
            sid = row["sample_id"].strip()
            pop = row["population"].strip().lower()
            donor = _clean_donor_name(pop, row["donor"])
            if sid not in sample_cols:
                raise ValueError(f"Sample {sid!r} in samples.tsv not found in initial.tsv")
            if pop == "aml":
                aml_groups.setdefault(donor, []).append(sid)
            elif pop == "lv10":
                lv10_groups.setdefault(donor, []).append(sid)
            else:
                raise ValueError(f"Unexpected population {pop!r} in samples.tsv")

    if not aml_groups or not lv10_groups:
        raise ValueError("samples.tsv must contain at least one AML donor and one LV10 donor")

    def _normalize_donor(sample_ids: list[str]) -> list[float]:
        idx = [sample_cols.index(s) for s in sample_ids]
        # Mean of log1p CPM followed by a single renormalization to 1e6 library size.
        lin = np.expm1(profiles[idx].mean(axis=0))
        state = np.log1p(lin * (1e6 / lin.sum()))
        return state.tolist()

    aml_donors = sorted(aml_groups.keys())
    lv10_donors = sorted(lv10_groups.keys())
    aml_profiles = {d: _normalize_donor(aml_groups[d]) for d in aml_donors}
    lv10_profiles = {d: _normalize_donor(lv10_groups[d]) for d in lv10_donors}

    pairs = []
    for aml_d in aml_donors:
        for lv10_d in lv10_donors:
            pairs.append(dict(
                pair_id=f"{aml_d}__{lv10_d}",
                aml_donor=aml_d,
                lv10_donor=lv10_d,
                labels=[f"{aml_d} AML", f"LV10 {lv10_d}"],
                donors=[aml_groups[aml_d], lv10_groups[lv10_d]],
            ))

    obj = dict(
        study="GSE254282",
        ids=ids,
        symbols=names,
        populations=list(POPULATIONS),
        aml_donors=aml_donors,
        lv10_donors=lv10_donors,
        aml_profiles=aml_profiles,
        lv10_profiles=lv10_profiles,
        pairs=pairs,
        input_sha256=input_sha256,
        vocabulary_sha256=vocabulary_sha256,
    )
    _validate_batch_payload(obj)
    return gzip.compress(json.dumps(obj, separators=(",", ":")).encode("utf-8"), mtime=0)


def _header_subtitle(data: bytes | None) -> str:
    if not data:
        return "**GSE254282 · Multi-donor batch evaluation · day zero only (source edition)**"
    payload = _validate_batch_payload(json.loads(gzip.decompress(data)))
    n_aml = len(payload["aml_donors"])
    n_lv10 = len(payload["lv10_donors"])
    n_pairs = len(payload["pairs"])
    study = payload.get("study", "Multi-donor")
    return (
        f"**{study} · {n_pairs} donor pairs ({n_aml} AML × {n_lv10} LV10) · "
        f"day zero only · resumable batch evaluation**"
    )


def build_batch_notebook(data: bytes | None = None) -> str:
    """Build an nbformat-4.5 Colab notebook for multi-pair resumable batch evaluation."""
    if data is not None:
        _validate_batch_payload(json.loads(gzip.decompress(data)))

    cells: list[dict] = []

    def cell(kind: str, body: str) -> None:
        c: dict = dict(
            cell_type=kind,
            id=f"batch-{len(cells)}",
            metadata={},
            source=body.strip().splitlines(keepends=True),
        )
        if kind == "code":
            c.update(outputs=[], execution_count=None)
        cells.append(c)

    def code(body: str) -> None:
        cell("code", body)

    def md(body: str) -> None:
        cell("markdown", body)

    subtitle = _header_subtitle(data)
    md(f"""# Cell Replay Lab  /  Multi-Donor Batch Evaluation
{subtitle}

Select **Runtime → Change runtime type → GPU (T4)** and **Run all**.
One shared 4-bit CellGemma processes all donor pairs across `off`, `fixed`, `exchange`,
and `sender_permutation` modes. Because `Response` caches every generation by prompt SHA-256
and atomically writes to Google Drive after each call, shared donor prompts are computed once
and interrupted sessions resume automatically without losing progress.

This is a software experiment on baseline day-zero expression data. No endpoint matrix is
embedded or read during simulation.""")

    code("""%pip -q install -U transformers accelerate bitsandbytes safetensors huggingface_hub""")

    code("""STEPS = 2 # @param {type:"integer"}
TOKEN_LIMIT = 4096 # @param {type:"integer"}
CHANNEL_PRESET = "tme31" # @param ["tme31", "legacy6"]
TOP_K_CHANNELS = 1 # @param {type:"integer"}
ASSAY = "direct" # @param ["direct", "transwell"]
SUBTRACT_AUTOCRINE = True # @param {type:"boolean"}
EXPRESSED_ONLY = True # @param {type:"boolean"}
MIN_EXPR_GATE = 0.5 # @param {type:"number"}
ONE_WAY = True # @param {type:"boolean"}
RUN_SENDER_PERMUTATION = True # @param {type:"boolean"}
SAVE_CACHE_TO_DRIVE = True # @param {type:"boolean"}
SMOKE_TEST = False # @param {type:"boolean"}
FOUR_BIT = True # @param {type:"boolean"}
USE_HF_SECRET = False # @param {type:"boolean"}
EFFECTIVE_TOKEN_LIMIT = min(TOKEN_LIMIT, 512) if SMOKE_TEST else TOKEN_LIMIT
EFFECTIVE_MIN_EXPR_GATE = float(MIN_EXPR_GATE) if EXPRESSED_ONLY else 0.0
assert STEPS >= 1 and EFFECTIVE_TOKEN_LIMIT > 0 and TOP_K_CHANNELS >= 1 and EFFECTIVE_MIN_EXPR_GATE >= 0.0
import os
from google.colab import files, userdata
CACHE_PATH = '/content/cellgemma_gse254282_batch_cache.json'
DRIVE_EXPORT_DIR = None
if SAVE_CACHE_TO_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_EXPORT_DIR = '/content/drive/MyDrive'
    CACHE_PATH = f'{DRIVE_EXPORT_DIR}/cellgemma_gse254282_batch_cache.json'
if USE_HF_SECRET:
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
import torch
assert torch.cuda.is_available(), 'Choose a GPU runtime'
print(torch.cuda.get_device_name(),
      f'| token limit: {EFFECTIVE_TOKEN_LIMIT}' + (' (SMOKE_TEST)' if SMOKE_TEST else ''),
      f'| preset: {CHANNEL_PRESET} | top_k: {TOP_K_CHANNELS} | min_expr_gate: {EFFECTIVE_MIN_EXPR_GATE}',
      f'| cache: {CACHE_PATH}')""")

    md("""## 1 · Load simulation engine and multi-donor baseline
The simulation engine runs locally in the notebook runtime and never reads an endpoint matrix.
All donor pairs share the same gene panel and mapped symbol vocabulary.""")

    source = (ROOT / "simulator/cellgemma_loop.py").read_text(encoding="utf-8")
    source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    code("# @title Load simulation engine\n" + source)
    cells[-1]["metadata"]["cellView"] = "form"

    packed_snippet = (
        'packed = base64.b64decode("""\n' + base64.encodebytes(data).decode("ascii") + '""")'
        if data is not None
        else "packed, = files.upload().values()  # upload batch_day0.json.gz"
    )
    code("# @title Load multi-donor day-zero profiles\nimport base64, gzip, inspect\n"
         + packed_snippet + """
payload = json.loads(gzip.decompress(packed))
aml_profiles = {d: np.asarray(v, dtype=float) for d, v in payload['aml_profiles'].items()}
lv10_profiles = {d: np.asarray(v, dtype=float) for d, v in payload['lv10_profiles'].items()}
pair_specs = payload['pairs']
pair_ids = [p['pair_id'] for p in pair_specs]
populations = list(payload['populations'])
_first_pair = pair_specs[0]
_first_payload = dict(
    ids=payload['ids'],
    symbols=payload['symbols'],
    cpm_log=np.stack([aml_profiles[_first_pair['aml_donor']],
                      lv10_profiles[_first_pair['lv10_donor']]], axis=0),
)
_, panel, pairs_idx, active_channels, active_contact_only = prepare_channels(
    _first_payload, preset=CHANNEL_PRESET
)
names = [payload['symbols'][i] for i in panel]
n_contact = int(np.asarray(active_contact_only, dtype=bool).sum())
n_soluble = len(active_channels) - n_contact
print(f"Loaded {len(pair_specs)} pairs ({len(payload['aml_donors'])} AML x {len(payload['lv10_donors'])} LV10):", pair_ids)
print(f"Panel: {len(payload['ids'])} genes, {len(panel)} mapped symbols | "
      f"preset '{CHANNEL_PRESET}': {len(active_channels)} active channels "
      f"({n_soluble} soluble, {n_contact} contact-dependent)")
_msg_kwargs = {'subtract_autocrine': SUBTRACT_AUTOCRINE} if 'subtract_autocrine' in inspect.signature(messages).parameters else {}
for p in pair_specs:
    init_pair = np.stack([aml_profiles[p['aml_donor']], lv10_profiles[p['lv10_donor']]], axis=0)
    top_str = []
    for pop_i, pop_name in enumerate(populations):
        scores = messages(init_pair[pop_i], init_pair[1 - pop_i], pairs_idx, **_msg_kwargs)
        best_i = int(np.argmax(scores))
        lig, rec = active_channels[best_i]
        top_str.append(f"{pop_name}<-{lig}->{rec} ({float(scores[best_i]):.3f})")
    print(f"  {p['pair_id']}: " + " | ".join(top_str))""")
    cells[-1]["metadata"]["cellView"] = "form"

    md("""## 2 · One shared model across all donor pairs
The shared `Response` instance reuses cached prompts across pairs and writes to a settings-specific file under the
selected cache directory after every new CellGemma generation.""")

    code("""revision, means, kg, weights, generate = load_colab(EFFECTIVE_TOKEN_LIMIT, FOUR_BIT)
if set(names) - means.keys():
    raise ValueError('Decoder vocabulary has changed')
backend = Response(names, means, kg, weights, generate,
                   channels=active_channels, cache_path=CACHE_PATH)
print('Loaded checkpoint', revision,
      f'| channels={len(active_channels)} ({CHANNEL_PRESET}) | cache={backend.cache_path}')""")

    code("""modes = ['off', 'fixed', 'exchange']
if ONE_WAY:
    modes.extend(['first_receives', 'second_receives'])
if RUN_SENDER_PERMUTATION:
    if 'sender_permutation' in MODES:
        modes.append('sender_permutation')
    else:
        print("WARNING: RUN_SENDER_PERMUTATION=True requested, but 'sender_permutation' is not in MODES; skipping.")
tw_warning = transwell_mask_warning(ASSAY, active_contact_only)
if tw_warning:
    print('=' * 72)
    print(tw_warning)
    print('=' * 72)
def _respond(state, channel):
    update = np.zeros_like(state)
    update[panel] = backend(state[panel], channel)
    return update
per_mode_histories = {m: [] for m in modes}
per_pair_events = {}
all_events = []
batch_t0 = time.monotonic()
for pair_idx, p in enumerate(pair_specs):
    pair_t0 = time.monotonic()
    pid = p['pair_id']
    initial = np.stack([aml_profiles[p['aml_donor']], lv10_profiles[p['lv10_donor']]], axis=0)
    pair_states = {}
    pair_evs = []
    for mode in modes:
        history, evs = rollout(
            initial, [[0, 1], [1, 0]], pairs_idx, _respond,
            mode=mode, steps=STEPS, top_k_channels=TOP_K_CHANNELS,
            assay=ASSAY, contact_only=active_contact_only,
            subtract_autocrine=SUBTRACT_AUTOCRINE,
            min_expr_gate=EFFECTIVE_MIN_EXPR_GATE,
        )
        pair_states[mode] = history
        per_mode_histories[mode].append(history)
        for e in evs:
            ligand, receptor = active_channels[e['channel']]
            rec_ev = dict(pair_id=pid, pair_index=pair_idx,
                          aml_donor=p['aml_donor'], lv10_donor=p['lv10_donor'],
                          mode=mode, ligand=ligand, receptor=receptor, **e)
            pair_evs.append(rec_ev)
            all_events.append(rec_ev)
    if not np.array_equal(pair_states['exchange'][1], pair_states['fixed'][1]):
        raise RuntimeError(f'First-step control mismatch for pair {pid}')
    per_pair_events[pid] = pair_evs
    fb_diff = np.abs(pair_states['fixed'][-1] - pair_states['exchange'][-1]).mean(1)
    print(f"[{pair_idx + 1}/{len(pair_specs)}] {pid} done in {time.monotonic() - pair_t0:.1f}s "
          f"| cache={len(backend.cache)} | |fixed-exchange| AML={fb_diff[0]:.5f}, LV10={fb_diff[1]:.5f}",
          flush=True)
batch_states = {m: np.stack(per_mode_histories[m], axis=0) for m in modes}
summary = truncation_summary(backend.cache)
print(f"Batch complete in {time.monotonic() - batch_t0:.1f}s | shapes:",
      {m: arr.shape for m, arr in batch_states.items()})
print(
    summary['unique_calls'], 'unique calls,', summary['truncated'], 'truncated,',
    f"max_tokens={summary.get('max_tokens')},",
    f"min_unique_word_ratio={summary.get('min_unique_word_ratio')}"
)
if summary['warning']:
    print(summary['warning'])
    print('Incomplete responses. Treat this run as a plumbing check only.')""")

    md("""## 3 · Multi-pair trajectory summary
Mean absolute expression change across all donor pairs for each mode, plus per-pair
feedback divergence `|fixed[-1] - exchange[-1]|`.""")

    code("""import matplotlib.pyplot as plt
import pandas as pd
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
for pop_i, ax in enumerate(axes):
    for mode, hist in batch_states.items():
        # hist shape: (n_pairs, steps+1, 2, n_genes)
        deltas = np.abs(hist[:, :, pop_i, :] - hist[:, 0:1, pop_i, :]).mean(axis=-1)
        mean_curve = deltas.mean(axis=0)
        std_curve = deltas.std(axis=0)
        x_steps = np.arange(STEPS + 1)
        line, = ax.plot(x_steps, mean_curve, 'o-', label=mode)
        ax.fill_between(x_steps, mean_curve - std_curve, mean_curve + std_curve,
                        color=line.get_color(), alpha=0.15)
    ax.set(title=f"{populations[pop_i]} (n={len(pair_ids)} pairs)",
           xlabel='Simulation step', ylabel='Mean |Δ log1p CPM|',
           xticks=range(STEPS + 1))
    ax.legend()
plt.tight_layout()
plt.show()
rows = []
for idx, pid in enumerate(pair_ids):
    fb = np.abs(batch_states['fixed'][idx, -1] - batch_states['exchange'][idx, -1]).mean(1)
    ex = np.abs(batch_states['exchange'][idx, -1] - batch_states['exchange'][idx, 0]).mean(1)
    rows.append(dict(pair_id=pid, aml_exchange_mae=float(ex[0]), lv10_exchange_mae=float(ex[1]),
                     aml_feedback_diff=float(fb[0]), lv10_feedback_diff=float(fb[1])))
display(pd.DataFrame(rows))""")

    md("""## 4 · Export standardized multi-pair archive
Saves `cellgemma_gse254282_8pairs.npz` with full-precision `(n_pairs, steps+1, 2, n_genes)`
trajectories, feature IDs, symbols, pair IDs, populations, and complete run metadata.""")

    code(f"""import shutil
import transformers
summary = truncation_summary(backend.cache)
settings = dict(
    steps=STEPS,
    limit=EFFECTIVE_TOKEN_LIMIT,
    channel_preset=CHANNEL_PRESET,
    top_k_channels=TOP_K_CHANNELS,
    assay=ASSAY,
    subtract_autocrine=SUBTRACT_AUTOCRINE,
    expressed_only=EXPRESSED_ONLY,
    min_expr_gate=EFFECTIVE_MIN_EXPR_GATE,
    run_sender_permutation=RUN_SENDER_PERMUTATION,
    modes=list(modes),
    smoke_test=SMOKE_TEST,
    four_bit=FOUR_BIT,
    save_cache_to_drive=SAVE_CACHE_TO_DRIVE,
)
metadata = dict(
    model='google/cellgemma-e4b',
    revision=revision,
    decoder='parse',
    study=payload.get('study', 'GSE254282'),
    settings=settings,
    pair_ids=list(pair_ids),
    pairs=pair_specs,
    populations=list(populations),
    channels=list(active_channels),
    contact_only=[bool(c) for c in active_contact_only],
    per_pair_events=per_pair_events,
    events=all_events,
    generations=backend.cache,
    truncation_summary=summary,
    input_sha256=payload.get('input_sha256', {{}}),
    vocabulary_sha256=payload.get('vocabulary_sha256', ''),
    baseline_sha256=hashlib.sha256(packed).hexdigest(),
    simulator_sha256={source_hash!r},
    torch=torch.__version__,
    transformers=transformers.__version__,
    gpu=torch.cuda.get_device_name(),
)
path = Path({EXPORT_NPZ_FILENAME!r})
np.savez_compressed(
    path,
    genes=np.array(payload['ids']),
    symbols=np.array(payload['symbols']),
    pair_ids=np.array(pair_ids),
    populations=np.array(populations),
    metadata=json.dumps(metadata),
    **batch_states,
)
export_sha = hashlib.sha256(path.read_bytes()).hexdigest()
print(f"Exported {{path}} | SHA-256 {{export_sha}}")
print(f"Unique calls: {{summary['unique_calls']}}, truncated: {{summary['truncated']}}, "
      f"max_tokens={{summary.get('max_tokens')}}, min_unique_word_ratio={{summary.get('min_unique_word_ratio')}}")
if summary['warning']:
    print(summary['warning'])
if DRIVE_EXPORT_DIR is not None:
    drive_path = Path(DRIVE_EXPORT_DIR) / path.name
    shutil.copy2(path, drive_path)
    print(f"Copied archive to Google Drive: {{drive_path}}")
files.download(str(path))""")

    return json.dumps(
        dict(
            nbformat=4,
            nbformat_minor=5,
            metadata=dict(
                accelerator="GPU",
                kernelspec=dict(name="python3", display_name="Python 3", language="python"),
            ),
            cells=cells,
        ),
        indent=1,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path,
                        help="Inputs directory containing initial.tsv, inputs.json, samples.tsv")
    parser.add_argument("--means", required=True, type=Path,
                        help="PARSE decoder mean_delta_global.json")
    parser.add_argument("--out", required=True, type=Path,
                        help="Output directory outside git")
    parser.add_argument("--filename", default=DEFAULT_NOTEBOOK_FILENAME,
                        help=f"Output notebook filename (default: {DEFAULT_NOTEBOOK_FILENAME})")
    args = parser.parse_args(argv)

    if (not args.filename or Path(args.filename).name != args.filename
            or args.filename in (".", "..")):
        parser.error("--filename must be a plain filename without directory separators")
    if args.out.resolve().is_relative_to(ROOT):
        parser.error("Choose an output directory outside git")

    data = pack_batch(args.inputs, args.means)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "batch_day0.json.gz").write_bytes(data)
    (args.out / args.filename).write_text(build_batch_notebook(data), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
