"""Freeze crossed-donor GSE254282 forecasts from the isolated day-zero import."""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from benchmarks.frozen_replay import (CONFIG, STEPS, SEED, CytoSigPriors,
    PairwiseCytoSigOperator, PermutedSender, digest, matrix)
from benchmarks.import_aml import DAY_ZERO, H24


def freeze(inputs, centroid, lr, bundle):
    ids = [f"GSM{i}" for group in DAY_ZERO.values() for i in group]
    genes, data = matrix(inputs / "initial.tsv", "counts", ids)
    features = json.loads((inputs / "inputs.json").read_text())["features"]
    if genes != [f[0] for f in features]:
        raise ValueError("Feature ID mismatch")
    prior = CytoSigPriors.from_files([f[1] for f in features], centroid, lr)
    if (not any(prior.cytokine_lr_edges) or not prior.response_matrix.any()
            or not np.isfinite(prior.response_matrix).all()):
        raise ValueError("Missing or invalid priors")
    donors = (sorted(H24), sorted(set(DAY_ZERO) - set(H24)))
    # Equal weight per donor. Replicate libraries are averaged in log1p CPM.
    starts = {d: np.mean([data[f"GSM{i}"] for i in group], axis=0)
              for d, group in DAY_ZERO.items()}
    pools = [[starts[d] for d in group] for group in donors]
    centers = np.array([np.median(pool, axis=0) for pool in pools])
    pooled = np.array([np.mean(pool, axis=0) for pool in pools])
    rows, forecasts = [], []
    for aml in donors[0]:
        for tcell, gsm in zip(donors[1], H24[aml], strict=True):
            for k, pop in enumerate(("aml", "lv10")):
                receiver, sender = (aml, tcell) if k == 0 else (tcell, aml)
                own = starts[receiver]
                alternatives = donors[1-k]
                swap = alternatives[(alternatives.index(sender)+1) % len(alternatives)]

                def run(partner, operator=PairwiseCytoSigOperator):
                    return operator(prior, CONFIG).rollout(
                        np.stack([own, starts[partner]]), np.array([[0., 1.], [1., 0.]]),
                        n_steps=STEPS, dt=1., homeostatic_targets=centers[[k, 1-k]],
                        relaxation_rate=1.)[0]

                base = centers[k] + np.exp(-1.) * (own - centers[k])
                forecasts.append(dict(start=own, pooled=pooled[k], patient=own,
                    independent=base, scale99=.99 * base, direct=(own + starts[sender])/2,
                    candidate=run(sender), partner_swap=run(swap),
                    sender_permutation=run(sender, PermutedSender)))
                rows.append(dict(sample_id=f"GSM{gsm}:{pop}", population=pop,
                    role="outcome", time_hours="24", arm="standard", patient=aml,
                    tcell=tcell, swapped_sender=swap))
    arrays = {key: np.stack([f[key] for f in forecasts]) for key in forecasts[0]}
    if any(a.shape != (16, len(genes)) or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Incomplete or nonfinite prediction")
    sources = [inputs / "initial.tsv", inputs / "inputs.json", centroid, lr,
               ROOT.parent / "simulator/pairwise_cytosig.py",
               *(ROOT / p for p in ("import_aml.py", "freeze_aml.py", "frozen_replay.py",
                                    "diagnostics.py", "run_cytosig_replay.py"))]
    meta = dict(study="GSE254282", genes=genes, rows=rows, config=asdict(CONFIG),
                steps=STEPS, seed=SEED, numpy=np.__version__, python=sys.version,
                source_sha256={p.name: digest(p) for p in sources})
    with bundle.open("xb") as f:
        np.savez_compressed(f, metadata=json.dumps(meta, sort_keys=True),
                            swap_available=np.ones(len(rows), dtype=bool), **arrays)
    print(digest(bundle))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "centroid", "lr", "bundle"):
        parser.add_argument(name, type=Path)
    freeze(**vars(parser.parse_args()))
