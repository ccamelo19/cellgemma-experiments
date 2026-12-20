"""Score the saved Panobinostat 0.5 uM arm and the CPU preview separately."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

from score_controls import metrics

home = Path.home()
archive = Path(__file__).resolve().parents[1] / "experiments/tahoe_drug_screen"
controls = json.loads((archive / "controls/a549_controls.json").read_text())
records = json.loads((archive / "results/round3_ifng_factorial_results.json").read_text())["records"]
validation = json.loads((archive / "validation/tahoe_a549_validation.json").read_text())
drug = next(r for r in validation["step1a_ground_truth"] if r["compound"] == "Panobinostat")
panel = drug["gene_comparison_0.5uM"]
truth = [r["measured_log2fc_0.5uM"] * math.log(2) for r in panel.values()]
shifts = json.loads((home / "Downloads/cellgemma-e4b/decoders/tahoe/mean_delta_global.json").read_text())
indices = {g.upper(): i for i,g in enumerate(controls["genes"])}
groups = {}
for row in records:
    if row["cell_line"] == "A549" and row["label"] == "Panobinostat_0.5uM":
        groups.setdefault(row["cell_idx"], []).append(row)
assert set(groups) == set(range(10))
cells = [controls["cells"][i] for i in groups]
print(sum(c["n_single_cells"] for c in cells), {s for c in cells for s in c["samples"]},
      {p for c in cells for p in c["plates"]})
predictions = []
baselines = []
for i, runs in groups.items():
    assert sorted(r["seed"] for r in runs) == [101, 202, 303]
    expression = controls["cells"][i]["expression"]
    predictions.append([mean(r["tracked_lfc"][g] for r in runs) for g in panel])
    baselines.append([max(-expression[indices[g]], shifts[g]) for g in panel])
predicted = list(map(mean, zip(*predictions)))
baseline = list(map(mean, zip(*baselines)))
preview = json.loads((home / "CellGemma-prediction.json").read_text())
assert "Panobinostat" in preview["treatment"] and "0.5 uM" in preview["treatment"]
print("Preview overlap", set(panel) & {preview["genes"][i] for i in preview["ranked_indices"]})
ids = [preview["genes"].index(g) for g in panel]
cpu = [preview["prediction"][i] - preview["input"][i] for i in ids]
zero = [0.] * len(panel)
for name, values in [("PB20", predicted), ("baseline", baseline), ("zero", zero), ("preview", cpu)]:
    print(name, metrics(zero, values, truth))
print("Inputs beating baseline",sum(metrics(zero,p,truth)[0] < metrics(zero,b,truth)[0]
                                      for p,b in zip(predictions,baselines)))
with Path(__file__).with_suffix(".csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["gene","measured_ln","PB20_prediction","PB20_mean_shift","CPU_preview"])
    for gene, *values in zip(panel,truth,predicted,baseline,cpu):
        writer.writerow([gene, *(round(x,7) for x in values)])
