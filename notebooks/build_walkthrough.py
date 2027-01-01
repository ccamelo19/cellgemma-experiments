"""Build the portable results walkthrough from checked-in score tables."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.replay_summary import runs


def build():
    cells = []

    def add(kind, text):
        cell = dict(cell_type=kind, id=f"replay-{len(cells)}", metadata={},
                    source=text.strip().splitlines(keepends=True))
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    add("markdown", """
# CellDuo · Does feedback improve the forecast?

**GSE254282**  ·  Human AML and LV10 T cells  ·  24 hours  ·  36,601 expression features

Run all cells on a CPU. These are saved full-panel errors for one co-culture pair.
The notebook needs only Python and Matplotlib. It contains no raw profiles and downloads nothing.

We start with the day-zero profiles and compare the forecast with measured expression
at 24 hours. Each update uses the previous state of both populations. **Fixed sender**
keeps the partner at day zero while letting the receiving population change.
**Two-way** lets the partner change too. This comparison isolates what the second step adds.
""")
    data = {str(meta["limit"]): dict(preset=meta["channel_preset"], truncated=meta["truncated"],
            calls=meta["unique_calls"], errors=rows) for meta, rows in runs()}
    add("code", "# @title Load the published errors from benchmarks/reports\n"
        "runs = " + json.dumps(data, indent=2))
    add("markdown", """
## 1 · Pick a comparison

Try **off** (the day-zero profile) and then **fixed**. A lower mean absolute error
(MAE) means the forecast is closer to measurement. Both panels start at zero.
The two runs use different channel settings as well as different token limits.
""")
    add("code", """
import matplotlib.pyplot as plt

token_limit = "4096" # @param ["4096", "2048"]
control = "off" # @param ["off", "fixed", "direct", "scale99", "sender_permutation"]
names = {"off":"Day zero", "fixed":"Fixed sender", "direct":"Midpoint",
         "scale99":"99% of day zero", "sender_permutation":"Shuffled sender"}
run = runs[token_limit]
print(f"{run['preset']}  ·  {run['truncated']} of {run['calls']} model responses hit the token limit")
fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), layout="constrained")
for ax, (population, scores) in zip(axes, run["errors"].items()):
    values = [scores[control], scores["exchange"]]
    bars = ax.barh([1, 0], values, height=0.55, color=["#536488", "#08776c"])
    ax.bar_label(bars, fmt="%.6f", padding=5)
    ax.set(yticks=[1, 0], yticklabels=[names[control], "Two-way"], xlim=(0, 0.30))
    ax.set_title(population, loc="left", weight="bold")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e3e8ec")
    print(f"{population}  |  two-way minus {control} = {values[1] - values[0]:+.5g}")
axes[-1].set_xlabel("Mean absolute error (log1p CPM)   ·   lower is better")
plt.show()
""")
    add("markdown", """
## 2 · Compare against every control

The midpoint averages the two starting profiles. The 99% control shrinks the starting
profile slightly. The shuffled control permutes sender gene indices. Two-way feedback
must have a lower error than **every** comparator in each population. We compare
unrounded numbers so a displayed tie cannot hide a small difference.
""")
    add("code", """
for cap, item in runs.items():
    for pop, scores in item["errors"].items():
        controls = {k:v for k,v in scores.items() if k != "exchange"}
        best = min(controls, key=controls.get)
        gap = scores["exchange"] - controls[best]
        verdict = "PASS" if gap < 0 else "TIE" if gap == 0 else "LOSS"
        print(f"{cap}   {pop:12}  {verdict:4}  vs {names[best]:13}  difference {gap:+.6g}")
""")
    add("markdown", """
## What can we conclude?

At 4,096 tokens both forecasts improve on keeping the expression profile unchanged.
The T-cell prediction is identical to the fixed-sender result, and the simpler
midpoint is more accurate for AML. Neither configuration clears the full test.

Both runs used the same sample with inferred population labels. Several generations
ended at the token limit. Generalization and a benefit from feedback remain open.

[Read the evidence and limitations](https://github.com/ccamelo19/cellgemma-experiments/blob/main/docs/RESULTS.md)
 · [Inspect the score reports](https://github.com/ccamelo19/cellgemma-experiments/tree/main/benchmarks/reports)
""")
    return dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(
        name="python3", display_name="Python 3", language="python")), cells=cells)


if __name__ == "__main__":
    output = ROOT / "notebooks/00_feedback_results.ipynb"
    output.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
