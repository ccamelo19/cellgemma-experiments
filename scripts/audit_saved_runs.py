"""CPU-only sensitivity and baseline metrics for the historical audit."""

import json
import math
import re
from collections import Counter, defaultdict
from statistics import correlation, mean, median

MHC_GENES = ("B2M", "HLA-A", "HLA-B", "HLA-C")
# R10/R11 use the engine reason, with R11's additional output-cap check.
FLAG_SOURCES = {"round10": "recorded_engine_flag", "round11": "recorded_engine_or_cap_flag",
                "round12": "recorded_engine_or_cap_flag", "direct": "recorded_engine_or_cap_flag"}


def truncation(record, source):
    """Return status and evidence. A legacy false flag cannot establish completion."""
    reason = record.get("finish_reason")
    if reason == "length":
        return "truncated", "finish_reason"
    if reason == "stop":
        return "completed", "finish_reason"
    if reason is not None:
        return "unknown", "other_finish_reason"
    method = FLAG_SOURCES.get(source.split("_", 1)[0])
    flag = record.get("truncated")
    if method and isinstance(flag, bool):
        return ("truncated" if flag else "completed"), method
    if flag is True:
        return "truncated", "legacy_cap_flag"
    return "unknown", "missing_reliable_stop_evidence"


def truncation_counts(records, source):
    evidence = Counter(truncation(record, source) for record in records)
    total = len(records)
    truncated, completed, unknown = (
        sum(n for (status, _), n in evidence.items() if status == key)
        for key in ("truncated", "completed", "unknown")
    )
    return {
        "n": total, "truncated": truncated, "completed": completed, "unknown": unknown,
        "trunc_pct": round(100 * truncated / total, 1) if total and not unknown else None,
        "evidence": {f"{status}:{method}": n for (status, method), n in sorted(evidence.items())},
    }


def matched_deltas(arms, source, contrast, completed_only=False):
    """Match exact input and seed before filtering, then give each input equal weight."""
    indexed = []
    for arm in arms:
        records = {(r["cell_idx"], r["seed"]): r for r in arm}
        if len(records) != len(arm):
            raise ValueError(f"Duplicate input/seed in {source}")
        indexed.append(records)
    by_input = defaultdict(list)
    for key in sorted(set.intersection(*(set(records) for records in indexed))):
        trial = [records[key] for records in indexed]
        if completed_only and any(truncation(r, source)[0] != "completed" for r in trial):
            continue
        by_input[key[0]].append(contrast(*trial))
    return {idx: mean(values) for idx, values in by_input.items()}, sum(map(len, by_input.values()))


def sensitivity(arms, source, contrast):
    results = {}
    for label, clean in (("all_matched", False), ("completed_matched", True)):
        values, pairs = matched_deltas(arms, source, contrast, clean)
        results[label] = {
            "n_inputs": len(values), "n_seed_matches": pairs,
            "effect": round(mean(values.values()), 6) if values else None,
        }
    return results


def factorial_audit(arms, source, controls, score):
    def genes(record):
        return record.get("genes") or record["tracked_lfc"]

    def interaction(c, d, i):
        return score(genes(c)) - score(genes(d)) - score(genes(i))

    def highest_single_agent(c, d, i):
        return score(genes(c)) - max(score(genes(d)), score(genes(i)))

    trunc = {label: truncation_counts(arm, source)
             for label, arm in zip(("combo", "drug", "ifng"), arms)}
    components = {}
    for gene in (*MHC_GENES, "CD274"):
        def component(c, d, i):
            values = [genes(record)[gene] for record in (c, d, i)]
            if gene == "CD274":
                values = [-max(0, value) for value in values]
            return values[0] - values[1] - values[2]

        values, _ = matched_deltas(arms, source, component)
        components["clipped_CD274_penalty" if gene == "CD274" else gene] = round(mean(values.values()), 6)

    values, _ = matched_deltas(arms, source, interaction)
    wells = defaultdict(list)
    for idx, value in values.items():
        samples = controls[idx].get("samples", []) if idx < len(controls) else []
        if len(samples) == 1:
            wells[samples[0]].append(value)
    return {
        "truncation": trunc,
        "score_interaction_sensitivity": sensitivity(arms, source, interaction),
        "matched_seed_hsa_sensitivity": sensitivity(arms, source, highest_single_agent),
        "score_interaction_components": components,
        "well_sensitivity": {
            "n_inputs_with_one_source_well": sum(map(len, wells.values())),
            "n_inputs_without_unique_well": len(values) - sum(map(len, wells.values())),
            "single_well_input_effects": {
                well: {"n_inputs": len(group), "effect": round(mean(group), 6)}
                for well, group in sorted(wells.items())
            },
            "equal_well_effect": round(mean(map(mean, wells.values())), 6) if len(wells) > 1 else None,
        },
    }


def ranks(values):
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    result = [0.0] * len(values)
    start = 0
    while start < len(indexed):
        end = start + 1
        while end < len(indexed) and indexed[end][1] == indexed[start][1]:
            end += 1
        for index, _ in indexed[start:end]:
            result[index] = (start + end + 1) / 2
        start = end
    return result


def accuracy(prediction, observed):
    if not observed:
        return {"n": 0, "mae_ln": None, "sign_accuracy": None, "spearman": None}
    rho = None
    if len(set(prediction)) > 1 and len(set(observed)) > 1:
        rho = round(correlation(ranks(prediction), ranks(observed)), 6)
    def sign(value):
        return (value > 0) - (value < 0)
    return {
        "n": len(observed),
        "mae_ln": round(mean(abs(p - y) for p, y in zip(prediction, observed)), 6),
        "sign_accuracy": round(mean(sign(p) == sign(y) for p, y in zip(prediction, observed)), 6),
        "spearman": rho,
    }


def decoder_benchmark(results_dir, validation_dir, rank_data, *, fixed_panel=None):
    """Join saved single-agent predictions to the measured tables shipped in the repo."""
    observations = defaultdict(dict)
    for item in rank_data["top_40"] + rank_data["bottom_15"]:
        for line, genes in item["per_line"].items():
            name = {"CVCL_0023": "A549", "CVCL_0218": "COLO205", "CVCL_0320": "HT29"}.get(line)
            if name:
                observations[name, item["drug"], 0.5].update(
                    {g: x for g, x in genes.items() if x is not None}
                )
    for line in ("colo205", "ht29"):
        plates = defaultdict(list)
        data = json.loads((validation_dir / f"tahoe_{line}_ground_truth.json").read_text())
        for row in data:
            key = line.upper(), row["drug"], float(row["concentration"]), row["gene_name"]
            plates[key].append(row["log2FoldChange"])
        for (*condition, gene), values in plates.items():
            observations[tuple(condition)][gene] = mean(values)
    a549 = json.loads((validation_dir / "tahoe_a549_validation.json").read_text())
    for row in a549["step1a_ground_truth"]:
        if row["found_in_tahoe"]:
            observations["A549", row["compound"], 0.5].update({
                gene: entry["measured_log2fc_0.5uM"]
                for gene, entry in row["gene_comparison_0.5uM"].items()
                if entry["measured_log2fc_0.5uM"] is not None
            })

    baseline_values = defaultdict(list)
    groups = defaultdict(list)
    for path in sorted(results_dir.glob("round*_results.json")):
        data = json.loads(path.read_text())
        records = data.get("records", data.get("part1_records"))
        if records is None:
            records = [dict(r, stage=stage) for stage in ("stage_a", "stage_b")
                       for r in data[stage]["records"]]
        for record in records:
            genes = record.get("raw_genes") or record.get("genes") or record.get("tracked_lfc") or {}
            if path.name.startswith("round10_"):
                for gene, residual in record["residuals"].items():
                    baseline_values[gene].append(round(genes[gene] - residual, 5))
            if "stage" in record:
                condition = "A549", record["compound"], 0.5
                groups[path.name, record["stage"], condition].append((genes, None))
                continue
            match = re.fullmatch(r"(.+?)_(\d+(?:\.\d+)?)uM", record.get("label", ""))
            if not match or not genes or "cell_line" not in record:
                continue
            drug, dose = match.groups()
            if drug == "XRK3F2" or drug.startswith("Combo_"):
                continue
            condition = record["cell_line"], drug, float(dose)
            group = path.name, record.get("regime", record.get("stage", "")), condition
            groups[group].append((genes, record.get("dedup_genes")))
    baseline = {g: median(v) for g, v in baseline_values.items()}
    disagreements = {
        gene: sum(abs(value - baseline[gene]) > 0.000021 for value in values)
        for gene, values in baseline_values.items()
    }
    if any(n * 2 >= len(baseline_values[g]) for g, n in disagreements.items()):
        raise ValueError("Round 10 residuals do not recover a dominant per-gene baseline")

    rows = []
    unmatched = []
    matched_vectors = defaultdict(lambda: defaultdict(list))
    for (source, regime, condition), predictions in sorted(groups.items()):
        observed = observations.get(condition, {})
        shared = sorted(set(observed).intersection(*(p.keys() for p, _ in predictions)))
        if not shared:
            unmatched.append([source, regime, *condition])
            continue
        dedup = all(d is not None for _, d in predictions)
        comparable = [g for g in shared if g in baseline]
        if fixed_panel is not None:
            if not fixed_panel or not set(fixed_panel).issubset(comparable):
                raise ValueError("Requested panel unavailable for a matched group")
            comparable = sorted(set(fixed_panel))
        panels = [("all_measured", shared), ("mean_delta_shared", comparable)]
        metrics = {}
        for panel, genes in panels:
            y = [observed[g] * math.log(2) for g in genes]
            preds = {"raw": [mean(p[g] for p, _ in predictions) for g in genes],
                     "zero": [0.0] * len(genes)}
            if dedup:
                preds["dedup"] = [mean(d[g] for _, d in predictions) for g in genes]
            if panel == "mean_delta_shared":
                preds["mean_delta_global"] = [baseline[g] for g in genes]
                for method, values in preds.items():
                    for gene, prediction, truth in zip(genes, values, y):
                        matched_vectors[source, regime, condition[0], gene][method].append((prediction, truth))
            metrics[panel] = {"genes": genes, **{method: accuracy(values, y) for method, values in preds.items()}}
        rows.append({"source_file": source, "regime": regime, "condition": condition,
                     "n_saved_predictions": len(predictions), "n_measured_genes": len(observed),
                     "metrics": metrics})
    across_drug = []
    for (source, regime, line, gene), methods in sorted(matched_vectors.items()):
        if len(methods["raw"]) < 2:
            continue
        across_drug.append({
            "source_file": source, "regime": regime, "cell_line": line, "gene": gene,
            "metrics": {method: accuracy(*zip(*pairs)) for method, pairs in methods.items()},
        })
    return {"mean_delta_global_rounded_from_round10": baseline,
            "round10_baseline_reconstruction_disagreements": disagreements,
            "matched_groups": len(rows), "matched_conditions": len({tuple(r["condition"]) for r in rows}),
            "unmatched_groups": unmatched, "excluded_compound_form_mismatches": ["XRK3F2"],
            "by_group": rows, "across_drug_within_line_round_and_gene": across_drug}
