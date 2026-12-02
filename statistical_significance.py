#!/usr/bin/env python3
"""Paired statistical tests for per-image downstream metrics.

The input CSV must contain one row per sample and method, with columns for the
sample identifier, method name, and metric value. The script aligns samples,
performs one-sided paired Wilcoxon signed-rank tests against the selected
reference method, applies Holm correction across comparisons, and reports the
matched-pairs count and rank-biserial effect size.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    m = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * float(p_values[index]))
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def rank_biserial(differences: np.ndarray) -> float:
    nonzero = differences[differences != 0]
    if nonzero.size == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    denominator = positive + negative
    return 0.0 if denominator == 0 else (positive - negative) / denominator


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired Wilcoxon tests on per-image task metrics.")
    parser.add_argument("--input", required=True, help="CSV containing sample, method, and metric columns.")
    parser.add_argument("--reference", required=True, help="Reference method, normally TGF-PNCA.")
    parser.add_argument("--sample_column", default="sample_id")
    parser.add_argument("--method_column", default="method")
    parser.add_argument("--metric_column", default="metric")
    parser.add_argument("--alternative", choices=["greater", "less", "two-sided"], default="greater")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--output", default="statistical_significance.json")
    args = parser.parse_args()

    values: dict[str, dict[str, float]] = defaultdict(dict)
    with Path(args.input).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {args.sample_column, args.method_column, args.metric_column}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV must include columns: {sorted(required)}")
        for row in reader:
            values[row[args.method_column]][row[args.sample_column]] = float(row[args.metric_column])

    if args.reference not in values:
        raise KeyError(f"Reference method {args.reference!r} is absent from the input.")
    comparisons = []
    raw_p = []
    reference = values[args.reference]
    for method in sorted(values):
        if method == args.reference:
            continue
        shared = sorted(set(reference) & set(values[method]))
        if not shared:
            continue
        ref = np.asarray([reference[s] for s in shared], dtype=float)
        other = np.asarray([values[method][s] for s in shared], dtype=float)
        differences = ref - other
        if np.all(differences == 0):
            statistic, p_value = 0.0, 1.0
        else:
            result = wilcoxon(ref, other, alternative=args.alternative, zero_method="wilcox", method="auto")
            statistic, p_value = float(result.statistic), float(result.pvalue)
        comparisons.append({
            "reference": args.reference,
            "comparison": method,
            "matched_pairs": len(shared),
            "reference_mean": float(ref.mean()),
            "comparison_mean": float(other.mean()),
            "mean_difference": float(differences.mean()),
            "wilcoxon_statistic": statistic,
            "p_value": p_value,
            "rank_biserial_effect_size": rank_biserial(differences),
        })
        raw_p.append(p_value)

    adjusted = holm_adjust(raw_p) if raw_p else []
    for record, p_adj in zip(comparisons, adjusted):
        record["holm_adjusted_p_value"] = p_adj
        record["significant"] = bool(p_adj < args.alpha)

    output = {
        "test": "paired Wilcoxon signed-rank",
        "alternative": args.alternative,
        "multiple_comparison_correction": "Holm",
        "alpha": args.alpha,
        "comparisons": comparisons,
    }
    Path(args.output).write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
