#!/usr/bin/env python3
# Paper-aligned entry point: EPE convergence and stability over 15 independent runs.
"""Regenerate the EPE convergence figure from independent-run JSON logs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent
if REPO.name == "scripts":
    REPO = REPO.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tgfpnca.utils import load_json, save_json

# AAAI uses newtxtext. Rendering through LaTeX embeds Type-1 newtx fonts and
# avoids Type-3 and CID/Identity-H fonts in the vector PDF. All labels are at
# least 9 pt at the generated final size.
mpl.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})


def _aggregate_one_run(path: str) -> tuple[np.ndarray, np.ndarray]:
    obj = load_json(path)
    records = obj.get("records", obj) if isinstance(obj, dict) else obj
    if isinstance(records, dict):
        records = [records]
    if not records:
        raise ValueError(f"No EPE records found in {path}.")
    max_iter = min(len(record.get("trace", [])) for record in records)
    if max_iter <= 0:
        raise ValueError(f"No convergence trace found in {path}.")
    best_per_pair = np.asarray([
        np.maximum.accumulate([float(record["trace"][i]["best_reward"]) for i in range(max_iter)])
        for record in records
    ], dtype=np.float64)
    best = best_per_pair.mean(axis=0)
    elite = np.asarray([
        [float(record["trace"][i].get("elite_mean_reward", record["trace"][i].get("mean_reward")))
         for i in range(max_iter)]
        for record in records
    ], dtype=np.float64).mean(axis=0)
    return best, elite


def _mean_std(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1) if values.shape[0] > 1 else np.zeros_like(mean)
    return mean, std


def draw_convergence(
    ax: plt.Axes,
    best: np.ndarray,
    elite: np.ndarray,
    candidates_per_iteration: int = 300,
) -> None:
    iterations = np.arange(1, best.shape[1] + 1)
    best_mean, best_std = _mean_std(best)
    elite_mean, elite_std = _mean_std(elite)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    best_color, elite_color = colors[0], colors[1]

    for mean, std, color in (
        (best_mean, best_std, best_color),
        (elite_mean, elite_std, elite_color),
    ):
        lower, upper = mean - std, mean + std
        ax.fill_betweenx(iterations, lower, upper, color=color, alpha=0.35, linewidth=0, zorder=1)
        ax.plot(lower, iterations, color=color, linewidth=0.35, alpha=0.85, zorder=2)
        ax.plot(upper, iterations, color=color, linewidth=0.35, alpha=0.85, zorder=2)

    ax.plot(best_mean, iterations, color=best_color, marker="o", markersize=2.8,
            markeredgewidth=0.6, linewidth=0.8, label="Best reward", zorder=4)
    ax.plot(elite_mean, iterations, color=elite_color, marker="s", markersize=2.8,
            markeredgewidth=0.6, linewidth=0.8, label="Elite mean reward", zorder=4)

    ax.set_xlabel("Reward", labelpad=1)
    ax.set_ylabel("EPE iteration", labelpad=0)
    ax.set_ylim(1, len(iterations))
    shown = [x for x in (1, 3, 6, 9, 11, 13, 15) if x <= len(iterations)]
    if len(iterations) not in shown:
        shown.append(len(iterations))
    ax.set_yticks(sorted(set(shown)))
    x_min = min(float((best_mean-best_std).min()), float((elite_mean-elite_std).min()))
    x_max = max(float((best_mean+best_std).max()), float((elite_mean+elite_std).max()))
    margin = max(0.015, 0.08 * (x_max - x_min))
    ax.set_xlim(x_min - margin, min(1.005, x_max + margin))
    ax.tick_params(axis="both", width=0.8, length=3, pad=2)
    ax.grid(True, linewidth=0.35, alpha=0.4, zorder=0)
    ax.legend(loc="upper left", handlelength=1.6, handletextpad=0.6,
              labelspacing=0.35, borderpad=0.35, frameon=True)

    right = ax.twinx()
    right.set_ylim(ax.get_ylim())
    ticks = ax.get_yticks()
    ticks = ticks[(ticks >= 1) & (ticks <= len(iterations))]
    right.set_yticks(ticks)
    right.set_yticklabels([f"{int(t)*candidates_per_iteration/1000:g}k" for t in ticks])
    right.set_ylabel("Total programs\nper sample", labelpad=1.2)
    right.tick_params(axis="y", width=0.8, length=3, pad=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot mean EPE rewards and one-standard-deviation bands across runs.")
    parser.add_argument("--inputs", nargs="+", required=True, help="EPE JSON files from independent random seeds.")
    parser.add_argument("--output", default="epe_convergence.pdf")
    parser.add_argument("--png_output", default="epe_convergence.png")
    parser.add_argument("--summary", default="epe_convergence.json")
    parser.add_argument("--candidates_per_iteration", type=int, default=300)
    args = parser.parse_args()

    runs = [_aggregate_one_run(path) for path in args.inputs]
    min_len = min(len(item[0]) for item in runs)
    best = np.stack([item[0][:min_len] for item in runs])
    elite = np.stack([item[1][:min_len] for item in runs])

    fig, ax = plt.subplots(figsize=(3.7, 1.8), constrained_layout=True)
    draw_convergence(ax, best, elite, args.candidates_per_iteration)
    fig.savefig(args.output, bbox_inches="tight", pad_inches=0.015)
    fig.savefig(args.png_output, dpi=600, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)

    best_mean, best_std = _mean_std(best)
    elite_mean, elite_std = _mean_std(elite)
    save_json({
        "iteration": list(range(1, min_len + 1)),
        "candidates_per_iteration": args.candidates_per_iteration,
        "best_mean": best_mean.tolist(),
        "best_std": best_std.tolist(),
        "elite_mean": elite_mean.tolist(),
        "elite_std": elite_std.tolist(),
        "std_definition": "sample standard deviation across independent runs (ddof=1)",
    }, args.summary)


if __name__ == "__main__":
    main()
