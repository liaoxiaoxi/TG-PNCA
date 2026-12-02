#!/usr/bin/env python3
"""Plot the real action-behavior analysis used for the supplementary figure."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# AAAI-compatible Type-1 newtx fonts. The required newtx packages are part of
# standard TeX Live/MiKTeX distributions used to compile the AAAI manuscript.
mpl.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})


def _read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def _load_stats(directory: Path) -> dict[str, np.ndarray]:
    path = directory / "action_statistics.npz"
    if not path.exists():
        raise FileNotFoundError(f"Run exp_action_semantics_aaai.py first: {path}")
    with np.load(path) as obj:
        return {key: obj[key] for key in obj.files}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compose real single-action rollouts and dataset-level action statistics."
    )
    parser.add_argument("--detection_dir", required=True,
                        help="LLVIP action-analysis directory containing rollouts and action_statistics.npz.")
    parser.add_argument("--segmentation_dir", required=True,
                        help="FMB action-analysis directory containing action_statistics.npz.")
    parser.add_argument("--output", default="action_behavior.pdf")
    parser.add_argument("--png_output", default="action_behavior.png")
    args = parser.parse_args()

    det_dir = Path(args.detection_dir)
    seg_dir = Path(args.segmentation_dir)
    det = _load_stats(det_dir)
    seg = _load_stats(seg_dir)

    actions = len(det["usage"])
    bases = det["basis_preference"].shape[1]
    rollouts = [("IR/VIS", None), ("Full", det_dir / "Full.png")]
    # The first panel overlays IR and VIS side-by-side to match the paper layout.
    for k in range(actions):
        rollouts.append((f"A{k}", det_dir / f"A{k}.png"))

    fig = plt.figure(figsize=(7.0, 5.25))
    outer = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.05, 1.0],
                             hspace=0.36, wspace=0.28)

    # Top-left: representative source/full/single-action results.
    grid = outer[0, 0].subgridspec(2, 4, wspace=0.03, hspace=0.18)
    ir = _read_gray(det_dir / "IR.png")
    vis = _read_gray(det_dir / "VIS.png")
    for idx, (title, path) in enumerate(rollouts):
        ax = fig.add_subplot(grid[idx // 4, idx % 4])
        if path is None:
            joined = np.concatenate([ir, vis], axis=1)
            ax.imshow(joined, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(_read_gray(path), cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, pad=1.5)
        ax.axis("off")

    # Top-right: pairwise residual cosine similarity on LLVIP.
    ax_cos = fig.add_subplot(outer[0, 1])
    cosine = det["residual_cosine_similarity"]
    im_cos = ax_cos.imshow(cosine, vmin=-1.0, vmax=1.0, aspect="equal")
    ax_cos.set_xticks(range(actions), [f"A{k}" for k in range(actions)])
    ax_cos.set_yticks(range(actions), [f"A{k}" for k in range(actions)])
    ax_cos.set_xlabel("Action", labelpad=1)
    ax_cos.set_ylabel("Action", labelpad=1)
    ax_cos.set_title("Pairwise residual cosine similarity", pad=3)
    for i in range(actions):
        for j in range(actions):
            ax_cos.text(j, i, f"{cosine[i,j]:.2f}", ha="center", va="center", fontsize=9)
    cbar = fig.colorbar(im_cos, ax=ax_cos, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine similarity", fontsize=9, labelpad=2)
    cbar.ax.tick_params(labelsize=9)

    lower_left = outer[1, 0].subgridspec(2, 1, height_ratios=[1.05, 0.75], hspace=0.55)

    # Bottom-left top: action-dependent dynamic-basis preferences on LLVIP.
    ax_basis = fig.add_subplot(lower_left[0, 0])
    basis = det["basis_preference"].T
    im_basis = ax_basis.imshow(basis, vmin=0.0, vmax=max(float(basis.max()), 1e-6), aspect="auto")
    ax_basis.set_xticks(range(actions), [f"A{k}" for k in range(actions)])
    ax_basis.set_yticks(range(bases), [f"B{m+1}" for m in range(bases)])
    ax_basis.set_xlabel("Action", labelpad=1)
    ax_basis.set_ylabel("Dynamic residual basis", labelpad=1)
    ax_basis.set_title("Action-dependent dynamic-basis preferences", pad=3)
    for m in range(bases):
        for k in range(actions):
            ax_basis.text(k, m, f"{basis[m,k]:.2f}", ha="center", va="center", fontsize=9)
    cbar = fig.colorbar(im_basis, ax=ax_basis, fraction=0.046, pad=0.04)
    cbar.set_label("Average basis weight", fontsize=9, labelpad=2)
    cbar.ax.tick_params(labelsize=9)

    # Bottom-left bottom: task-dependent action usage.
    ax_usage = fig.add_subplot(lower_left[1, 0])
    x = np.arange(actions)
    width = 0.36
    ax_usage.bar(x - width / 2, det["usage"], width=width, label="Detection")
    ax_usage.bar(x + width / 2, seg["usage"], width=width, label="Segmentation")
    ax_usage.set_xticks(x, [f"A{k}" for k in range(actions)])
    ax_usage.set_xlabel("Action", labelpad=1)
    ax_usage.set_ylabel("Usage frequency", labelpad=1)
    ax_usage.set_title("Task-dependent action usage", pad=3)
    ax_usage.legend(frameon=True, ncol=2, handlelength=1.2, columnspacing=0.8,
                    handletextpad=0.4, borderpad=0.25)
    ax_usage.grid(axis="y", linewidth=0.35, alpha=0.35)

    # Bottom-right: real residual-magnitude distributions on LLVIP.
    ax_mag = fig.add_subplot(outer[1, 1])
    values = [det[f"magnitude_A{k}"] for k in range(actions)]
    ax_mag.boxplot(values, tick_labels=[f"A{k}" for k in range(actions)],
                   showfliers=False, showmeans=True)
    ax_mag.set_xlabel("Action", labelpad=1)
    ax_mag.set_ylabel("Mean magnitude", labelpad=1)
    ax_mag.set_title("Per-action residual magnitude", pad=3)
    ax_mag.grid(axis="y", linewidth=0.35, alpha=0.35)

    fig.savefig(args.output, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(args.png_output, dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    main()
