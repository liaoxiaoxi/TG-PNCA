#!/usr/bin/env python3
"""Visualize representative image-conditioned programs predicted by PPL."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO = Path(__file__).resolve().parent
if REPO.name == "scripts":
    REPO = REPO.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tgfpnca.data import IRVISPairDataset
from tgfpnca.policy import ProgramPolicyNet
from tgfpnca.utils import load_weights, resolve_device

mpl.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _select_indices(dataset: IRVISPairDataset, stems: list[str] | None, count: int) -> list[int]:
    if stems:
        missing = [stem for stem in stems if stem not in dataset.names]
        if missing:
            raise ValueError(f"Representative stems not found: {missing}")
        return [dataset.names.index(stem) for stem in stems]
    if len(dataset) < count:
        raise ValueError(f"Dataset contains only {len(dataset)} samples; requested {count}.")
    # Deterministic, evenly spread default examples. For the submitted figure,
    # pass the exact representative stems used in the manuscript.
    return np.linspace(0, len(dataset) - 1, count, dtype=int).tolist()


def _collect(
    data_root: str,
    checkpoint: str,
    stems: list[str] | None,
    count: int,
    resize: int,
    device: torch.device,
    T: int,
    K: int,
    base_channels: int,
) -> list[dict]:
    dataset = IRVISPairDataset(data_root, resize=resize, task="fusion")
    model = ProgramPolicyNet(T, K, base_channels).to(device).eval()
    load_weights(model, checkpoint, device, strict=True)
    records = []
    with torch.inference_mode():
        for index in _select_indices(dataset, stems, count):
            item = dataset[index]
            ir = item["ir"].unsqueeze(0).to(device)
            vis = item["vis"].unsqueeze(0).to(device)
            program = model.decode(ir, vis).squeeze(0).cpu().numpy()
            records.append({
                "stem": item["stem"],
                "ir": item["ir"].squeeze(0).numpy(),
                "vis": item["vis"].squeeze(0).numpy(),
                "program": program,
            })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot representative PPL-predicted action programs.")
    parser.add_argument("--det_data_root", required=True)
    parser.add_argument("--det_ppl_checkpoint", required=True)
    parser.add_argument("--det_stems", nargs="*", default=None)
    parser.add_argument("--seg_data_root", required=True)
    parser.add_argument("--seg_ppl_checkpoint", required=True)
    parser.add_argument("--seg_stems", nargs="*", default=None)
    parser.add_argument("--samples_per_task", type=int, default=3)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--T", type=int, default=8)
    parser.add_argument("--K", type=int, default=6)
    parser.add_argument("--base_channels", type=int, default=48)
    parser.add_argument("--output", default="image_conditioned_programs.pdf")
    parser.add_argument("--png_output", default="image_conditioned_programs.png")
    args = parser.parse_args()

    device = resolve_device(args.device)
    det = _collect(args.det_data_root, args.det_ppl_checkpoint, args.det_stems,
                   args.samples_per_task, args.resize, device, args.T, args.K, args.base_channels)
    seg = _collect(args.seg_data_root, args.seg_ppl_checkpoint, args.seg_stems,
                   args.samples_per_task, args.resize, device, args.T, args.K, args.base_channels)
    tasks = [("LLVIP det.", det), ("FMB seg.", seg)]

    rows = sum(len(records) for _, records in tasks)
    fig = plt.figure(figsize=(7.0, 0.72 * rows + 0.55))
    grid = fig.add_gridspec(rows, args.T + 2, width_ratios=[1.25, 1.25] + [0.72] * args.T,
                            wspace=0.03, hspace=0.06)
    cmap = plt.get_cmap("tab10", args.K)

    row = 0
    for task_name, records in tasks:
        for local_index, record in enumerate(records):
            ax_ir = fig.add_subplot(grid[row, 0])
            ax_vis = fig.add_subplot(grid[row, 1])
            ax_ir.imshow(record["ir"], cmap="gray", vmin=0, vmax=1)
            ax_vis.imshow(record["vis"], cmap="gray", vmin=0, vmax=1)
            ax_ir.axis("off")
            ax_vis.axis("off")
            if row == 0:
                ax_ir.set_title("IR", pad=2)
                ax_vis.set_title("VIS", pad=2)
            ax_ir.text(-0.08, 0.5, task_name if local_index == len(records)//2 else "",
                       transform=ax_ir.transAxes, rotation=90, ha="right", va="center", fontsize=9)

            for t, action in enumerate(record["program"]):
                ax = fig.add_subplot(grid[row, t + 2])
                ax.imshow(np.full((1, 1), int(action)), cmap=cmap, vmin=-0.5, vmax=args.K - 0.5,
                          interpolation="nearest")
                ax.text(0, 0, f"A{int(action)}", ha="center", va="center", fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(rf"$t_{{{t}}}$", pad=2)
            row += 1

    fig.savefig(args.output, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(args.png_output, dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    main()
