#!/usr/bin/env python3
# =====================================================================
# FULL ROOT-LEVEL EXECUTABLE
# This file contains its own complete command-line implementation.
# Reusable model/search/reward components remain in the tgfpnca package.
# =====================================================================
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the deterministic 90/10 development split used by the paper.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--val_fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    ir_dir = Path(args.data_root) / "ir"
    vis_dir = Path(args.data_root) / "vis"
    ir = {p.stem for p in ir_dir.iterdir() if p.is_file()}
    vis = {p.stem for p in vis_dir.iterdir() if p.is_file()}
    names = np.asarray(sorted(ir & vis))
    if names.size == 0:
        raise RuntimeError("No paired IR/VIS images found.")
    rng = np.random.default_rng(args.seed)
    shuffled = names[rng.permutation(len(names))]
    n_val = max(1, int(round(len(names) * args.val_fraction)))
    obj = {
        "development_train": sorted(shuffled[n_val:].tolist()),
        "development_val": sorted(shuffled[:n_val].tolist()),
        "full_train": sorted(names.tolist()),
        "seed": args.seed,
        "val_fraction": args.val_fraction,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print(f"Saved {len(obj['development_train'])}/{len(obj['development_val'])} train/val samples to {args.output}")


if __name__ == "__main__":
    main()
