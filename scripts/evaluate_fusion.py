#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from common import REPO
from tgfpnca.data import IRVISPairDataset
from tgfpnca.metrics import fusion_metrics
from tgfpnca.utils import save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute EN, SD, SF, MI, Qabf, and SSIM for fused images.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--fused_dir", required=True)
    parser.add_argument("--split_file", default=None)
    parser.add_argument("--split_name", default=None)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--output", default="fusion_metrics.json")
    args = parser.parse_args()

    dataset = IRVISPairDataset(args.data_root, resize=args.resize, task="fusion",
                               split_file=args.split_file, split_name=args.split_name)
    rows = []
    for sample in tqdm(dataset, desc="Fusion metrics"):
        fused = cv2.imread(str(Path(args.fused_dir) / f"{sample['stem']}.png"), cv2.IMREAD_GRAYSCALE)
        if fused is None:
            raise FileNotFoundError(f"Missing fused image: {sample['stem']}.png")
        ir = np.rint(sample["ir"].squeeze().numpy() * 255).astype(np.uint8)
        vis = np.rint(sample["vis"].squeeze().numpy() * 255).astype(np.uint8)
        row = {"stem": sample["stem"], **fusion_metrics(ir, vis, fused)}
        rows.append(row)
    keys = ["EN", "SD", "SF", "MI", "Qabf", "SSIM"]
    result = {"mean": {k: float(np.mean([x[k] for x in rows])) for k in keys}, "per_image": rows}
    save_json(result, args.output)
    print(result["mean"])


if __name__ == "__main__":
    main()
