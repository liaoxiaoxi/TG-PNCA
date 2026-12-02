#!/usr/bin/env python3
# =====================================================================
# FULL ROOT-LEVEL EXECUTABLE
# This file contains its own complete command-line implementation.
# Reusable model/search/reward components remain in the tgfpnca package.
# =====================================================================
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# ---------------------------------------------------------------------
# Standalone repository bootstrap.
# This file contains its own command-line logic.
# ---------------------------------------------------------------------
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from tgfpnca.data import IRVISPairDataset, collate_pairs
from tgfpnca.policy import ProgramPolicyNet
from tgfpnca.utils import load_weights, resolve_device, save_json, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute UPR, MNHD, and DPR for PPL-predicted programs.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--ppl_checkpoint", required=True)
    parser.add_argument("--T", type=int, default=8)
    parser.add_argument("--K", type=int, default=6)
    parser.add_argument("--base_channels", type=int, default=48)
    parser.add_argument("--split_file", default=None)
    parser.add_argument("--split_name", default=None)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", default="program_diversity.json")
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    dataset = IRVISPairDataset(args.data_root, resize=args.resize, task="fusion",
                               split_file=args.split_file, split_name=args.split_name)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_pairs)
    model = ProgramPolicyNet(args.T, args.K, args.base_channels).to(device).eval()
    load_weights(model, args.ppl_checkpoint, device, strict=True)
    programs = []
    with torch.inference_mode():
        for batch in tqdm(loader, desc="Program diversity"):
            pred = model.decode(batch["ir"].to(device), batch["vis"].to(device)).cpu().numpy()
            programs.extend([tuple(map(int, x)) for x in pred])
    n = len(programs)
    counts = Counter(programs)
    upr = len(counts) / max(1, n)
    dpr = max(counts.values()) / max(1, n)
    if n < 2:
        mnhd = 0.0
    else:
        arr = np.asarray(programs, dtype=np.int64)
        total, pairs = 0.0, 0
        for i in range(n):
            distances = np.mean(arr[i + 1:] != arr[i], axis=1)
            total += float(distances.sum())
            pairs += len(distances)
        mnhd = total / max(1, pairs)
    result = {"N": n, "T": args.T, "UPR": upr, "MNHD": mnhd, "DPR": dpr,
              "dominant_program": list(counts.most_common(1)[0][0]),
              "dominant_count": counts.most_common(1)[0][1]}
    save_json(result, args.output)
    print(result)


if __name__ == "__main__":
    main()
