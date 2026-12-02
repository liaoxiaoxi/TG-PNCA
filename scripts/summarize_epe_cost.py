#!/usr/bin/env python3
from __future__ import annotations

import argparse
import numpy as np

from common import REPO
from tgfpnca.utils import load_json, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize offline EPE wall-clock cost stored in EPE records.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="epe_cost.json")
    args = parser.parse_args()
    records = load_json(args.input)
    seconds = np.asarray([float(x.get("wall_time_seconds", 0.0)) for x in records])
    result = {"num_training_pairs": len(records), "total_gpu_hours": float(seconds.sum() / 3600.0),
              "mean_seconds_per_pair": float(seconds.mean()) if len(seconds) else 0.0,
              "programs_per_pair": int(records[0]["search"]["iterations"] * records[0]["search"]["candidates_per_iteration"]) if records else 0}
    save_json(result, args.output); print(result)


if __name__ == "__main__":
    main()
