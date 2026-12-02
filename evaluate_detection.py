#!/usr/bin/env python3
# =====================================================================
# FULL ROOT-LEVEL EXECUTABLE
# This file contains its own complete command-line implementation.
# Reusable model/search/reward components remain in the tgfpnca package.
# =====================================================================
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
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
from tgfpnca.data import IRVISPairDataset
from tgfpnca.evaluators import YOLOEvaluator, build_detection_evaluator
from tgfpnca.metrics import detection_map
from tgfpnca.utils import save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fused images with a frozen detector using mAP@0.5:0.95.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--fused_dir", required=True)
    parser.add_argument("--weight", default=None)
    parser.add_argument("--detector_spec", default=None)
    parser.add_argument("--split_file", default=None)
    parser.add_argument("--split_name", default=None)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--label_format", default="yolo_norm")
    parser.add_argument("--conf", type=float, default=0.001,
                        help="Use a low confidence threshold for AP computation; EPE itself uses 0.25.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--output", default="detection_metrics.json")
    args = parser.parse_args()

    dataset = IRVISPairDataset(args.data_root, resize=args.resize, task="detection",
                               split_file=args.split_file, split_name=args.split_name,
                               label_format=args.label_format)
    evaluator = (build_detection_evaluator(__import__("json").loads(Path(args.detector_spec).read_text()), conf=args.conf, device=args.device, imgsz=args.imgsz)
                 if args.detector_spec else YOLOEvaluator(args.weight, conf=args.conf, device=args.device, imgsz=args.imgsz))
    predictions, targets = [], []
    for sample in tqdm(dataset, desc="Detection evaluation"):
        image = cv2.imread(str(Path(args.fused_dir) / f"{sample['stem']}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Missing fused image: {sample['stem']}.png")
        predictions.append(evaluator.predict(image))
        targets.append(sample["target"])
    result = detection_map(predictions, targets)
    save_json(result, args.output)
    print(result)


if __name__ == "__main__":
    main()
