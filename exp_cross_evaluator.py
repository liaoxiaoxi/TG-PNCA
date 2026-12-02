#!/usr/bin/env python3
# Paper-aligned entry point: Cross-evaluator generalization analysis.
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
from tgfpnca.evaluators import MMSegEvaluator, YOLOEvaluator, build_detection_evaluator
from tgfpnca.metrics import detection_map, segmentation_miou
from tgfpnca.utils import load_json, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base/single/ensemble fused outputs with an alternative frozen evaluator.")
    parser.add_argument("--variants", required=True,
                        help="JSON mapping variant names to fused-image directories.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--task", choices=["detection", "segmentation"], required=True)
    parser.add_argument("--split_file", default=None)
    parser.add_argument("--split_name", default=None)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--label_format", default="yolo_norm")
    parser.add_argument("--detector_weight", default=None)
    parser.add_argument("--detector_spec", default=None)
    parser.add_argument("--seg_config", default=None)
    parser.add_argument("--seg_checkpoint", default=None)
    parser.add_argument("--num_classes", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--ignore_index", type=int, default=255)
    parser.add_argument("--output", default="cross_evaluator.json")
    args = parser.parse_args()

    variants = load_json(args.variants)
    dataset = IRVISPairDataset(args.data_root, resize=args.resize, task=args.task,
                               split_file=args.split_file, split_name=args.split_name,
                               label_format=args.label_format, mask_ignore_index=args.ignore_index)
    if args.task == "detection":
        evaluator = (build_detection_evaluator(load_json(args.detector_spec), conf=0.001, device=args.device)
                     if args.detector_spec else YOLOEvaluator(args.detector_weight, conf=0.001, device=args.device))
    else:
        evaluator = MMSegEvaluator(args.seg_config, args.seg_checkpoint, args.device or "cuda:0")
        if args.num_classes is None:
            raise ValueError("--num_classes is required for segmentation.")

    result = {}
    for name, folder in variants.items():
        predictions, targets = [], []
        for sample in tqdm(dataset, desc=f"Cross evaluator: {name}"):
            image = cv2.imread(str(Path(folder) / f"{sample['stem']}.png"), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(f"Missing fused image for {name}: {sample['stem']}.png")
            predictions.append(evaluator.predict(image))
            target = sample["target"]
            targets.append(target.numpy() if hasattr(target, "numpy") else target)
        if args.task == "detection":
            result[name] = detection_map(predictions, targets)
        else:
            result[name] = segmentation_miou(predictions, targets, args.num_classes, args.ignore_index)
    save_json(result, args.output)
    print(result)


if __name__ == "__main__":
    main()
