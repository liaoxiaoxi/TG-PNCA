#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from tqdm import tqdm

from common import REPO
from tgfpnca.data import IRVISPairDataset
from tgfpnca.evaluators import MMSegEvaluator
from tgfpnca.metrics import segmentation_miou
from tgfpnca.utils import save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fused images with a frozen segmentation network.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--fused_dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_classes", type=int, required=True)
    parser.add_argument("--split_file", default=None)
    parser.add_argument("--split_name", default=None)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ignore_index", type=int, default=255)
    parser.add_argument("--output", default="segmentation_metrics.json")
    args = parser.parse_args()

    dataset = IRVISPairDataset(args.data_root, resize=args.resize, task="segmentation",
                               split_file=args.split_file, split_name=args.split_name,
                               mask_ignore_index=args.ignore_index)
    evaluator = MMSegEvaluator(args.config, args.checkpoint, args.device)
    predictions, targets = [], []
    for sample in tqdm(dataset, desc="Segmentation evaluation"):
        image = cv2.imread(str(Path(args.fused_dir) / f"{sample['stem']}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Missing fused image: {sample['stem']}.png")
        predictions.append(evaluator.predict(image))
        targets.append(sample["target"].numpy())
    result = segmentation_miou(predictions, targets, args.num_classes, args.ignore_index)
    save_json(result, args.output)
    print(result)


if __name__ == "__main__":
    main()
