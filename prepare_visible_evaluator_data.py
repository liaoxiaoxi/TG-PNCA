#!/usr/bin/env python3
"""Prepare visible-only detection/segmentation data for frozen evaluators.

Paper mapping: Experiments / Setup / Downstream-network protocol.
The script applies the stored development split, copies or symlinks visible
images and annotations, writes YOLO data.yaml files, and optionally converts
RGB segmentation masks to contiguous class IDs using a palette JSON.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def transfer(src: Path, dst: Path, mode: str) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def remap_mask(src: Path, dst: Path, palette_json: str | None) -> None:
    mask = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not palette_json:
        if mask.ndim == 3:
            raise ValueError("RGB masks require --mask_palette_json for deterministic class-ID conversion.")
        cv2.imwrite(str(dst), mask)
        return
    spec = json.loads(Path(palette_json).read_text(encoding="utf-8"))
    palette = np.asarray(spec["palette"], dtype=np.uint8)
    ignore_index = int(spec.get("ignore_index", 255))
    if mask.ndim == 2:
        cv2.imwrite(str(dst), mask)
        return
    rgb = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
    out = np.full(rgb.shape[:2], ignore_index, dtype=np.uint8)
    for class_id, color in enumerate(palette):
        out[np.all(rgb == color[None, None, :], axis=2)] = class_id
    cv2.imwrite(str(dst), out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare visible-only data for downstream evaluators.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--split_file", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--task", choices=["detection", "segmentation"], required=True)
    parser.add_argument("--train_split", default="development_train")
    parser.add_argument("--val_split", default="development_val")
    parser.add_argument("--mode", choices=["copy", "symlink"], default="copy")
    parser.add_argument("--num_classes", type=int, default=None)
    parser.add_argument("--class_names", nargs="*", default=None)
    parser.add_argument("--mask_palette_json", default=None)
    args = parser.parse_args()

    root = Path(args.data_root)
    output = Path(args.output_root)
    splits = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    for source_name, destination_name in ((args.train_split, "train"), (args.val_split, "val")):
        if source_name not in splits:
            raise KeyError(f"Split {source_name!r} is absent from {args.split_file}.")
        for stem in splits[source_name]:
            candidates = [p for p in (root / "vis").glob(f"{stem}.*") if p.is_file()]
            if not candidates:
                raise FileNotFoundError(f"Visible image missing for {stem}")
            image = sorted(candidates)[0]
            if args.task == "detection":
                transfer(image, output / "images" / destination_name / image.name, args.mode)
                transfer(root / "labels" / f"{stem}.txt", output / "labels" / destination_name / f"{stem}.txt", args.mode)
            else:
                transfer(image, output / "img_dir" / destination_name / image.name, args.mode)
                remap_mask(root / "masks" / f"{stem}.png", output / "ann_dir" / destination_name / f"{stem}.png", args.mask_palette_json)

    if args.task == "detection":
        names = args.class_names or [str(i) for i in range(args.num_classes or 1)]
        yaml_text = f"path: {output.resolve()}\ntrain: images/train\nval: images/val\nnames: {names!r}\n"
        (output / "data.yaml").write_text(yaml_text, encoding="utf-8")


if __name__ == "__main__":
    main()
