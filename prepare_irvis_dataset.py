#!/usr/bin/env python3
"""Convert paired IR/VIS data to the directory layout used by TGF-PNCA.

Expected output layout
----------------------

    output_root/
      ir/<stem>.<ext>
      vis/<stem>.<ext>
      labels/<stem>.txt   # detection only, YOLO normalized format
      masks/<stem>.png    # segmentation only, class-ID mask
      dataset_manifest.json

The script pairs IR and VIS files by filename stem, copies or symlinks the
images, converts common detection-label formats to normalized YOLO labels, and
optionally converts RGB segmentation masks to contiguous class IDs using a
palette JSON. It is intentionally dataset-agnostic so that the public datasets
used in the paper can be normalized without modifying the training code.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def scan_by_stem(folder: Path, allowed_exts: set[str]) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Directory not found: {folder}")
    result: dict[str, Path] = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in allowed_exts:
            if path.stem in result:
                raise RuntimeError(
                    f"Duplicate stem {path.stem!r} in {folder}: "
                    f"{result[path.stem]} and {path}"
                )
            result[path.stem] = path
    return result


def load_requested_stems(split_file: str | None, split_name: str | None) -> set[str] | None:
    if not split_file:
        return None
    obj = json.loads(Path(split_file).read_text(encoding="utf-8"))
    if isinstance(obj, list):
        values = obj
    elif isinstance(obj, dict):
        if not split_name:
            raise ValueError("--split_name is required when --split_file contains a dictionary.")
        if split_name not in obj:
            raise KeyError(f"Split {split_name!r} is absent from {split_file}.")
        values = obj[split_name]
    else:
        raise TypeError("Split JSON must be a list or a dictionary of lists.")
    return {str(value) for value in values}


def transfer(src: Path, dst: Path, mode: str, overwrite: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            raise FileExistsError(f"Destination already exists: {dst}")
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def read_image_size(path: Path) -> tuple[int, int]:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return int(image.shape[0]), int(image.shape[1])


def find_annotation(folder: Path, stem: str, extensions: Iterable[str]) -> Path:
    matches: list[Path] = []
    for extension in extensions:
        path = folder / f"{stem}{extension}"
        if path.is_file():
            matches.append(path)
    if not matches:
        # Also support annotations stored in nested directories.
        for path in folder.rglob(f"{stem}.*"):
            if path.is_file() and path.suffix.lower() in set(extensions):
                matches.append(path)
    if not matches:
        raise FileNotFoundError(f"Annotation for stem {stem!r} was not found in {folder}.")
    if len(matches) > 1:
        raise RuntimeError(f"Multiple annotations found for {stem!r}: {matches}")
    return matches[0]


def convert_detection_label(
    src: Path,
    dst: Path,
    label_format: str,
    image_width: int,
    image_height: int,
    overwrite: bool,
) -> int:
    if dst.exists() and not overwrite:
        raise FileExistsError(f"Destination already exists: {dst}")
    rows: list[str] = []
    for line_number, raw in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 5:
            raise ValueError(f"{src}:{line_number}: expected at least five fields.")
        class_id = int(float(parts[0]))
        a, b, c, d = map(float, parts[1:5])

        if label_format == "yolo_norm":
            cx, cy, box_width, box_height = a, b, c, d
        elif label_format == "xyxy_pixel":
            x1, y1, x2, y2 = a, b, c, d
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1
            cx = ((x1 + x2) / 2.0) / image_width
            cy = ((y1 + y2) / 2.0) / image_height
            box_width = (x2 - x1) / image_width
            box_height = (y2 - y1) / image_height
        elif label_format == "cxcywh_pixel":
            cx = a / image_width
            cy = b / image_height
            box_width = c / image_width
            box_height = d / image_height
        else:
            raise ValueError(f"Unsupported detection label format: {label_format}")

        cx = float(np.clip(cx, 0.0, 1.0))
        cy = float(np.clip(cy, 0.0, 1.0))
        box_width = float(np.clip(box_width, 0.0, 1.0))
        box_height = float(np.clip(box_height, 0.0, 1.0))
        if box_width <= 0.0 or box_height <= 0.0:
            continue
        rows.append(
            f"{class_id:d} {cx:.8f} {cy:.8f} {box_width:.8f} {box_height:.8f}"
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    return len(rows)


def convert_segmentation_mask(
    src: Path,
    dst: Path,
    palette_json: str | None,
    overwrite: bool,
) -> tuple[int, list[int]]:
    if dst.exists() and not overwrite:
        raise FileExistsError(f"Destination already exists: {dst}")
    mask = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise RuntimeError(f"Failed to read mask: {src}")

    if mask.ndim == 2:
        output = mask
    else:
        if not palette_json:
            raise ValueError(
                f"RGB mask {src} requires --mask_palette_json for deterministic conversion."
            )
        spec = json.loads(Path(palette_json).read_text(encoding="utf-8"))
        palette = np.asarray(spec["palette"], dtype=np.uint8)
        ignore_index = int(spec.get("ignore_index", 255))
        rgb = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
        output = np.full(rgb.shape[:2], ignore_index, dtype=np.uint8)
        for class_id, color in enumerate(palette):
            output[np.all(rgb == color[None, None, :], axis=2)] = class_id

    dst.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dst), output):
        raise RuntimeError(f"Failed to write mask: {dst}")
    unique_ids = [int(value) for value in np.unique(output)]
    return int(output.size), unique_ids


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize a public paired IR/VIS dataset for the TGF-PNCA code."
    )
    parser.add_argument("--ir_dir", required=True, help="Directory containing infrared images.")
    parser.add_argument("--vis_dir", required=True, help="Directory containing visible images.")
    parser.add_argument("--output_root", required=True)
    parser.add_argument(
        "--task", choices=["fusion", "detection", "segmentation"], default="fusion"
    )
    parser.add_argument("--labels_dir", default=None, help="Required for detection.")
    parser.add_argument("--masks_dir", default=None, help="Required for segmentation.")
    parser.add_argument(
        "--label_format",
        choices=["yolo_norm", "xyxy_pixel", "cxcywh_pixel"],
        default="yolo_norm",
        help="Input detection-label format. Output labels are always normalized YOLO format.",
    )
    parser.add_argument(
        "--mask_palette_json",
        default=None,
        help="Palette JSON for RGB-to-class-ID mask conversion.",
    )
    parser.add_argument("--split_file", default=None)
    parser.add_argument("--split_name", default=None)
    parser.add_argument("--mode", choices=["copy", "symlink"], default="copy")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--allow_size_mismatch",
        action="store_true",
        help="Permit paired IR/VIS images with different native dimensions.",
    )
    args = parser.parse_args()

    ir_dir = Path(args.ir_dir)
    vis_dir = Path(args.vis_dir)
    output_root = Path(args.output_root)

    if args.task == "detection" and not args.labels_dir:
        raise ValueError("--labels_dir is required for detection.")
    if args.task == "segmentation" and not args.masks_dir:
        raise ValueError("--masks_dir is required for segmentation.")

    ir_images = scan_by_stem(ir_dir, IMAGE_EXTS)
    vis_images = scan_by_stem(vis_dir, IMAGE_EXTS)
    paired = sorted(set(ir_images) & set(vis_images))
    requested = load_requested_stems(args.split_file, args.split_name)
    if requested is not None:
        missing = sorted(requested - set(paired))
        if missing:
            preview = ", ".join(missing[:10])
            raise RuntimeError(
                f"{len(missing)} requested stems are not paired; examples: {preview}"
            )
        paired = [stem for stem in paired if stem in requested]
    if not paired:
        raise RuntimeError("No paired IR/VIS samples were found.")

    total_boxes = 0
    mask_ids: set[int] = set()
    size_mismatches: list[str] = []

    for stem in paired:
        ir_path = ir_images[stem]
        vis_path = vis_images[stem]
        ir_h, ir_w = read_image_size(ir_path)
        vis_h, vis_w = read_image_size(vis_path)
        if (ir_h, ir_w) != (vis_h, vis_w):
            size_mismatches.append(stem)
            if not args.allow_size_mismatch:
                raise ValueError(
                    f"IR/VIS size mismatch for {stem}: IR={(ir_h, ir_w)}, "
                    f"VIS={(vis_h, vis_w)}. Use --allow_size_mismatch only if intentional."
                )

        transfer(
            ir_path,
            output_root / "ir" / f"{stem}{ir_path.suffix.lower()}",
            args.mode,
            args.overwrite,
        )
        transfer(
            vis_path,
            output_root / "vis" / f"{stem}{vis_path.suffix.lower()}",
            args.mode,
            args.overwrite,
        )

        if args.task == "detection":
            label_path = find_annotation(Path(args.labels_dir), stem, [".txt"])
            total_boxes += convert_detection_label(
                label_path,
                output_root / "labels" / f"{stem}.txt",
                args.label_format,
                vis_w,
                vis_h,
                args.overwrite,
            )
        elif args.task == "segmentation":
            mask_path = find_annotation(
                Path(args.masks_dir), stem, [".png", ".bmp", ".tif", ".tiff"]
            )
            _, unique_ids = convert_segmentation_mask(
                mask_path,
                output_root / "masks" / f"{stem}.png",
                args.mask_palette_json,
                args.overwrite,
            )
            mask_ids.update(unique_ids)

    manifest = {
        "task": args.task,
        "sample_count": len(paired),
        "stems": paired,
        "source": {
            "ir_dir": str(ir_dir.resolve()),
            "vis_dir": str(vis_dir.resolve()),
            "labels_dir": str(Path(args.labels_dir).resolve()) if args.labels_dir else None,
            "masks_dir": str(Path(args.masks_dir).resolve()) if args.masks_dir else None,
        },
        "output_root": str(output_root.resolve()),
        "transfer_mode": args.mode,
        "input_label_format": args.label_format if args.task == "detection" else None,
        "output_label_format": "yolo_norm" if args.task == "detection" else None,
        "total_detection_boxes": total_boxes if args.task == "detection" else None,
        "segmentation_class_ids": sorted(mask_ids) if args.task == "segmentation" else None,
        "size_mismatch_count": len(size_mismatches),
        "size_mismatch_stems": size_mismatches,
        "split_file": str(Path(args.split_file).resolve()) if args.split_file else None,
        "split_name": args.split_name,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        f"Prepared {len(paired)} paired samples at {output_root}. "
        f"Task={args.task}."
    )


if __name__ == "__main__":
    main()
