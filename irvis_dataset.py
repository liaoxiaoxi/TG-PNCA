"""Complete IR--VIS dataset implementation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _scan_images(folder: Path) -> Dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Image directory not found: {folder}")
    out: Dict[str, Path] = {}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            out[p.stem] = p
    return out


def _read_split(path: Optional[str], split_name: Optional[str]) -> Optional[set[str]]:
    if not path:
        return None
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(obj, list):
        names = obj
    elif isinstance(obj, dict):
        if not split_name:
            raise ValueError("--split_name is required when the split JSON is a dictionary.")
        if split_name not in obj:
            raise KeyError(f"Split '{split_name}' is absent from {path}.")
        names = obj[split_name]
    else:
        raise TypeError("Split JSON must be a list or a dictionary of lists.")
    return {str(x) for x in names}


def _resize_gray(path: Path, size: Tuple[int, int]) -> tuple[torch.Tensor, tuple[int, int]]:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Failed to read image: {path}")
    h0, w0 = image.shape
    h, w = size
    interpolation = cv2.INTER_AREA if h <= h0 and w <= w0 else cv2.INTER_CUBIC
    image = cv2.resize(image, (w, h), interpolation=interpolation)
    tensor = torch.from_numpy(image.astype(np.float32) / 255.0).unsqueeze(0)
    return tensor, (h0, w0)


def _clamp_box(box: Sequence[float], w: int, h: int) -> list[float]:
    x1, y1, x2, y2 = map(float, box)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    x1 = min(max(x1, 0.0), max(0.0, w - 1.0))
    x2 = min(max(x2, 0.0), max(0.0, w - 1.0))
    y1 = min(max(y1, 0.0), max(0.0, h - 1.0))
    y2 = min(max(y2, 0.0), max(0.0, h - 1.0))
    return [x1, y1, x2, y2]


def read_yolo_boxes(
    label_path: Path,
    resized_size: Tuple[int, int],
    original_size: Tuple[int, int],
    label_format: str = "yolo_norm",
) -> list[list[float]]:
    """Return boxes as [class, x1, y1, x2, y2] in resized pixels."""
    if not label_path.exists():
        raise FileNotFoundError(f"Detection label not found: {label_path}")
    h, w = resized_size
    h0, w0 = original_size
    boxes: list[list[float]] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        a, b, c, d = map(float, parts[1:5])
        if label_format == "yolo_norm":
            cx, cy, bw, bh = a * w, b * h, c * w, d * h
            xyxy = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
        elif label_format == "xyxy_pixel":
            xyxy = [a * w / w0, b * h / h0, c * w / w0, d * h / h0]
        elif label_format == "cxcywh_pixel":
            x1, y1, x2, y2 = a - c / 2, b - d / 2, a + c / 2, b + d / 2
            xyxy = [x1 * w / w0, y1 * h / h0, x2 * w / w0, y2 * h / h0]
        else:
            raise ValueError(f"Unsupported label format: {label_format}")
        x1, y1, x2, y2 = _clamp_box(xyxy, w, h)
        if x2 - x1 >= 1.0 and y2 - y1 >= 1.0:
            boxes.append([cls, x1, y1, x2, y2])
    return boxes


class IRVISPairDataset(Dataset):
    """
    Expected layout::

        root/
          ir/<stem>.*
          vis/<stem>.*
          labels/<stem>.txt   # detection, optional
          masks/<stem>.png    # segmentation, optional

    IR and VIS are converted to one normalized grayscale channel, matching the
    one-channel formulation used in the paper.
    """

    def __init__(
        self,
        root: str,
        resize: int | Tuple[int, int] = 256,
        task: str = "fusion",
        split_file: Optional[str] = None,
        split_name: Optional[str] = None,
        label_format: str = "yolo_norm",
        mask_ignore_index: int = 255,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        if isinstance(resize, int):
            resize = (resize, resize)
        self.resize = (int(resize[0]), int(resize[1]))
        self.task = task.lower()
        self.label_format = label_format
        self.mask_ignore_index = int(mask_ignore_index)

        self.ir = _scan_images(self.root / "ir")
        self.vis = _scan_images(self.root / "vis")
        names = sorted(set(self.ir) & set(self.vis))
        requested = _read_split(split_file, split_name)
        if requested is not None:
            names = [x for x in names if x in requested]
        if not names:
            raise RuntimeError(f"No paired samples found in {self.root}.")
        self.names = names

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> dict:
        stem = self.names[index]
        ir, original_size = _resize_gray(self.ir[stem], self.resize)
        vis, _ = _resize_gray(self.vis[stem], self.resize)
        item = {"stem": stem, "ir": ir, "vis": vis}

        if self.task in {"det", "detection"}:
            item["target"] = read_yolo_boxes(
                self.root / "labels" / f"{stem}.txt",
                resized_size=self.resize,
                original_size=original_size,
                label_format=self.label_format,
            )
        elif self.task in {"seg", "segmentation"}:
            mask_path = self.root / "masks" / f"{stem}.png"
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if mask is None:
                raise FileNotFoundError(f"Segmentation mask not found: {mask_path}")
            if mask.ndim == 3:
                mask = mask[:, :, 0]
            h, w = self.resize
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            item["target"] = torch.from_numpy(mask.astype(np.int64))
        return item


def collate_pairs(batch: list[dict]) -> dict:
    out = {
        "stems": [x["stem"] for x in batch],
        "ir": torch.stack([x["ir"] for x in batch]),
        "vis": torch.stack([x["vis"] for x in batch]),
    }
    if "target" in batch[0]:
        if torch.is_tensor(batch[0]["target"]):
            out["targets"] = torch.stack([x["target"] for x in batch])
        else:
            out["targets"] = [x["target"] for x in batch]
    return out


class IRVISYoloDataset(IRVISPairDataset):
    """Backward-compatible dataset name."""

    def __init__(self, root, resize=(256, 256), require_labels=True,
                 label_format="yolo_norm", **kwargs):
        task = "detection" if require_labels else "fusion"
        super().__init__(root, resize=resize, task=task,
                         label_format=label_format, **kwargs)
        self.stems = self.names

    def __getitem__(self, index):
        item = super().__getitem__(index)
        if "target" in item:
            item["labels"] = item["target"]
        return item
