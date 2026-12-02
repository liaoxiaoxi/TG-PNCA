from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import cv2
import numpy as np


@dataclass
class DetectionPrediction:
    cls: int
    conf: float
    box: list[float]


class YOLOEvaluator:
    """Frozen Ultralytics YOLO evaluator used by EPE and downstream testing."""

    def __init__(
        self,
        weight: str,
        conf: float = 0.25,
        device: Optional[str] = None,
        imgsz: Optional[int] = None,
        max_det: int = 300,
        model_family: str = "yolo",
    ) -> None:
        try:
            from ultralytics import YOLO, RTDETR
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install ultralytics to use YOLO/RT-DETR evaluators.") from exc
        self.model = RTDETR(weight) if str(model_family).lower() == "rtdetr" else YOLO(weight)
        self.conf = float(conf)
        self.device = device
        self.imgsz = imgsz
        self.max_det = int(max_det)

    @staticmethod
    def _bgr(image: np.ndarray) -> np.ndarray:
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            if arr.max(initial=0) <= 1.5:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
        return np.ascontiguousarray(arr)

    def _kwargs(self) -> dict:
        kwargs: dict[str, Any] = {"conf": self.conf, "verbose": False, "max_det": self.max_det}
        if self.device is not None:
            kwargs["device"] = self.device
        if self.imgsz is not None:
            kwargs["imgsz"] = int(self.imgsz)
        return kwargs

    @staticmethod
    def _parse(result) -> list[dict]:
        if result.boxes is None or len(result.boxes) == 0:
            return []
        rows = result.boxes.data.detach().cpu().numpy()
        return [
            {"box": [float(v) for v in row[:4]], "conf": float(row[4]), "cls": int(row[5])}
            for row in rows
        ]

    def predict(self, image: np.ndarray) -> list[dict]:
        return self._parse(self.model.predict(self._bgr(image), **self._kwargs())[0])

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[list[dict]]:
        if not images:
            return []
        results = self.model.predict([self._bgr(x) for x in images], **self._kwargs())
        return [self._parse(x) for x in results]


class MMSegEvaluator:
    """
    Generic frozen MMSegmentation evaluator.

    It supports SegFormer, DeepLabV3+, and Mask2Former by changing the MMSeg
    config and checkpoint supplied on the command line.
    """

    def __init__(self, config: str, checkpoint: str, device: str = "cuda:0") -> None:
        try:
            from mmseg.apis import init_model
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install mmengine, mmcv and mmsegmentation to use segmentation evaluators.") from exc
        self._inference = __import__("mmseg.apis", fromlist=["inference_model"]).inference_model
        self.model = init_model(config, checkpoint, device=device)

    @staticmethod
    def _bgr(image: np.ndarray) -> np.ndarray:
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            if arr.max(initial=0) <= 1.5:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        return np.ascontiguousarray(arr)

    def predict(self, image: np.ndarray) -> np.ndarray:
        result = self._inference(self.model, self._bgr(image))
        pred = result.pred_sem_seg.data.squeeze(0).detach().cpu().numpy()
        return pred.astype(np.int64)

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[np.ndarray]:
        # MMSeg's public inference API is stable for single images across versions.
        return [self.predict(x) for x in images]


class YOLOv5Evaluator:
    """Official YOLOv5 evaluator loaded from a local YOLOv5 repository."""

    def __init__(
        self,
        repo: str,
        weight: str,
        conf: float = 0.25,
        device: Optional[str] = None,
        imgsz: Optional[int] = None,
        max_det: int = 300,
    ) -> None:
        import torch
        self.model = torch.hub.load(repo, "custom", path=weight, source="local", force_reload=False)
        self.model.conf = float(conf)
        self.model.max_det = int(max_det)
        if device is not None:
            self.model.to(device)
        self.imgsz = int(imgsz) if imgsz is not None else 640

    @staticmethod
    def _rgb(image: np.ndarray) -> np.ndarray:
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            if arr.max(initial=0) <= 1.5:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        return np.ascontiguousarray(arr)

    @staticmethod
    def _parse(rows) -> list[dict]:
        values = rows.detach().cpu().numpy() if hasattr(rows, "detach") else np.asarray(rows)
        return [
            {"box": [float(v) for v in row[:4]], "conf": float(row[4]), "cls": int(row[5])}
            for row in values
        ]

    def predict(self, image: np.ndarray) -> list[dict]:
        result = self.model(self._rgb(image), size=self.imgsz)
        return self._parse(result.xyxy[0])

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[list[dict]]:
        if not images:
            return []
        result = self.model([self._rgb(x) for x in images], size=self.imgsz)
        return [self._parse(rows) for rows in result.xyxy]


def build_detection_evaluator(spec: dict, conf: float = 0.25, device: Optional[str] = None, imgsz: Optional[int] = None):
    """Build YOLOv8/RT-DETR through Ultralytics or official YOLOv5 from a JSON specification."""
    backend = str(spec.get("backend", "ultralytics")).lower()
    if backend == "yolov5":
        return YOLOv5Evaluator(
            repo=spec["repo"],
            weight=spec["weight"],
            conf=conf,
            device=device,
            imgsz=imgsz or spec.get("imgsz"),
            max_det=int(spec.get("max_det", 300)),
        )
    if backend in {"ultralytics", "yolov8", "rtdetr"}:
        return YOLOEvaluator(
            weight=spec["weight"],
            conf=conf,
            device=device,
            imgsz=imgsz or spec.get("imgsz"),
            max_det=int(spec.get("max_det", 300)),
            model_family="rtdetr" if backend == "rtdetr" else "yolo",
        )
    raise ValueError(f"Unsupported detection evaluator backend: {backend}")
