"""Evaluation metrics used in the main paper and supplement.

Implements class-wise AP@0.5, mAP@0.5:0.95, class IoU/mIoU, EN, SD, SF, MI,
Qabf, and SSIM on the reporting scales stated in the paper.
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .rewards import box_iou


def _voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO-style 101-point interpolated AP in the interval [0, 1]."""
    values = []
    for threshold in np.linspace(0.0, 1.0, 101):
        p = precision[recall >= threshold]
        values.append(float(p.max()) if p.size else 0.0)
    return float(np.mean(values))


def detection_map(
    predictions_per_image: Sequence[Sequence[dict]],
    ground_truth_per_image: Sequence[Sequence[Sequence[float]]],
    iou_thresholds: Sequence[float] = tuple(np.arange(0.5, 0.96, 0.05)),
) -> dict:
    """
    Compute class-wise AP and mAP.

    The manuscript tables report percentages, so the primary keys are on a
    0--100 scale. Matching ``*_fraction`` keys are also returned for callers
    that need the conventional 0--1 scale.
    """
    classes = sorted({int(gt[0]) for image in ground_truth_per_image for gt in image})
    per_class: dict[int, dict[float, float]] = {c: {} for c in classes}
    for cls in classes:
        gt_by_image: dict[int, list[Sequence[float]]] = {}
        total_gt = 0
        for image_id, gts in enumerate(ground_truth_per_image):
            boxes = [g[1:5] for g in gts if int(g[0]) == cls]
            gt_by_image[image_id] = boxes
            total_gt += len(boxes)
        detections = []
        for image_id, preds in enumerate(predictions_per_image):
            for pred in preds:
                if int(pred["cls"]) == cls:
                    detections.append((float(pred["conf"]), image_id, pred["box"]))
        detections.sort(key=lambda x: x[0], reverse=True)

        for threshold in iou_thresholds:
            matched = {image_id: np.zeros(len(boxes), dtype=bool) for image_id, boxes in gt_by_image.items()}
            tp, fp = [], []
            for _, image_id, box in detections:
                gts = gt_by_image[image_id]
                if not gts:
                    tp.append(0.0)
                    fp.append(1.0)
                    continue
                ious = np.asarray([box_iou(box, gt) for gt in gts])
                best = int(np.argmax(ious))
                if ious[best] >= threshold and not matched[image_id][best]:
                    matched[image_id][best] = True
                    tp.append(1.0)
                    fp.append(0.0)
                else:
                    tp.append(0.0)
                    fp.append(1.0)
            if total_gt == 0:
                ap = float("nan")
            elif not detections:
                ap = 0.0
            else:
                tp_cum = np.cumsum(tp)
                fp_cum = np.cumsum(fp)
                recall = tp_cum / max(total_gt, 1)
                precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
                ap = _voc_ap(recall, precision)
            per_class[cls][float(threshold)] = ap

    ap50_fraction = float(np.nanmean([per_class[c].get(0.5, np.nan) for c in classes])) if classes else 0.0
    all_aps = [ap for c in classes for ap in per_class[c].values()]
    map_fraction = float(np.nanmean(all_aps)) if all_aps else 0.0
    class_ap50_fraction = {str(c): float(per_class[c].get(0.5, np.nan)) for c in classes}
    class_ap50_95_fraction = {str(c): float(np.nanmean(list(per_class[c].values()))) for c in classes}
    return {
        "mAP50": 100.0 * ap50_fraction,
        "mAP50_95": 100.0 * map_fraction,
        "class_AP50": {key: 100.0 * value for key, value in class_ap50_fraction.items()},
        "class_AP50_95": {key: 100.0 * value for key, value in class_ap50_95_fraction.items()},
        "mAP50_fraction": ap50_fraction,
        "mAP50_95_fraction": map_fraction,
        "class_AP50_fraction": class_ap50_fraction,
        "class_AP50_95_fraction": class_ap50_95_fraction,
        "scale": "percentage",
    }


def segmentation_miou(
    predictions: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    num_classes: int,
    ignore_index: int = 255,
) -> dict:
    """Dataset-level IoU, reported on the 0--100 percentage scale used in the paper."""
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for pred, gt in zip(predictions, targets):
        pred = np.asarray(pred, dtype=np.int64)
        gt = np.asarray(gt, dtype=np.int64)
        if pred.shape != gt.shape:
            raise ValueError(f"Prediction shape {pred.shape} does not match target shape {gt.shape}.")
        valid = (gt != ignore_index) & (gt >= 0) & (gt < num_classes)
        bincount = np.bincount(
            num_classes * gt[valid] + pred[valid].clip(0, num_classes - 1),
            minlength=num_classes * num_classes,
        )
        confusion += bincount.reshape(num_classes, num_classes)
    intersection = np.diag(confusion).astype(np.float64)
    union = confusion.sum(0) + confusion.sum(1) - intersection
    iou = np.divide(intersection, union, out=np.full_like(intersection, np.nan), where=union > 0)
    miou = float(np.nanmean(iou))
    class_fraction = {str(i): float(v) for i, v in enumerate(iou)}
    return {
        "mIoU": 100.0 * miou,
        "class_IoU": {key: 100.0 * value for key, value in class_fraction.items()},
        "mIoU_fraction": miou,
        "class_IoU_fraction": class_fraction,
        "scale": "percentage",
    }


def _entropy(image: np.ndarray) -> float:
    hist = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _spatial_frequency(image: np.ndarray) -> float:
    x = image.astype(np.float64)
    rf = np.sqrt(np.mean(np.diff(x, axis=0) ** 2)) if x.shape[0] > 1 else 0.0
    cf = np.sqrt(np.mean(np.diff(x, axis=1) ** 2)) if x.shape[1] > 1 else 0.0
    return float(np.sqrt(rf * rf + cf * cf))


def _mutual_information(a: np.ndarray, b: np.ndarray) -> float:
    hist, _, _ = np.histogram2d(a.ravel(), b.ravel(), bins=256, range=[[0, 255], [0, 255]])
    pxy = hist / max(hist.sum(), 1.0)
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    valid = pxy > 0
    return float((pxy[valid] * np.log2(pxy[valid] / (px @ py)[valid])).sum())


def _qabf(source_a: np.ndarray, source_b: np.ndarray, fused: np.ndarray) -> float:
    """Xydeas--Petrovic edge-information preservation metric."""
    # Standard parameters used by common IR--VIS fusion implementations.
    Tg, kg, Dg = 0.9994, -15.0, 0.5
    Ta, ka, Da = 0.9879, -22.0, 0.8

    def edge(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = image.astype(np.float64)
        gx = cv2.Sobel(x, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(x, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.hypot(gx, gy)
        # Orientation is defined modulo pi for edge directions.
        angle = np.mod(np.arctan2(gy, gx), np.pi)
        return magnitude, angle

    def source_quality(gs: np.ndarray, as_: np.ndarray, gf: np.ndarray, af: np.ndarray) -> np.ndarray:
        ratio = np.ones_like(gs, dtype=np.float64)
        nonzero = (gs > 0) | (gf > 0)
        lower = gf < gs
        ratio[nonzero & lower] = gf[nonzero & lower] / (gs[nonzero & lower] + 1e-12)
        ratio[nonzero & ~lower] = gs[nonzero & ~lower] / (gf[nonzero & ~lower] + 1e-12)
        delta = np.abs(as_ - af)
        delta = np.minimum(delta, np.pi - delta)
        angle_similarity = 1.0 - 2.0 * delta / np.pi
        qg = Tg / (1.0 + np.exp(kg * (ratio - Dg)))
        qa = Ta / (1.0 + np.exp(ka * (angle_similarity - Da)))
        return qg * qa

    ga, aa = edge(source_a)
    gb, ab = edge(source_b)
    gf, af = edge(fused)
    qa = source_quality(ga, aa, gf, af)
    qb = source_quality(gb, ab, gf, af)
    denominator = ga.sum() + gb.sum()
    if denominator <= 1e-12:
        return 0.0
    return float(((qa * ga).sum() + (qb * gb).sum()) / denominator)


def fusion_metrics(ir: np.ndarray, vis: np.ndarray, fused: np.ndarray) -> dict:
    ir = np.asarray(ir, dtype=np.uint8)
    vis = np.asarray(vis, dtype=np.uint8)
    fused = np.asarray(fused, dtype=np.uint8)
    if ir.shape != vis.shape or ir.shape != fused.shape:
        raise ValueError("IR, VIS, and fused images must have identical spatial shapes.")
    data_range = 255
    return {
        "EN": _entropy(fused),
        "SD": float(fused.std()),
        "SF": _spatial_frequency(fused),
        "MI": _mutual_information(fused, ir) + _mutual_information(fused, vis),
        "Qabf": _qabf(ir, vis, fused),
        "SSIM": 0.5 * structural_similarity(fused, ir, data_range=data_range)
                + 0.5 * structural_similarity(fused, vis, data_range=data_range),
    }
