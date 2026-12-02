"""Frozen-evaluator rewards used by EPE.

Paper mapping: Supplement / Detection Reward for EPE and Segmentation Reward
for EPE. Includes class-consistent Hungarian matching and mean-minus-standard-
deviation evaluator aggregation.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU between two ``xyxy`` boxes."""
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    bb = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / (aa + bb - inter + 1e-8)


def class_consistent_hungarian(
    ground_truth: Sequence[Sequence[float]],
    predictions: Sequence[dict],
    iou_threshold: float = 0.5,
) -> list[tuple[int, int, float]]:
    """
    Class-consistent one-to-one matching used by the detection EPE reward.

    The assignment maximizes the sum of IoUs over eligible pairs. Pairs with
    different classes or IoU below ``iou_threshold`` have zero score and are
    discarded after assignment. This implements the matching definition in
    the supplementary material without giving ineligible pairs an artificial
    priority penalty.
    """
    n_gt, n_det = len(ground_truth), len(predictions)
    if n_gt == 0 or n_det == 0:
        return []

    ious = np.zeros((n_gt, n_det), dtype=np.float64)
    valid = np.zeros((n_gt, n_det), dtype=bool)
    for i, gt in enumerate(ground_truth):
        gt_cls = int(gt[0])
        for j, pred in enumerate(predictions):
            if int(pred["cls"]) != gt_cls:
                continue
            value = box_iou(gt[1:5], pred["box"])
            ious[i, j] = value
            valid[i, j] = value >= float(iou_threshold)

    eligible_scores = np.where(valid, ious, 0.0)
    rows, cols = linear_sum_assignment(-eligible_scores)
    return [
        (int(i), int(j), float(ious[i, j]))
        for i, j in zip(rows, cols)
        if valid[i, j]
    ]


def detection_reward(
    ground_truth: Sequence[Sequence[float]],
    predictions: Sequence[dict],
    iou_threshold: float = 0.5,
) -> float:
    """Detection reward defined in the supplementary material."""
    n_gt = len(ground_truth)
    n_det = len(predictions)
    if n_gt == 0:
        return float(-0.01 * np.log1p(n_det))

    matches = class_consistent_hungarian(ground_truth, predictions, iou_threshold)
    matched_by_gt = {i: iou for i, _, iou in matches}
    mean_iou = sum(matched_by_gt.get(i, 0.0) for i in range(n_gt)) / float(n_gt)
    match_ratio = len(matches) / float(n_gt)
    matched_conf = (
        sum(float(predictions[j]["conf"]) for _, j, _ in matches) / float(len(matches))
        if matches else 0.0
    )
    return float(mean_iou + 0.5 * match_ratio + 0.2 * matched_conf - 0.01 * np.log1p(n_det))


def segmentation_reward(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    ignore_index: int = 255,
    eps: float = 1e-8,
) -> float:
    """Per-image mIoU over semantic classes present in the ground truth."""
    gt = np.asarray(ground_truth, dtype=np.int64)
    pred = np.asarray(prediction, dtype=np.int64)
    if gt.shape != pred.shape:
        raise ValueError(f"Prediction shape {pred.shape} does not match target shape {gt.shape}.")
    valid = gt != int(ignore_index)
    classes = [int(x) for x in np.unique(gt[valid])]
    if not classes:
        return 0.0
    values = []
    for cls in classes:
        gt_c = (gt == cls) & valid
        pred_c = (pred == cls) & valid
        intersection = np.logical_and(gt_c, pred_c).sum()
        union = np.logical_or(gt_c, pred_c).sum()
        values.append(float(intersection / (union + eps)))
    return float(np.mean(values))


def aggregate_evaluator_rewards(rewards: Sequence[float], disagreement_weight: float = 0.05) -> float:
    """Mean evaluator reward minus the weighted population standard deviation."""
    values = np.asarray(rewards, dtype=np.float64)
    if values.size == 0:
        return 0.0
    return float(values.mean() - float(disagreement_weight) * values.std(ddof=0))
