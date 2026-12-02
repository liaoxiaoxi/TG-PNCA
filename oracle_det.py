"""Compatibility exports for the canonical detection reward implementation."""
from tgfpnca.rewards import box_iou, class_consistent_hungarian, detection_reward

__all__ = ["box_iou", "class_consistent_hungarian", "detection_reward"]
