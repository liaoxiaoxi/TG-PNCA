#!/usr/bin/env python3
"""Train an Ultralytics YOLOv8 or RT-DETR evaluator on visible images."""
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a frozen downstream detection evaluator on visible images.")
    parser.add_argument("--family", choices=["yolo", "rtdetr"], default="yolo")
    parser.add_argument("--data_yaml", required=True)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=0)
    parser.add_argument("--project", default="outputs/evaluators")
    parser.add_argument("--name", default="visible_evaluator")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    from ultralytics import RTDETR, YOLO
    model = RTDETR(args.model) if args.family == "rtdetr" else YOLO(args.model)
    model.train(
        data=args.data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
