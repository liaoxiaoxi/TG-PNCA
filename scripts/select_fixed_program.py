#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import add_evaluator_args, add_model_args, build_evaluators, build_fusion
from tgfpnca.data import IRVISPairDataset, collate_pairs
from tgfpnca.rewards import aggregate_evaluator_rewards, detection_reward, segmentation_reward
from tgfpnca.utils import ensure_dir, load_json, resolve_device, save_json, set_seed, tensor_to_uint8_gray


def main() -> None:
    parser = argparse.ArgumentParser(description="Select the dataset-level fixed EPE program used by the w/o PPL ablation.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--epe_json", required=True)
    parser.add_argument("--fusion_checkpoint", required=True)
    parser.add_argument("--split_file", default=None)
    parser.add_argument("--split_name", default="full_train")
    parser.add_argument("--output", default="outputs/fixed_program.json")
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--label_format", default="yolo_norm")
    parser.add_argument("--disagreement_weight", type=float, default=0.05)
    parser.add_argument("--max_candidates", type=int, default=-1,
                        help="Default -1 evaluates every distinct archived program, matching the paper.")
    add_model_args(parser)
    add_evaluator_args(parser)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    dataset = IRVISPairDataset(args.data_root, resize=args.resize, task=args.task,
                               split_file=args.split_file, split_name=args.split_name if args.split_file else None,
                               label_format=args.label_format, mask_ignore_index=args.ignore_index)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        pin_memory=device.type == "cuda", collate_fn=collate_pairs)
    records = load_json(args.epe_json)
    candidates: dict[tuple[int, ...], float] = {}
    for record in records:
        for item in record["archive"]:
            key = tuple(int(x) for x in item["program"])
            candidates[key] = max(float(item["reward"]), candidates.get(key, float("-inf")))
    ordered = sorted(candidates, key=lambda p: candidates[p], reverse=True)
    if args.max_candidates > 0:
        ordered = ordered[:args.max_candidates]
    print(f"Evaluating {len(ordered)} distinct candidate programs on {len(dataset)} training samples.")

    fusion = build_fusion(args, args.fusion_checkpoint).to(device).eval()
    evaluators = build_evaluators(args)
    ranking = []
    for program_tuple in tqdm(ordered, desc="Fixed-program selection"):
        program = torch.tensor(program_tuple, dtype=torch.long, device=device)
        rewards = []
        for batch in loader:
            ir, vis = batch["ir"].to(device), batch["vis"].to(device)
            with torch.inference_mode():
                fused = fusion(ir, vis, program=program)
            images = [tensor_to_uint8_gray(x) for x in fused]
            predictions_by_evaluator = [ev.predict_batch(images) for ev in evaluators]
            if args.task == "detection":
                for i, target in enumerate(batch["targets"]):
                    per_eval = [detection_reward(target, preds[i]) for preds in predictions_by_evaluator]
                    rewards.append(aggregate_evaluator_rewards(per_eval, args.disagreement_weight))
            else:
                for i, target in enumerate(batch["targets"]):
                    gt = target.numpy()
                    per_eval = [segmentation_reward(gt, preds[i], args.ignore_index) for preds in predictions_by_evaluator]
                    rewards.append(aggregate_evaluator_rewards(per_eval, args.disagreement_weight))
        ranking.append({"program": list(program_tuple), "mean_training_reward": float(np.mean(rewards))})

    ranking.sort(key=lambda x: x["mean_training_reward"], reverse=True)
    result = {
        "program": ranking[0]["program"],
        "mean_training_reward": ranking[0]["mean_training_reward"],
        "num_candidates": len(ranking),
        "selection_split": args.split_name if args.split_file else "all samples in data_root",
        "ranking": ranking,
    }
    output = Path(args.output)
    ensure_dir(output.parent)
    save_json(result, output)
    print(f"Saved fixed program to {output}: {result['program']}")


if __name__ == "__main__":
    main()
