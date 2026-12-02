#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from common import add_evaluator_args, add_model_args, build_evaluators, build_fusion, load_base_program
from tgfpnca.data import IRVISPairDataset
from tgfpnca.rewards import aggregate_evaluator_rewards, detection_reward, segmentation_reward
from tgfpnca.search import EPEConfig, explore_programs
from tgfpnca.utils import ensure_dir, resolve_device, save_json, set_seed, tensor_to_uint8_gray


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: per-pair evaluator-guided program exploration (EPE).")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--split_file", default=None)
    parser.add_argument("--split_name", default="full_train")
    parser.add_argument("--fusion_checkpoint", required=True)
    parser.add_argument("--base_program", required=True)
    parser.add_argument("--output", default="outputs/stage1/epe_records.json")
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--candidate_batch_size", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=11)
    parser.add_argument("--candidates", type=int, default=300)
    parser.add_argument("--elite_fraction", type=float, default=0.2)
    parser.add_argument("--archive_size", type=int, default=60)
    parser.add_argument("--search_mode", choices=["uniform", "independent", "bigram"], default="bigram")
    parser.add_argument("--disagreement_weight", type=float, default=0.05)
    parser.add_argument("--label_format", default="yolo_norm")
    parser.add_argument("--amp", action="store_true")
    add_model_args(parser)
    add_evaluator_args(parser)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    dataset = IRVISPairDataset(
        args.data_root,
        resize=args.resize,
        task=args.task,
        split_file=args.split_file,
        split_name=args.split_name if args.split_file else None,
        label_format=args.label_format,
        mask_ignore_index=args.ignore_index,
    )
    if args.max_samples > 0:
        indices = range(min(len(dataset), args.max_samples))
    else:
        indices = range(len(dataset))

    fusion = build_fusion(args, args.fusion_checkpoint, strict=True).to(device).eval()
    for parameter in fusion.parameters():
        parameter.requires_grad_(False)
    base_probs = load_base_program(args.base_program, args.T, args.K)
    evaluators = build_evaluators(args)
    config = EPEConfig(
        program_length=args.T,
        num_actions=args.K,
        candidates_per_iteration=args.candidates,
        iterations=args.iterations,
        elite_fraction=args.elite_fraction,
        archive_size=args.archive_size,
        search_mode=args.search_mode,
    )

    records = []
    for index in tqdm(indices, desc=f"EPE-{args.task}-{args.search_mode}"):
        sample = dataset[index]
        ir = sample["ir"].unsqueeze(0).to(device)
        vis = sample["vis"].unsqueeze(0).to(device)
        target = sample["target"]
        start = time.perf_counter()

        def evaluate_batch(programs: np.ndarray) -> np.ndarray:
            scores: list[float] = []
            for begin in range(0, len(programs), args.candidate_batch_size):
                chunk = programs[begin:begin + args.candidate_batch_size]
                count = len(chunk)
                ir_b = ir.expand(count, -1, -1, -1)
                vis_b = vis.expand(count, -1, -1, -1)
                program_b = torch.from_numpy(chunk).to(device=device, dtype=torch.long)
                with torch.inference_mode(), torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=args.amp and device.type == "cuda",
                ):
                    fused = fusion(ir_b, vis_b, program=program_b)
                images = [tensor_to_uint8_gray(fused[j]) for j in range(count)]
                if args.task == "detection":
                    predictions_by_evaluator = [ev.predict_batch(images) for ev in evaluators]
                    for j in range(count):
                        per_eval = [detection_reward(target, pred[j], 0.5) for pred in predictions_by_evaluator]
                        scores.append(aggregate_evaluator_rewards(per_eval, args.disagreement_weight))
                else:
                    gt = target.cpu().numpy() if torch.is_tensor(target) else np.asarray(target)
                    predictions_by_evaluator = [ev.predict_batch(images) for ev in evaluators]
                    for j in range(count):
                        per_eval = [segmentation_reward(gt, pred[j], args.ignore_index) for pred in predictions_by_evaluator]
                        scores.append(aggregate_evaluator_rewards(per_eval, args.disagreement_weight))
            return np.asarray(scores, dtype=np.float64)

        result = explore_programs(base_probs, evaluate_batch, config, seed=args.seed + index)
        result.update({
            "stem": sample["stem"],
            "T": args.T,
            "K": args.K,
            "M": args.M,
            "task": args.task,
            "wall_time_seconds": time.perf_counter() - start,
            "evaluator_count": len(evaluators),
            "disagreement_weight": args.disagreement_weight,
        })
        records.append(result)

    output = Path(args.output)
    ensure_dir(output.parent)
    save_json(records, output)
    save_json(vars(args), output.with_suffix(".config.json"))
    print(f"Saved {len(records)} EPE records to {output}")


if __name__ == "__main__":
    main()
