#!/usr/bin/env python3
# =====================================================================
# FULL ROOT-LEVEL EXECUTABLE
# This file contains its own complete command-line implementation.
# Reusable model/search/reward components remain in the tgfpnca package.
# =====================================================================
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# ---------------------------------------------------------------------
# Standalone CLI helpers.
# This file contains the complete command-line implementation.
# ---------------------------------------------------------------------
import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tgfpnca.evaluators import MMSegEvaluator, YOLOEvaluator, build_detection_evaluator
from tgfpnca.model import ProgrammedNCAFusion
from tgfpnca.policy import ProgramPolicyNet
from tgfpnca.utils import load_json, load_weights, resolve_device


def add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--state_ch", type=int, default=32)
    parser.add_argument("--hidden_ch", type=int, default=64)
    parser.add_argument("--action_emb_dim", type=int, default=24)
    parser.add_argument("--K", type=int, default=6)
    parser.add_argument("--T", type=int, default=8)
    parser.add_argument("--M", type=int, default=4)
    parser.add_argument("--disable_state", action="store_true", help="Ablation: remove the evolving NCA state S_t.")
    parser.add_argument("--disable_acfc", action="store_true", help="Ablation: remove action-conditioned feature calibration.")
    parser.add_argument("--shared_asrh", action="store_true", help="Ablation: share one residual head across all actions.")
    parser.add_argument("--disable_sgr", action="store_true", help="Ablation: remove source-guided refinement.")
    parser.add_argument("--disable_drb", action="store_true", help="Ablation: remove the Dynamic Residual Basis branch.")
    parser.add_argument("--uniform_basis_weights", action="store_true", help="Ablation: set all dynamic-basis weights to 1/M.")
    parser.add_argument("--disable_spatial_gate", action="store_true", help="Ablation: set the DRB spatial gate G_{t,k} to one.")
    parser.add_argument("--disable_basis_action_embedding", action="store_true", help="Ablation: remove e_k from the basis-weight predictor.")


def build_fusion(args, checkpoint: Optional[str] = None, strict: bool = True) -> ProgrammedNCAFusion:
    model = ProgrammedNCAFusion(
        state_ch=args.state_ch,
        hidden_ch=args.hidden_ch,
        action_emb_dim=args.action_emb_dim,
        num_actions=args.K,
        program_length=args.T,
        num_bases=args.M,
        use_state=not args.disable_state,
        use_acfc=not args.disable_acfc,
        shared_asrh=args.shared_asrh,
        use_sgr=not args.disable_sgr,
        use_drb=not args.disable_drb,
        uniform_basis_weights=args.uniform_basis_weights,
        use_spatial_gate=not args.disable_spatial_gate,
        use_basis_action_embedding=not args.disable_basis_action_embedding,
    )
    if checkpoint:
        missing, unexpected = load_weights(model, checkpoint, "cpu", strict=strict)
        if missing or unexpected:
            print(f"[warning] checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    return model


def load_base_program(path: str, T: int, K: int) -> np.ndarray:
    obj = load_json(path)
    for key in ("base_program_probs", "program_probs"):
        if key in obj:
            probs = np.asarray(obj[key], dtype=np.float64)
            break
    else:
        raise KeyError(f"No base program probabilities found in {path}.")
    if probs.shape != (T, K):
        raise ValueError(f"Base program has shape {probs.shape}; expected {(T, K)}.")
    return probs / probs.sum(axis=1, keepdims=True).clip(min=1e-12)


def load_hard_program(path: str, T: int) -> torch.Tensor:
    obj = load_json(path)
    if isinstance(obj, dict):
        program = obj.get("program", obj.get("base_program_hard", obj.get("best_program")))
    else:
        program = obj
    if program is None or len(program) != T:
        raise ValueError(f"Program in {path} must have length {T}.")
    return torch.tensor(program, dtype=torch.long)


def build_evaluators(args):
    if args.task == "detection":
        if args.evaluator_specs:
            return [
                build_detection_evaluator(
                    load_json(path),
                    conf=args.conf,
                    device=args.evaluator_device,
                    imgsz=args.evaluator_imgsz,
                )
                for path in args.evaluator_specs
            ]
        weights = args.evaluator_weights
        if not weights:
            raise ValueError("Provide --evaluator_specs or --evaluator_weights.")
        return [
            YOLOEvaluator(
                w,
                conf=args.conf,
                device=args.evaluator_device,
                imgsz=args.evaluator_imgsz,
            )
            for w in weights
        ]

    configs = args.seg_configs or []
    checkpoints = args.seg_checkpoints or []
    if len(configs) != len(checkpoints) or not configs:
        raise ValueError("Segmentation requires matching config/checkpoint lists.")
    return [
        MMSegEvaluator(c, w, device=args.evaluator_device or "cuda:0")
        for c, w in zip(configs, checkpoints)
    ]


def add_evaluator_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", choices=["detection", "segmentation"], required=True)
    parser.add_argument("--evaluator_weights", nargs="*", default=None)
    parser.add_argument("--evaluator_specs", nargs="*", default=None)
    parser.add_argument("--seg_configs", nargs="*", default=None)
    parser.add_argument("--seg_checkpoints", nargs="*", default=None)
    parser.add_argument("--evaluator_device", default=None)
    parser.add_argument("--evaluator_imgsz", type=int, default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--ignore_index", type=int, default=255)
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
