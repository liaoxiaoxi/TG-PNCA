#!/usr/bin/env python3
# Paper-aligned entry point: Per-training-pair EPE archive construction.
# =====================================================================
# FULL ROOT-LEVEL EXECUTABLE
# This file contains its own complete command-line implementation.
# Reusable model/search/reward components remain in the tgfpnca package.
# =====================================================================
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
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
