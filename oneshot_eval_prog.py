#!/usr/bin/env python3
# Paper-aligned entry point: Base, fixed-EPE, PPL, and shuffled-program inference.
# =====================================================================
# FULL ROOT-LEVEL EXECUTABLE
# This file contains its own complete command-line implementation.
# Reusable model/search/reward components remain in the tgfpnca package.
# =====================================================================
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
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
from tgfpnca.policy import ProgramPolicyNet
from tgfpnca.utils import ensure_dir, load_weights, resolve_device, set_seed, tensor_to_uint8_gray


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate fused images using the base, fixed-EPE, or PPL program.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--fusion_checkpoint", required=True)
    parser.add_argument("--mode", choices=["base", "fixed", "ppl"], required=True)
    parser.add_argument("--program_json", default=None, help="Required for base/fixed mode.")
    parser.add_argument("--ppl_checkpoint", default=None)
    parser.add_argument("--ppl_base_channels", type=int, default=48)
    parser.add_argument("--split_file", default=None)
    parser.add_argument("--split_name", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--shuffle_program", action="store_true",
                        help="Randomly shuffle each PPL-predicted sequence while preserving its action multiset.")
    add_model_args(parser)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    dataset = IRVISPairDataset(args.data_root, resize=args.resize, task="fusion",
                               split_file=args.split_file, split_name=args.split_name)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        pin_memory=device.type == "cuda", collate_fn=collate_pairs)
    fusion = build_fusion(args, args.fusion_checkpoint).to(device).eval()
    policy = None
    program = None
    if args.mode in {"base", "fixed"}:
        if not args.program_json:
            raise ValueError("--program_json is required for base/fixed mode.")
        program = load_hard_program(args.program_json, args.T).to(device)
    else:
        if not args.ppl_checkpoint:
            raise ValueError("--ppl_checkpoint is required for PPL mode.")
        policy = ProgramPolicyNet(args.T, args.K, args.ppl_base_channels).to(device).eval()
        load_weights(policy, args.ppl_checkpoint, device, strict=True)

    output = ensure_dir(args.output_dir)
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"Inference-{args.mode}"):
            ir, vis = batch["ir"].to(device), batch["vis"].to(device)
            selected = policy.decode(ir, vis) if policy is not None else program
            if args.shuffle_program:
                if policy is None:
                    raise ValueError("--shuffle_program is defined for PPL-predicted programs.")
                selected = selected.clone()
                for row in range(selected.shape[0]):
                    selected[row] = selected[row, torch.randperm(args.T, device=device)]
            fused = fusion(ir, vis, program=selected)
            for stem, image in zip(batch["stems"], fused):
                cv2.imwrite(str(output / f"{stem}.png"), tensor_to_uint8_gray(image))
    print(f"Saved {len(dataset)} fused images to {output}")


if __name__ == "__main__":
    main()
