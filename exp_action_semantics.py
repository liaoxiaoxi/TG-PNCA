#!/usr/bin/env python3
# Paper-aligned entry point: Action usage, basis preference, residual direction, and magnitude analysis.
# =====================================================================
# FULL ROOT-LEVEL EXECUTABLE
# This file contains its own complete command-line implementation.
# Reusable model/search/reward components remain in the tgfpnca package.
# =====================================================================
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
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
from tgfpnca.policy import ProgramPolicyNet
from tgfpnca.utils import ensure_dir, load_weights, resolve_device, save_json, set_seed, tensor_to_uint8_gray


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the action-behavior statistics reported in the paper.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--fusion_checkpoint", required=True)
    parser.add_argument("--ppl_checkpoint", required=True)
    parser.add_argument("--ppl_base_channels", type=int, default=48)
    parser.add_argument("--split_file", default=None)
    parser.add_argument("--split_name", default=None)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--output_dir", default="action_analysis")
    parser.add_argument("--save_single_action_rollouts", action="store_true")
    parser.add_argument("--rollout_index", type=int, default=0, help="Dataset index for the representative single-action rollout.")
    parser.add_argument("--rollout_stem", default=None, help="Optional sample stem; overrides --rollout_index.")
    add_model_args(parser)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    dataset = IRVISPairDataset(args.data_root, resize=args.resize, task="fusion",
                               split_file=args.split_file, split_name=args.split_name)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_pairs)
    fusion = build_fusion(args, args.fusion_checkpoint).to(device).eval()
    policy = ProgramPolicyNet(args.T, args.K, args.ppl_base_channels).to(device).eval()
    load_weights(policy, args.ppl_checkpoint, device, strict=True)
    out = ensure_dir(args.output_dir)

    usage = np.zeros(args.K, dtype=np.float64)
    alpha_sum = np.zeros((args.K, args.M), dtype=np.float64)
    alpha_count = np.zeros(args.K, dtype=np.int64)
    cosine_sum = np.zeros((args.K, args.K), dtype=np.float64)
    cosine_count = 0
    magnitude_values = [[] for _ in range(args.K)]
    seen = 0

    with torch.inference_mode():
        for batch in tqdm(loader, desc="Action analysis"):
            if args.max_samples > 0 and seen >= args.max_samples:
                break
            ir, vis = batch["ir"].to(device), batch["vis"].to(device)
            if args.max_samples > 0:
                keep = min(ir.shape[0], args.max_samples - seen)
                ir, vis = ir[:keep], vis[:keep]
            programs = policy.decode(ir, vis)
            _, trace = fusion(ir, vis, program=programs, return_trace=True)
            for step in trace["steps"]:
                actions = step["actions"].numpy()
                residuals = step["all_delta_fused"].numpy()[:, :, 0]
                for a in actions:
                    usage[int(a)] += 1
                for b, selected in enumerate(actions):
                    info = step["action_info"][int(selected)]
                    if info["alpha"] is not None:
                        alpha_sum[int(selected)] += info["alpha"][b].numpy()
                        alpha_count[int(selected)] += 1
                flat = residuals.reshape(residuals.shape[0], args.K, -1)
                flat = flat - flat.mean(axis=2, keepdims=True)
                norm = np.linalg.norm(flat, axis=2, keepdims=True) + 1e-12
                normalized = flat / norm
                cosine_sum += np.einsum("bkd,bld->kl", normalized, normalized)
                cosine_count += residuals.shape[0]
                mag = np.mean(np.abs(np.tanh(residuals)), axis=(2, 3))
                for k in range(args.K):
                    magnitude_values[k].extend(mag[:, k].tolist())
            seen += ir.shape[0]

    usage = usage / max(1.0, usage.sum())
    alpha = alpha_sum / np.maximum(alpha_count[:, None], 1)
    cosine = cosine_sum / max(1, cosine_count)
    magnitude = {
        str(k): {
            "mean": float(np.mean(magnitude_values[k])),
            "std": float(np.std(magnitude_values[k])),
            "q25": float(np.quantile(magnitude_values[k], 0.25)),
            "median": float(np.median(magnitude_values[k])),
            "q75": float(np.quantile(magnitude_values[k], 0.75)),
        } for k in range(args.K)
    }
    save_json({"usage": usage.tolist(), "basis_preference": alpha.tolist(),
               "residual_cosine_similarity": cosine.tolist(), "residual_magnitude": magnitude,
               "num_samples": seen}, out / "action_statistics.json")
    np.savez_compressed(out / "action_statistics.npz", usage=usage, basis_preference=alpha,
                        residual_cosine_similarity=cosine,
                        **{f"magnitude_A{k}": np.asarray(v) for k, v in enumerate(magnitude_values)})

    if args.save_single_action_rollouts and len(dataset) > 0:
        rollout_index = int(args.rollout_index)
        if args.rollout_stem is not None:
            if args.rollout_stem not in dataset.names:
                raise ValueError(f"Representative rollout stem not found: {args.rollout_stem}")
            rollout_index = dataset.names.index(args.rollout_stem)
        if not 0 <= rollout_index < len(dataset):
            raise IndexError(f"rollout_index={rollout_index} is outside [0, {len(dataset)-1}].")
        sample = dataset[rollout_index]
        ir = sample["ir"].unsqueeze(0).to(device); vis = sample["vis"].unsqueeze(0).to(device)
        cv2.imwrite(str(out / "IR.png"), tensor_to_uint8_gray(ir))
        cv2.imwrite(str(out / "VIS.png"), tensor_to_uint8_gray(vis))
        for k in range(args.K):
            program = torch.full((args.T,), k, dtype=torch.long, device=device)
            fused = fusion(ir, vis, program=program)
            cv2.imwrite(str(out / f"A{k}.png"), tensor_to_uint8_gray(fused))
        full_program = policy.decode(ir, vis)
        full = fusion(ir, vis, program=full_program)
        cv2.imwrite(str(out / "Full.png"), tensor_to_uint8_gray(full))
        save_json({"stem": sample["stem"], "program": full_program.squeeze(0).cpu().tolist()},
                  out / "representative_rollout.json")
    print(f"Saved action analysis to {out}")


if __name__ == "__main__":
    main()
