#!/usr/bin/env python3
# Paper-aligned entry point: Task-agnostic PNCA pretraining with the learned soft base program.
# =====================================================================
# FULL ROOT-LEVEL EXECUTABLE
# This file contains its own complete command-line implementation.
# Reusable model/search/reward components remain in the tgfpnca package.
# =====================================================================
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader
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
from tgfpnca.losses import fusion_loss
from tgfpnca.utils import count_parameters, ensure_dir, resolve_device, save_json, set_seed


def make_dataset(roots, resize, split_files, split_name):
    if split_files is None:
        split_files = [None] * len(roots)
    if len(split_files) != len(roots):
        raise ValueError("The number of --split_files entries must match --train_roots.")
    datasets = []
    for root, split_file in zip(roots, split_files):
        active_split_file = split_file if split_name is not None else None
        datasets.append(IRVISPairDataset(
            root,
            resize=resize,
            task="fusion",
            split_file=active_split_file,
            split_name=split_name if active_split_file else None,
        ))
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)


@torch.no_grad()
def validate(model, loader, program_probs, device, args):
    model.eval()
    total = 0.0
    for batch in loader:
        ir, vis = batch["ir"].to(device), batch["vis"].to(device)
        fused = model(ir, vis, program_probs=program_probs)
        loss, _ = fusion_loss(ir, vis, fused, args.w_int, args.w_grad, args.w_ssim, args.w_tv)
        total += float(loss)
    return total / max(1, len(loader))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0: task-agnostic PNCA pretraining with a learned soft base program.")
    parser.add_argument("--train_roots", nargs="+", required=True, help="Paper setting: MSRS train and M3FD train roots.")
    parser.add_argument("--split_files", nargs="*", default=None,
                        help="Optional one split JSON per training root.")
    parser.add_argument("--train_split_name", default="development_train")
    parser.add_argument("--val_split_name", default="development_val")
    parser.add_argument("--phase", choices=["development", "full"], default="development")
    parser.add_argument("--output_dir", default="outputs/stage0")
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--training_epochs", type=int, default=220,
                        help="Number of epochs after the 10-epoch uniform-program warmup (230 total by default).")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--program_temperature", type=float, default=1.0)
    parser.add_argument("--w_int", type=float, default=1.0)
    parser.add_argument("--w_grad", type=float, default=1.0)
    parser.add_argument("--w_ssim", type=float, default=0.2)
    parser.add_argument("--w_tv", type=float, default=0.02)
    parser.add_argument("--amp", action="store_true")
    add_model_args(parser)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    out = ensure_dir(args.output_dir)
    train_split = None if args.phase == "full" else args.train_split_name
    train_ds = make_dataset(args.train_roots, args.resize, args.split_files, train_split)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              pin_memory=device.type == "cuda", drop_last=True, collate_fn=collate_pairs)
    val_loader = None
    if args.phase == "development":
        if not args.split_files or len(args.split_files) != len(args.train_roots):
            raise ValueError("Development phase requires one --split_files entry per training root.")
        val_ds = make_dataset(args.train_roots, args.resize, args.split_files, args.val_split_name)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                                pin_memory=device.type == "cuda", collate_fn=collate_pairs)

    model = build_fusion(args).to(device)
    program_logits = torch.nn.Parameter(torch.zeros(args.T, args.K, device=device))
    optimizer = torch.optim.AdamW(list(model.parameters()) + [program_logits], lr=args.lr, weight_decay=args.weight_decay)
    total_epochs = args.warmup_epochs + args.training_epochs
    amp_enabled = bool(args.amp and device.type == "cuda")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    except (AttributeError, TypeError):  # PyTorch 2.1 compatibility
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    best_val = float("inf")
    print(f"PNCA parameters: {count_parameters(model) / 1e6:.3f}M; total epochs: {total_epochs}")

    for epoch in range(1, total_epochs + 1):
        model.train()
        running = 0.0
        progress = tqdm(train_loader, desc=f"Stage0 {epoch}/{total_epochs}")
        for batch in progress:
            ir, vis = batch["ir"].to(device), batch["vis"].to(device)
            if epoch <= args.warmup_epochs:
                probs = torch.full((args.T, args.K), 1.0 / args.K, device=device)
            else:
                probs = torch.softmax(program_logits / args.program_temperature, dim=-1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=args.amp and device.type == "cuda"):
                fused = model(ir, vis, program_probs=probs)
                loss, parts = fusion_loss(ir, vis, fused, args.w_int, args.w_grad, args.w_ssim, args.w_tv)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")

        probs_eval = torch.softmax(program_logits.detach() / args.program_temperature, dim=-1)
        score = running / max(1, len(train_loader))
        if val_loader is not None:
            score = validate(model, val_loader, probs_eval, device, args)
            print(f"epoch={epoch} validation_loss={score:.6f}")
        else:
            print(f"epoch={epoch} training_loss={score:.6f}")

        checkpoint = {
            "state_dict": model.state_dict(),
            "program_logits": program_logits.detach().cpu(),
            "model_config": model.architecture_config(),
            "epoch": epoch,
            "phase": args.phase,
        }
        torch.save(checkpoint, out / "stage0_last.pt")
        if score < best_val:
            best_val = score
            torch.save(checkpoint, out / "stage0_best.pt")
            save_json({
                "base_program_probs": probs_eval.cpu().tolist(),
                "base_program_hard": torch.argmax(probs_eval, dim=-1).cpu().tolist(),
                "temperature": args.program_temperature,
                "epoch": epoch,
                "selection_metric": "validation_loss" if val_loader is not None else "training_loss",
                "selection_value": score,
            }, out / "base_program_best.json")

    torch.save(checkpoint, out / "stage0_final.pt")
    final_probs = torch.softmax(program_logits.detach() / args.program_temperature, dim=-1)
    save_json({
        "base_program_probs": final_probs.cpu().tolist(),
        "base_program_hard": torch.argmax(final_probs, dim=-1).cpu().tolist(),
        "temperature": args.program_temperature,
        "epoch": total_epochs,
        "selection_metric": "fixed_final_schedule",
    }, out / "base_program_final.json")
    save_json(vars(args), out / "train_config.json")
    print(f"Saved Stage-0 outputs to {out}")


if __name__ == "__main__":
    main()
