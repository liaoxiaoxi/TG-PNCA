#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from common import REPO, add_model_args, build_fusion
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
