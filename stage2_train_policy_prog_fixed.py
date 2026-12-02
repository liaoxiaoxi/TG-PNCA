#!/usr/bin/env python3
# Paper-aligned entry point: Image-conditioned PPL training from EPE archives.
# =====================================================================
# FULL ROOT-LEVEL EXECUTABLE
# This file contains its own complete command-line implementation.
# Reusable model/search/reward components remain in the tgfpnca package.
# =====================================================================
from __future__ import annotations

from tgfpnca.policy import ProgramPolicyNet as PolicyProgNet

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ---------------------------------------------------------------------
# Standalone repository bootstrap.
# This file contains its own command-line logic.
# ---------------------------------------------------------------------
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from tgfpnca.data import IRVISPairDataset
from tgfpnca.policy import ProgramPolicyNet, ppl_loss, reward_weighted_target
from tgfpnca.utils import ensure_dir, load_json, resolve_device, save_json, set_seed


class PPLDataset(Dataset):
    def __init__(self, root, epe_json, resize, split_file=None, split_name=None, archive_size=60):
        self.pairs = IRVISPairDataset(root, resize=resize, task="fusion", split_file=split_file, split_name=split_name)
        records = load_json(epe_json)
        self.records = {str(x["stem"]): x for x in records}
        self.indices = [i for i, stem in enumerate(self.pairs.names) if stem in self.records]
        if not self.indices:
            raise RuntimeError("No EPE record matches the selected image split.")
        first = self.records[self.pairs.names[self.indices[0]]]
        self.T, self.K = int(first["T"]), int(first["K"])
        self.archive_size = int(archive_size)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        item = self.pairs[self.indices[index]]
        record = self.records[item["stem"]]
        target, best, retained = reward_weighted_target(record["archive"], self.T, self.K, self.archive_size)
        return {"ir": item["ir"], "vis": item["vis"], "target": target, "best": best, "stem": item["stem"]}


def collate(batch):
    return {
        "ir": torch.stack([x["ir"] for x in batch]),
        "vis": torch.stack([x["vis"] for x in batch]),
        "target": torch.stack([x["target"] for x in batch]),
        "best": torch.stack([x["best"] for x in batch]),
        "stems": [x["stem"] for x in batch],
    }


@torch.no_grad()
def validate(model, loader, device, args):
    model.eval(); total = 0.0
    for batch in loader:
        logits = model(batch["ir"].to(device), batch["vis"].to(device))
        loss, _ = ppl_loss(logits, batch["target"].to(device), batch["best"].to(device),
                           args.lambda_soft, args.lambda_best, args.lambda_ent)
        total += float(loss)
    return total / max(1, len(loader))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: image-conditioned Program Policy Learning (PPL).")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--epe_json", required=True)
    parser.add_argument("--split_file", default=None)
    parser.add_argument("--train_split_name", default="development_train")
    parser.add_argument("--val_split_name", default="development_val")
    parser.add_argument("--phase", choices=["development", "full"], default="full")
    parser.add_argument("--output_dir", default="outputs/stage2")
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--base_channels", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--archive_size", type=int, default=60)
    parser.add_argument("--lambda_soft", type=float, default=1.0)
    parser.add_argument("--lambda_best", type=float, default=0.5)
    parser.add_argument("--lambda_ent", type=float, default=0.01)
    args = parser.parse_args()

    set_seed(args.seed)
    wall_start = time.perf_counter()
    device = resolve_device(args.device)
    train_split = None if args.phase == "full" else args.train_split_name
    train_split_file = args.split_file if train_split is not None else None
    train_ds = PPLDataset(args.data_root, args.epe_json, args.resize, train_split_file, train_split, args.archive_size)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              pin_memory=device.type == "cuda", collate_fn=collate)
    val_loader = None  # Hyperparameters are selected by downstream validation runs, not by test data.

    model = ProgramPolicyNet(train_ds.T, train_ds.K, args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    output = ensure_dir(args.output_dir)
    best_score = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train(); total = 0.0
        progress = tqdm(train_loader, desc=f"PPL {epoch}/{args.epochs}")
        for batch in progress:
            logits = model(batch["ir"].to(device), batch["vis"].to(device))
            loss, parts = ppl_loss(logits, batch["target"].to(device), batch["best"].to(device),
                                   args.lambda_soft, args.lambda_best, args.lambda_ent)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")
        scheduler.step()
        score = total / max(1, len(train_loader))
        checkpoint = {
            "state_dict": model.state_dict(),
            "T": train_ds.T,
            "K": train_ds.K,
            "base_channels": args.base_channels,
            "epoch": epoch,
            "phase": args.phase,
        }
        torch.save(checkpoint, output / "ppl_last.pt")
        if score < best_score:
            best_score = score
            torch.save(checkpoint, output / "ppl_best.pt")
        print(f"epoch={epoch} selection_loss={score:.6f}")

    torch.save(checkpoint, output / "ppl_final.pt")
    config = vars(args).copy()
    config["wall_time_seconds"] = time.perf_counter() - wall_start
    config["wall_time_hours"] = config["wall_time_seconds"] / 3600.0
    save_json(config, output / "train_config.json")
    print(f"Saved PPL outputs to {output}")


if __name__ == "__main__":
    main()
