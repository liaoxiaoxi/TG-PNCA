#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import add_model_args, build_fusion, load_hard_program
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
