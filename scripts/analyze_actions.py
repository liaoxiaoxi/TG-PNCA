#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import add_model_args, build_fusion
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
