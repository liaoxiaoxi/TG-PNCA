#!/usr/bin/env python3
# Paper-aligned entry point: Program-length robustness under input perturbations.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader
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
from tgfpnca.data import IRVISPairDataset, collate_pairs
from tgfpnca.evaluators import YOLOEvaluator
from tgfpnca.metrics import detection_map
from tgfpnca.model import ProgrammedNCAFusion
from tgfpnca.policy import ProgramPolicyNet
from tgfpnca.utils import load_json, load_weights, resolve_device, save_json, set_seed, tensor_to_uint8_gray


def gaussian_blur(x: torch.Tensor) -> torch.Tensor:
    coord = x.new_tensor([-1.0, 0.0, 1.0])
    g = torch.exp(-coord.square() / 2.0); g = g / g.sum()
    kernel = (g[:, None] @ g[None, :]).view(1, 1, 3, 3)
    return F.conv2d(x, kernel, padding=1)


def perturb(ir, vis, name, sigma, generator):
    if name == "clean":
        return ir, vis
    if name == "gaussian":
        noise_ir = torch.randn(ir.shape, generator=generator, device=ir.device, dtype=ir.dtype) * sigma
        noise_vis = torch.randn(vis.shape, generator=generator, device=vis.device, dtype=vis.dtype) * sigma
        return (ir + noise_ir).clamp(0, 1), (vis + noise_vis).clamp(0, 1)
    if name == "blur":
        return gaussian_blur(ir), gaussian_blur(vis)
    if name == "low_light":
        return ir, vis.clamp(0, 1).pow(1.8)
    raise ValueError(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Program-length robustness under noise, blur, and visible low light.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--manifest", required=True, help="JSON mapping T to fusion_checkpoint/ppl_checkpoint/base_channels.")
    parser.add_argument("--detector_weight", required=True)
    parser.add_argument("--split_file", default=None)
    parser.add_argument("--split_name", default=None)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--detector_device", default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--state_ch", type=int, default=32)
    parser.add_argument("--hidden_ch", type=int, default=64)
    parser.add_argument("--action_emb_dim", type=int, default=24)
    parser.add_argument("--K", type=int, default=6)
    parser.add_argument("--M", type=int, default=4)
    parser.add_argument("--label_format", default="yolo_norm")
    parser.add_argument("--output", default="perturbation_robustness.json")
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    dataset = IRVISPairDataset(args.data_root, resize=args.resize, task="detection",
                               split_file=args.split_file, split_name=args.split_name,
                               label_format=args.label_format)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_pairs)
    evaluator = YOLOEvaluator(args.detector_weight, conf=0.001, device=args.detector_device)
    manifest = load_json(args.manifest)
    conditions = [("clean", 0.0), ("gaussian", 0.01), ("gaussian", 0.03), ("gaussian", 0.05),
                  ("blur", 0.0), ("low_light", 0.0)]
    results = {}

    for t_text, cfg in manifest.items():
        T = int(t_text)
        fusion = ProgrammedNCAFusion(args.state_ch, args.hidden_ch, args.action_emb_dim,
                                     args.K, T, args.M).to(device).eval()
        load_weights(fusion, cfg["fusion_checkpoint"], device, strict=True)
        policy = ProgramPolicyNet(T, args.K, int(cfg.get("base_channels", 48))).to(device).eval()
        load_weights(policy, cfg["ppl_checkpoint"], device, strict=True)
        results[t_text] = {}
        for condition, sigma in conditions:
            predictions, targets = [], []
            generator = torch.Generator(device=device).manual_seed(args.seed)
            for batch in tqdm(loader, desc=f"T={T} {condition} {sigma}", leave=False):
                ir, vis = perturb(batch["ir"].to(device), batch["vis"].to(device), condition, sigma, generator)
                with torch.inference_mode():
                    fused = fusion(ir, vis, program=policy.decode(ir, vis))
                images = [tensor_to_uint8_gray(x) for x in fused]
                predictions.extend(evaluator.predict_batch(images))
                targets.extend(batch["targets"])
            key = f"gaussian_{sigma:.2f}" if condition == "gaussian" else condition
            results[t_text][key] = detection_map(predictions, targets)["mAP50_95"]

    for t_text in results:
        degraded = [v for k, v in results[t_text].items() if k != "clean"]
        results[t_text]["perturbed_average"] = float(np.mean(degraded))
    save_json(results, args.output)
    print(results)


if __name__ == "__main__":
    main()
