#!/usr/bin/env python3
"""Profile the online parameter count and computation of TGF-PNCA.

This is the ``scripts/`` entry point corresponding to the root-level
``compute_efficiency.py``. The manuscript reports GFLOPs using one
multiply-accumulate (MAC) as one reported floating-point operation.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tgfpnca.model import ProgrammedNCAFusion
from tgfpnca.policy import ProgramPolicyNet
from tgfpnca.utils import count_parameters, save_json


def count_macs(model: torch.nn.Module, inputs: Sequence[object]) -> int:
    """Count Conv2d/Linear multiply-accumulate operations with forward hooks."""
    macs = 0
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def hook(module: torch.nn.Module, args: tuple[object, ...], output: object) -> None:
        nonlocal macs
        if isinstance(module, torch.nn.Conv2d):
            if not isinstance(output, torch.Tensor) or output.ndim != 4:
                raise RuntimeError("Unexpected Conv2d output while profiling.")
            batch, out_ch, height, width = output.shape
            kernel_h, kernel_w = module.kernel_size
            macs += (
                batch
                * out_ch
                * height
                * width
                * (module.in_channels // module.groups)
                * kernel_h
                * kernel_w
            )
        elif isinstance(module, torch.nn.Linear):
            if not args or not isinstance(args[0], torch.Tensor):
                raise RuntimeError("Unexpected Linear input while profiling.")
            input_tensor = args[0]
            vectors = input_tensor.numel() // input_tensor.shape[-1]
            macs += vectors * module.in_features * module.out_features

    for module in model.modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            handles.append(module.register_forward_hook(hook))

    try:
        with torch.inference_mode():
            model(*inputs)
    finally:
        for handle in handles:
            handle.remove()

    return int(macs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Report the parameter count and online GFLOPs used in the paper. "
            "One MAC is counted as one reported FLOP."
        )
    )
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--state_ch", type=int, default=32)
    parser.add_argument("--hidden_ch", type=int, default=64)
    parser.add_argument("--action_emb_dim", type=int, default=24)
    parser.add_argument("--K", type=int, default=6)
    parser.add_argument("--T", type=int, default=8)
    parser.add_argument("--M", type=int, default=4)
    parser.add_argument("--ppl_base_channels", type=int, default=48)
    parser.add_argument("--output", default="efficiency.json")
    args = parser.parse_args()

    fusion = ProgrammedNCAFusion(
        args.state_ch,
        args.hidden_ch,
        args.action_emb_dim,
        args.K,
        args.T,
        args.M,
    ).eval()
    policy = ProgramPolicyNet(args.T, args.K, args.ppl_base_channels).eval()

    ir = torch.rand(1, 1, args.resolution, args.resolution)
    vis = torch.rand_like(ir)
    program = torch.arange(args.T, dtype=torch.long) % args.K

    fusion_macs = count_macs(fusion, (ir, vis, program, None, False))
    policy_macs = count_macs(policy, (ir, vis))
    total_macs = fusion_macs + policy_macs

    result = {
        "resolution": [args.resolution, args.resolution],
        "fusion_parameters_M": count_parameters(fusion) / 1e6,
        "ppl_parameters_M": count_parameters(policy) / 1e6,
        "complete_online_parameters_M": (
            count_parameters(fusion) + count_parameters(policy)
        )
        / 1e6,
        "fusion_GFLOPs": fusion_macs / 1e9,
        "ppl_GFLOPs": policy_macs / 1e9,
        "complete_online_GFLOPs": total_macs / 1e9,
        "manuscript_compute_value": total_macs / 1e9,
        "manuscript_compute_unit": "GFLOPs",
        "fusion_GFLOPs_two_ops_per_mac": 2.0 * fusion_macs / 1e9,
        "ppl_GFLOPs_two_ops_per_mac": 2.0 * policy_macs / 1e9,
        "complete_online_GFLOPs_two_ops_per_mac": 2.0 * total_macs / 1e9,
        "counted_modules": ["torch.nn.Conv2d", "torch.nn.Linear"],
        "excluded_operations": [
            "normalization",
            "activation",
            "pooling",
            "softmax",
            "indexing",
            "other element-wise operations",
        ],
        "counting_convention": (
            "The manuscript reports GFLOPs using one multiply-accumulate "
            "as one reported FLOP, matching the convention used by the "
            "released profiler. The *_two_ops_per_mac fields are included "
            "only as a reference for the alternative convention."
        ),
    }

    save_json(result, args.output)
    print(result)


if __name__ == "__main__":
    main()
