"""Complete utilities used by the reproduction package."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path: str | os.PathLike[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: str | os.PathLike[str]) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_device(device: str) -> torch.device:
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def count_parameters(module: torch.nn.Module, trainable_only: bool = False) -> int:
    return sum(
        p.numel() for p in module.parameters()
        if (p.requires_grad or not trainable_only)
    )


def unwrap_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model", "model_state_dict", "fusion", "policy"):
            value = ckpt.get(key)
            if isinstance(value, dict) and value:
                return value
    if not isinstance(ckpt, dict):
        raise TypeError("Checkpoint does not contain a state dictionary.")
    return ckpt


def load_weights(
    module: torch.nn.Module,
    path: str | os.PathLike[str],
    device: torch.device | str = "cpu",
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    ckpt = torch.load(path, map_location=device)
    state = unwrap_state_dict(ckpt)
    # Allow checkpoints saved by DistributedDataParallel.
    if state and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    result = module.load_state_dict(state, strict=strict)
    return list(result.missing_keys), list(result.unexpected_keys)


def tensor_to_uint8_gray(x: torch.Tensor) -> np.ndarray:
    x = x.detach().float().squeeze().clamp(0, 1).cpu().numpy()
    return np.rint(x * 255.0).astype(np.uint8)


def chunks(seq: list[Any], size: int) -> Iterable[list[Any]]:
    size = max(1, int(size))
    for i in range(0, len(seq), size):
        yield seq[i:i + size]
