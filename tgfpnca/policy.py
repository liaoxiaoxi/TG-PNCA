"""Program Policy Learning (PPL).

Paper mapping: Method / Program Policy Learning. Implements the image-
conditioned program predictor, reward-weighted step targets, best-program
anchoring, and entropy-regularized training objective.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ProgramPolicyNet(nn.Module):
    """Image-conditioned PPL predictor with input Cat(IR, VIS, VIS-IR)."""

    def __init__(self, program_length: int = 8, num_actions: int = 6, base_channels: int = 48):
        super().__init__()
        self.T = int(program_length)
        self.K = int(num_actions)
        c = int(base_channels)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, c, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c, 2 * c, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(2 * c, 2 * c, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(2 * c, 4 * c, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(4 * c, 4 * c, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * c * 4 * 4, 8 * c),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(8 * c, self.T * self.K),
        )

    def forward(self, ir: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
        x = torch.cat([ir, vis, vis - ir], dim=1)
        return self.head(self.pool(self.encoder(x))).view(ir.shape[0], self.T, self.K)

    @torch.no_grad()
    def decode(self, ir: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
        return torch.argmax(self.forward(ir, vis), dim=-1)


def reward_weighted_target(archive: list[dict], program_length: int, num_actions: int, max_programs: int = 60):
    """Reward-weighted target in Eq. (5) of the main paper; no temperature is used."""
    dedup: dict[tuple[int, ...], float] = {}
    for item in archive:
        program = tuple(int(x) for x in item["program"])
        if len(program) != program_length:
            continue
        reward = float(item["reward"])
        dedup[program] = max(reward, dedup.get(program, float("-inf")))
    ranked = sorted(dedup.items(), key=lambda x: x[1], reverse=True)[:max_programs]
    if not ranked:
        q = torch.full((program_length, num_actions), 1.0 / num_actions)
        best = torch.zeros(program_length, dtype=torch.long)
        return q, best, []

    rewards = torch.tensor([x[1] for x in ranked], dtype=torch.float32)
    weights = torch.softmax(rewards, dim=0)  # subtracting max is internal and mathematically equivalent
    q = torch.zeros((program_length, num_actions), dtype=torch.float32)
    for weight, (program, _) in zip(weights, ranked):
        for t, action in enumerate(program):
            q[t, action] += weight
    best = torch.tensor(ranked[0][0], dtype=torch.long)
    retained = [{"program": list(p), "reward": float(r)} for p, r in ranked]
    return q, best, retained


def ppl_loss(
    logits: torch.Tensor,
    soft_target: torch.Tensor,
    best_program: torch.Tensor,
    lambda_soft: float = 1.0,
    lambda_best: float = 0.5,
    lambda_ent: float = 0.01,
) -> tuple[torch.Tensor, dict[str, float]]:
    logp = torch.log_softmax(logits, dim=-1)
    p = torch.exp(logp)
    soft = -(soft_target * logp).sum(dim=-1).mean()
    best = torch.nn.functional.nll_loss(logp.reshape(-1, logits.shape[-1]), best_program.reshape(-1))
    entropy = -(p * logp).sum(dim=-1).mean()
    loss = lambda_soft * soft + lambda_best * best + lambda_ent * entropy
    return loss, {"soft": float(soft.detach()), "best": float(best.detach()), "entropy": float(entropy.detach())}
