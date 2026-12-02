"""Evaluator-Guided Program Exploration (EPE).

Paper mapping: Method / Evaluator-Guided Program Exploration and Supplement /
Additional Details of EPE. Implements position-dependent bigram sampling,
elite selection, empirical updates with zero-count retention, cross-iteration
collection, and duplicate removal by maximum observed reward.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass
class EPEConfig:
    program_length: int = 8
    num_actions: int = 6
    candidates_per_iteration: int = 300
    iterations: int = 11
    elite_fraction: float = 0.2
    archive_size: int = 60
    search_mode: str = "bigram"  # uniform, independent, bigram


def initialize_bigram(base_step_probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    base = np.asarray(base_step_probabilities, dtype=np.float64)
    base = base / base.sum(axis=1, keepdims=True).clip(min=1e-12)
    t, k = base.shape
    q0 = base[0].copy()
    qtrans = np.empty((max(0, t - 1), k, k), dtype=np.float64)
    for step in range(1, t):
        qtrans[step - 1] = np.repeat(base[step][None, :], k, axis=0)
    return q0, qtrans


def sample_bigram(rng: np.random.Generator, q0: np.ndarray, qtrans: np.ndarray, n: int) -> np.ndarray:
    k = q0.shape[0]
    t = qtrans.shape[0] + 1
    programs = np.empty((n, t), dtype=np.int64)
    programs[:, 0] = rng.choice(k, size=n, p=q0)
    for step in range(1, t):
        for prev in range(k):
            indices = np.flatnonzero(programs[:, step - 1] == prev)
            if indices.size:
                programs[indices, step] = rng.choice(k, size=indices.size, p=qtrans[step - 1, prev])
    return programs


def sample_independent(rng: np.random.Generator, q: np.ndarray, n: int) -> np.ndarray:
    t, k = q.shape
    return np.stack([rng.choice(k, size=n, p=q[step]) for step in range(t)], axis=1)


def update_bigram_exact(
    elite: np.ndarray,
    previous_q0: np.ndarray,
    previous_qtrans: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact posterior update described in Sec. 3.3; absent rows are retained."""
    elite = np.asarray(elite, dtype=np.int64)
    e, t = elite.shape
    k = previous_q0.shape[0]
    counts0 = np.bincount(elite[:, 0], minlength=k).astype(np.float64)
    q0 = counts0 / float(e)
    qtrans = previous_qtrans.copy()
    for step in range(1, t):
        prev = elite[:, step - 1]
        cur = elite[:, step]
        for u in range(k):
            mask = prev == u
            count_u = int(mask.sum())
            if count_u == 0:
                continue
            counts = np.bincount(cur[mask], minlength=k).astype(np.float64)
            qtrans[step - 1, u] = counts / float(count_u)
    return q0, qtrans


def update_independent(elite: np.ndarray, num_actions: int) -> np.ndarray:
    e, t = elite.shape
    q = np.zeros((t, num_actions), dtype=np.float64)
    for step in range(t):
        q[step] = np.bincount(elite[:, step], minlength=num_actions) / float(e)
    return q


def deduplicate_archive(programs: list[list[int]], rewards: list[float], max_size: int) -> list[dict]:
    best: dict[tuple[int, ...], float] = {}
    for program, reward in zip(programs, rewards):
        key = tuple(int(x) for x in program)
        best[key] = max(float(reward), best.get(key, float("-inf")))
    ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)[:int(max_size)]
    return [{"program": list(program), "reward": float(reward)} for program, reward in ranked]


def explore_programs(
    base_step_probabilities: np.ndarray,
    evaluate_batch: Callable[[np.ndarray], np.ndarray],
    config: EPEConfig,
    seed: int = 123,
) -> dict:
    """
    Run per-sample EPE. `evaluate_batch` accepts [N,T] programs and returns [N] rewards.
    All evaluated sequences are retained before final de-duplication, as required by the paper.
    """
    t, k = np.asarray(base_step_probabilities).shape
    if t != config.program_length or k != config.num_actions:
        raise ValueError("Base-program shape does not match EPE configuration.")
    if config.search_mode not in {"uniform", "independent", "bigram"}:
        raise ValueError(f"Unknown search mode: {config.search_mode}")
    rng = np.random.default_rng(seed)
    q0, qtrans = initialize_bigram(base_step_probabilities)
    q_ind = np.asarray(base_step_probabilities, dtype=np.float64)
    q_ind = q_ind / q_ind.sum(axis=1, keepdims=True)

    all_programs: list[list[int]] = []
    all_rewards: list[float] = []
    trace: list[dict] = []
    elite_count = max(1, int(np.floor(config.candidates_per_iteration * config.elite_fraction)))

    for iteration in range(config.iterations):
        if config.search_mode == "uniform":
            programs = rng.integers(0, k, size=(config.candidates_per_iteration, t), dtype=np.int64)
        elif config.search_mode == "independent":
            programs = sample_independent(rng, q_ind, config.candidates_per_iteration)
        else:
            programs = sample_bigram(rng, q0, qtrans, config.candidates_per_iteration)

        rewards = np.asarray(evaluate_batch(programs), dtype=np.float64)
        if rewards.shape != (config.candidates_per_iteration,):
            raise ValueError("evaluate_batch must return one reward per candidate program.")
        order = np.argsort(-rewards)
        elite = programs[order[:elite_count]]  # duplicates intentionally retained
        elite_rewards = rewards[order[:elite_count]]

        if config.search_mode == "independent":
            q_ind = update_independent(elite, k)
        elif config.search_mode == "bigram":
            q0, qtrans = update_bigram_exact(elite, q0, qtrans)

        all_programs.extend(programs.tolist())
        all_rewards.extend(rewards.tolist())
        trace.append({
            "iteration": iteration + 1,
            "best_reward": float(rewards[order[0]]),
            "mean_reward": float(rewards.mean()),
            "std_reward": float(rewards.std(ddof=0)),
            "elite_mean_reward": float(elite_rewards.mean()),
            "elite_std_reward": float(elite_rewards.std(ddof=0)),
        })

    archive = deduplicate_archive(all_programs, all_rewards, config.archive_size)
    result = {
        "best_program": archive[0]["program"],
        "best_reward": archive[0]["reward"],
        "archive": archive,
        "trace": trace,
        "search": {
            "mode": config.search_mode,
            "iterations": config.iterations,
            "candidates_per_iteration": config.candidates_per_iteration,
            "elite_fraction": config.elite_fraction,
            "elite_count": elite_count,
            "archive_size": config.archive_size,
        },
    }
    if config.search_mode == "bigram":
        result["posterior"] = {"q0": q0.tolist(), "qtrans": qtrans.tolist()}
    elif config.search_mode == "independent":
        result["posterior"] = {"q": q_ind.tolist()}
    return result
