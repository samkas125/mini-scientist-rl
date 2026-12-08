"""Scientific behavioral metrics for active discovery trajectories."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from mini_scientist.oracle.version_space import VersionSpace


def ofat_rate(query_indices: Sequence[int], n_vars: int) -> float:
    """Return fraction of consecutive query pairs differing in exactly one variable bit."""
    if n_vars < 1:
        raise ValueError(f"n_vars must be >= 1, got {n_vars}")
    if len(query_indices) < 2:
        return 0.0
    domain_mask = (1 << n_vars) - 1
    ofat_count = 0
    total_pairs = len(query_indices) - 1
    for i in range(1, len(query_indices)):
        diff = (int(query_indices[i - 1]) ^ int(query_indices[i])) & domain_mask
        if diff.bit_count() == 1:
            ofat_count += 1
    return ofat_count / total_pairs


def duplicate_query_rate(query_indices: Sequence[int]) -> float:
    """Return ``(len(q) - len(set(q))) / len(q)`` (``0.0`` if empty)."""
    total = len(query_indices)
    if total == 0:
        return 0.0
    return (total - len(set(query_indices))) / total


def active_variable_focus(
    query_indices: Sequence[int],
    active_vars: Sequence[int],
    n_vars: int,
) -> float:
    """Return fraction of consecutive bit flips occurring on ``active_vars``."""
    if n_vars < 1:
        raise ValueError(f"n_vars must be >= 1, got {n_vars}")
    if len(query_indices) < 2:
        return 0.0

    domain_mask = (1 << n_vars) - 1
    active_mask = 0
    for var_idx in active_vars:
        if 0 <= var_idx < n_vars:
            active_mask |= 1 << var_idx

    total_flips = 0
    active_flips = 0
    for i in range(1, len(query_indices)):
        diff = (int(query_indices[i - 1]) ^ int(query_indices[i])) & domain_mask
        total_flips += diff.bit_count()
        active_flips += (diff & active_mask).bit_count()

    if total_flips == 0:
        return 0.0
    return active_flips / total_flips


def noise_replication_rate(query_indices: Sequence[int], outputs: Sequence[int]) -> float:
    """Return fraction of queries that replicate a previously queried input."""
    del outputs  # Kept in signature for trajectory parity / future observation-conditioned metrics.
    total = len(query_indices)
    if total == 0:
        return 0.0
    seen: set[int] = set()
    replications = 0
    for q in query_indices:
        q_int = int(q)
        if q_int in seen:
            replications += 1
        else:
            seen.add(q_int)
    return replications / total


def evaluate_trajectory_info_gain(
    query_indices: Sequence[int],
    outputs: Sequence[int],
    n_vars: int,
    k_active: int,
    gt_bits: np.ndarray | None = None,
    noise_rate: float = 0.0,
    sample_size: int = 4096,
) -> dict[str, Any]:
    """Replay ``(query_indices, outputs)`` through ``VersionSpace`` and track IG metrics."""
    if len(query_indices) != len(outputs):
        raise ValueError(
            f"query_indices ({len(query_indices)}) and outputs ({len(outputs)}) must match in length"
        )

    vs = VersionSpace(
        n_vars=n_vars,
        k_active=k_active,
        noise_rate=noise_rate,
        sample_size=sample_size,
        gt_bits=gt_bits,
    )

    entropy_curve: list[float] = [vs.entropy()]
    ig_per_step: list[float] = []
    splitting_scores: list[float] = []

    for x_idx, y in zip(query_indices, outputs, strict=True):
        p_t = vs.query_split_prob(int(x_idx))
        splitting_scores.append(min(p_t, 1.0 - p_t))
        ig = vs.update(int(x_idx), int(y))
        ig_per_step.append(ig)
        entropy_curve.append(vs.entropy())

    mean_bits_per_query = sum(ig_per_step) / len(ig_per_step) if ig_per_step else 0.0
    mean_splitting_score = sum(splitting_scores) / len(splitting_scores) if splitting_scores else 0.0

    return {
        "entropy_curve": entropy_curve,
        "ig_per_step": ig_per_step,
        "splitting_scores": splitting_scores,
        "mean_bits_per_query": float(mean_bits_per_query),
        "mean_splitting_score": float(mean_splitting_score),
    }


def _extract_field(ep: Mapping[str, Any] | Any, key: str, default: Any = 0.0) -> Any:
    if isinstance(ep, Mapping):
        return ep.get(key, default)
    return getattr(ep, key, default)


def aggregate_eval_metrics(episodes: Sequence[Mapping[str, Any] | Any]) -> dict[str, float]:
    """Aggregate accuracy, efficiency, and scientific behavior metrics across episodes."""
    metric_keys = (
        "pass_at_1",
        "mean_queries",
        "mean_queries_solved",
        "mean_reward",
        "mean_bits_per_query",
        "ofat_rate",
        "duplicate_rate",
        "active_focus",
        "splitting_score",
        "noise_replication_rate",
        "valid_syntax_rate",
    )
    if not episodes:
        return {k: 0.0 for k in metric_keys}

    n = len(episodes)
    solved_queries = [
        float(_extract_field(ep, "queries_used", 0))
        for ep in episodes
        if bool(_extract_field(ep, "exact_match", False))
    ]
    n_solved = len(solved_queries)

    def _mean(key: str, alt_key: str | None = None) -> float:
        total = 0.0
        for ep in episodes:
            val = _extract_field(ep, key, None)
            if val is None and alt_key is not None:
                val = _extract_field(ep, alt_key, 0.0)
            total += float(0.0 if val is None else val)
        return total / n

    return {
        "pass_at_1": n_solved / n,
        "mean_queries": _mean("queries_used"),
        "mean_queries_solved": (sum(solved_queries) / n_solved) if n_solved > 0 else 0.0,
        "mean_reward": _mean("reward"),
        "mean_bits_per_query": _mean("mean_bits_per_query"),
        "ofat_rate": _mean("ofat_rate"),
        "duplicate_rate": _mean("duplicate_rate"),
        "active_focus": _mean("active_focus"),
        "splitting_score": _mean("mean_splitting_score", alt_key="splitting_score"),
        "noise_replication_rate": _mean("noise_replication_rate"),
        "valid_syntax_rate": sum(
            1.0 for ep in episodes if bool(_extract_field(ep, "valid_syntax", True))
        )
        / n,
    }
