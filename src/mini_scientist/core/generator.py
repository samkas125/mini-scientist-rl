"""Procedural non-degenerate Boolean circuit generator."""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass

from mini_scientist.core.parser import ParseError, parse_boolean_expr
from mini_scientist.core.truth_table import (
    active_variables,
    bits_to_hex,
    canonical_hash,
    eval_expr_bits,
    output_balance,
    p_equivalence_hash,
    subtable_to_expr,
)

_GATES: tuple[str, str, str] = ("&", "|", "^")


@dataclass(frozen=True)
class TierConfig:
    """Configuration for a difficulty tier of Boolean circuit discovery."""

    name: str
    n_vars: int
    k_active: int
    max_depth: int
    budget: int
    noise_rate: float = 0.0
    balance_min: float = 0.125
    balance_max: float = 0.875
    gate_probs: tuple[float, float, float] = (0.40, 0.35, 0.25)


TIER_CONFIGS: dict[str, TierConfig] = {
    "easy": TierConfig(
        name="easy",
        n_vars=4,
        k_active=2,
        max_depth=2,
        budget=8,
        noise_rate=0.0,
    ),
    "medium": TierConfig(
        name="medium",
        n_vars=6,
        k_active=3,
        max_depth=3,
        budget=14,
        noise_rate=0.0,
    ),
    "hard": TierConfig(
        name="hard",
        n_vars=8,
        k_active=4,
        max_depth=4,
        budget=22,
        noise_rate=0.0,
    ),
    "ood_scale": TierConfig(
        name="ood_scale",
        n_vars=10,
        k_active=4,
        max_depth=4,
        budget=28,
        noise_rate=0.0,
    ),
    "ood_noisy": TierConfig(
        name="ood_noisy",
        n_vars=6,
        k_active=3,
        max_depth=3,
        budget=24,
        noise_rate=0.10,
    ),
}


@dataclass(frozen=True)
class GeneratedCircuit:
    """A validated, non-degenerate generated Boolean circuit instance."""

    instance_id: str
    tier: str
    n_vars: int
    k_active: int
    budget: int
    noise_rate: float
    expr: str
    active_vars: tuple[int, ...]
    bits_hex: str
    canonical_hash: str
    p_equiv_hash: str
    balance: float
    seed: int


def deterministic_seed(split: str, tier: str, idx: int) -> int:
    """Return a reproducible 64-bit integer seed from ``(split, tier, idx)``."""
    payload = f"{split}:{tier}:{idx}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def _validate_tier_config(tier_cfg: TierConfig) -> None:
    if tier_cfg.n_vars < 1:
        raise ValueError(f"n_vars must be >= 1, got {tier_cfg.n_vars}")
    if not (1 <= tier_cfg.k_active <= tier_cfg.n_vars):
        raise ValueError(
            f"k_active={tier_cfg.k_active} must be in [1, n_vars={tier_cfg.n_vars}]"
        )
    if tier_cfg.max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {tier_cfg.max_depth}")
    if not (0.0 < tier_cfg.balance_min <= tier_cfg.balance_max < 1.0):
        raise ValueError(
            f"Invalid balance bounds [{tier_cfg.balance_min}, {tier_cfg.balance_max}]"
        )
    if len(tier_cfg.gate_probs) != 3 or sum(tier_cfg.gate_probs) <= 0.0:
        raise ValueError(f"Invalid gate_probs={tier_cfg.gate_probs}")


def _build_skeleton(
    depth: int,
    target_depth: int,
    rng: random.Random,
    gate_probs: tuple[float, float, float],
) -> tuple[str, object, object] | None:
    """Build a random binary operator tree skeleton of depth at most ``target_depth``."""
    if depth >= target_depth:
        return None
    if depth == 0 or rng.random() < 0.72:
        op = rng.choices(_GATES, weights=gate_probs, k=1)[0]
        left = _build_skeleton(depth + 1, target_depth, rng, gate_probs)
        right = _build_skeleton(depth + 1, target_depth, rng, gate_probs)
        return (op, left, right)
    return None


def _count_leaves(node: tuple[str, object, object] | None) -> int:
    if node is None:
        return 1
    _, left, right = node
    return _count_leaves(left) + _count_leaves(right)  # type: ignore[arg-type]


def _render_skeleton(
    node: tuple[str, object, object] | None,
    leaf_iter: list[str],
    idx: list[int],
) -> tuple[str, bool]:
    """Render a tree skeleton into a parenthesized expression string."""
    if node is None:
        pos = idx[0]
        idx[0] = pos + 1
        return leaf_iter[pos], True
    op, left, right = node
    left_s, left_atom = _render_skeleton(left, leaf_iter, idx)  # type: ignore[arg-type]
    right_s, right_atom = _render_skeleton(right, leaf_iter, idx)  # type: ignore[arg-type]
    left_part = left_s if left_atom else f"({left_s})"
    right_part = right_s if right_atom else f"({right_s})"
    return f"{left_part} {op} {right_part}", False


def _sample_tree_expr(
    active_vars: tuple[int, ...],
    max_depth: int,
    gate_probs: tuple[float, float, float],
    rng: random.Random,
) -> str | None:
    """Sample one random expression tree covering all ``active_vars``."""
    k_active = len(active_vars)
    min_depth = 1 if k_active <= 2 else (k_active - 1).bit_length()
    effective_min = min(min_depth, max_depth)
    target_depth = rng.randint(effective_min, max_depth)

    skeleton = _build_skeleton(0, target_depth, rng, gate_probs)
    n_leaves = _count_leaves(skeleton)
    if n_leaves < k_active:
        return None

    leaf_vars = list(active_vars)
    if n_leaves > k_active:
        leaf_vars.extend(rng.choice(active_vars) for _ in range(n_leaves - k_active))
    rng.shuffle(leaf_vars)

    leaves = [
        f"~x{v}" if rng.random() < 0.40 else f"x{v}"
        for v in leaf_vars
    ]
    expr, _ = _render_skeleton(skeleton, leaves, [0])
    return expr


def _validate_candidate(
    expr: str,
    tier_cfg: TierConfig,
    active_vars: tuple[int, ...],
    seed: int,
    instance_id: str,
) -> GeneratedCircuit | None:
    """Return ``GeneratedCircuit`` if ``expr`` passes syntax and non-degeneracy filters."""
    try:
        parse_boolean_expr(expr, tier_cfg.n_vars)
    except ParseError:
        return None

    bits = eval_expr_bits(expr, tier_cfg.n_vars)
    balance = output_balance(bits, tier_cfg.n_vars)
    if not (0.0 < balance < 1.0):
        return None
    if not (tier_cfg.balance_min <= balance <= tier_cfg.balance_max):
        return None

    if active_variables(bits, tier_cfg.n_vars) != list(active_vars):
        return None

    return GeneratedCircuit(
        instance_id=instance_id,
        tier=tier_cfg.name,
        n_vars=tier_cfg.n_vars,
        k_active=tier_cfg.k_active,
        budget=tier_cfg.budget,
        noise_rate=tier_cfg.noise_rate,
        expr=expr,
        active_vars=active_vars,
        bits_hex=bits_to_hex(bits),
        canonical_hash=canonical_hash(bits, tier_cfg.n_vars),
        p_equiv_hash=p_equivalence_hash(bits, tier_cfg.n_vars),
        balance=balance,
        seed=seed,
    )


def _fallback_subtable_circuit(
    tier_cfg: TierConfig,
    active_vars: tuple[int, ...],
    seed: int,
    instance_id: str,
    rng: random.Random,
    max_fallback_attempts: int = 500,
) -> GeneratedCircuit | None:
    """Synthesize a non-degenerate circuit via balanced random subtable conversion."""
    k = len(active_vars)
    n_sub = 1 << k
    min_ones = max(1, math.ceil(tier_cfg.balance_min * n_sub))
    max_ones = min(n_sub - 1, math.floor(tier_cfg.balance_max * n_sub))
    if min_ones > max_ones:
        return None

    indices = list(range(n_sub))
    for _ in range(max_fallback_attempts):
        n_ones = rng.randint(min_ones, max_ones)
        chosen = rng.sample(indices, n_ones)
        sub_bits = 0
        for idx in chosen:
            sub_bits |= 1 << idx
        expr = subtable_to_expr(sub_bits, active_vars)
        circuit = _validate_candidate(expr, tier_cfg, active_vars, seed, instance_id)
        if circuit is not None:
            return circuit
    return None


def generate_circuit(
    tier_cfg: TierConfig,
    seed: int,
    instance_id: str = "",
    max_attempts: int = 500,
) -> GeneratedCircuit:
    """Generate a deterministic, non-degenerate Boolean circuit for ``tier_cfg``."""
    _validate_tier_config(tier_cfg)
    rng = random.Random(seed)
    active_vars = tuple(sorted(rng.sample(range(tier_cfg.n_vars), tier_cfg.k_active)))

    for _ in range(max_attempts):
        expr = _sample_tree_expr(active_vars, tier_cfg.max_depth, tier_cfg.gate_probs, rng)
        if expr is None:
            continue
        circuit = _validate_candidate(expr, tier_cfg, active_vars, seed, instance_id)
        if circuit is not None:
            return circuit

    fallback = _fallback_subtable_circuit(tier_cfg, active_vars, seed, instance_id, rng)
    if fallback is not None:
        return fallback

    raise RuntimeError(
        f"Failed to generate non-degenerate circuit for tier={tier_cfg.name!r} "
        f"after {max_attempts} attempts (seed={seed})"
    )
