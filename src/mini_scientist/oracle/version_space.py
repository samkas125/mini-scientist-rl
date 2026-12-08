"""Bayesian version-space tracking and greedy information-gain oracle."""

from __future__ import annotations

import json
import math
import random
from functools import lru_cache
from itertools import combinations
from typing import Any

import numpy as np

from mini_scientist.core.truth_table import (
    index_to_inputs,
    restrict_to_active,
    subtable_to_expr,
)
from mini_scientist.env.bool_lab_env import BoolLabEnv, EpisodeConfig

_MAX_ENUMERATED_COMBINATIONS = 1_000_000


def _binary_entropy(p: float) -> float:
    """Return binary Shannon entropy ``H_2(p)`` in bits."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _is_nondegenerate_subtable(sub_bits: int, k_active: int) -> bool:
    """Return True iff every variable in ``0..k_active-1`` has strictly positive influence."""
    n_sub = 1 << k_active
    for var_pos in range(k_active):
        shift = 1 << var_pos
        even_mask = 0
        for s in range(n_sub):
            if not ((s >> var_pos) & 1):
                even_mask |= 1 << s
        if ((sub_bits ^ (sub_bits >> shift)) & even_mask) == 0:
            return False
    return True


def _nondegenerate_subtable_masks(k_active: int) -> tuple[tuple[int, int], ...]:
    """Return ``(shift, even_mask)`` pairs for fast non-degeneracy checks on ``2**k_active`` bits."""
    n_sub = 1 << k_active
    masks: list[tuple[int, int]] = []
    for var_pos in range(k_active):
        shift = 1 << var_pos
        even_mask = 0
        for s in range(n_sub):
            if not ((s >> var_pos) & 1):
                even_mask |= 1 << s
        masks.append((shift, even_mask))
    return tuple(masks)


def _expand_subtables_to_u64(
    n_vars: int,
    active_vars: tuple[int, ...],
    sub_bits_list: list[int],
) -> np.ndarray:
    """Expand ``sub_bits_list`` over ``active_vars`` into ``(M, W)`` little-endian ``uint64``."""
    n_inputs = 1 << n_vars
    n_words = max(1, n_inputs // 64)
    padded_bits = n_words * 64

    x_idx = np.arange(n_inputs, dtype=np.int64)
    sub_idx = np.zeros(n_inputs, dtype=np.int64)
    for j, var_idx in enumerate(active_vars):
        sub_idx |= ((x_idx >> var_idx) & 1) << j

    sub_arr = np.asarray(sub_bits_list, dtype=np.int64)
    bit_mat = ((sub_arr[:, None] >> sub_idx[None, :]) & 1).astype(np.uint8)
    if padded_bits > n_inputs:
        pad = np.zeros((len(sub_bits_list), padded_bits - n_inputs), dtype=np.uint8)
        bit_mat = np.hstack((bit_mat, pad))

    packed = np.packbits(bit_mat, axis=1, bitorder="little")
    return packed.view("<u8").astype(np.uint64, copy=False)


@lru_cache(maxsize=16)
def enumerate_k_juntas(
    n_vars: int,
    k_active: int,
    min_balance: float = 0.125,
    max_balance: float = 0.875,
) -> tuple[np.ndarray, list[tuple[tuple[int, ...], int]]]:
    """Enumerate all non-degenerate ``k_active``-juntas over ``n_vars`` within balance bounds.

    Returns ``(tables_u64, metadata)`` where ``tables_u64`` is a read-only ``uint64``
    array of shape ``(H, W)`` and ``metadata`` is ``[(active_vars_tuple, sub_bits_int), ...]``.
    """
    if n_vars < 1 or n_vars > 8:
        raise ValueError(f"enumerate_k_juntas requires 1 <= n_vars <= 8, got {n_vars}")
    if k_active < 1 or k_active > min(3, n_vars):
        raise ValueError(
            f"enumerate_k_juntas requires 1 <= k_active <= min(3, n_vars), got {k_active}"
        )
    total_raw = math.comb(n_vars, k_active) * (1 << (1 << k_active))
    if total_raw > _MAX_ENUMERATED_COMBINATIONS:
        raise ValueError(
            f"Hypothesis space too large for exact enumeration ({total_raw} > {_MAX_ENUMERATED_COMBINATIONS})"
        )

    n_sub = 1 << k_active
    masks = _nondegenerate_subtable_masks(k_active)
    valid_subs: list[int] = []

    for sub_bits in range(1, (1 << n_sub) - 1):
        bal = sub_bits.bit_count() / n_sub
        if not (min_balance <= bal <= max_balance):
            continue
        if all(((sub_bits ^ (sub_bits >> shift)) & even_mask) != 0 for shift, even_mask in masks):
            valid_subs.append(sub_bits)

    n_words = max(1, (1 << n_vars) // 64)
    if not valid_subs:
        empty = np.zeros((0, n_words), dtype=np.uint64)
        empty.setflags(write=False)
        return empty, []

    chunks: list[np.ndarray] = []
    metadata: list[tuple[tuple[int, ...], int]] = []

    for active_vars in combinations(range(n_vars), k_active):
        chunks.append(_expand_subtables_to_u64(n_vars, active_vars, valid_subs))
        for sub_bits in valid_subs:
            metadata.append((active_vars, sub_bits))

    tables_u64 = np.vstack(chunks)
    tables_u64.setflags(write=False)
    return tables_u64, metadata


def _sample_k_juntas(
    n_vars: int,
    k_active: int,
    sample_size: int,
    seed: int,
    min_balance: float = 0.125,
    max_balance: float = 0.875,
    gt_bits: np.ndarray | None = None,
) -> tuple[np.ndarray, list[tuple[tuple[int, ...], int]]]:
    """Deterministically sample up to ``sample_size`` unique non-degenerate ``k_active``-juntas."""
    rng = random.Random(seed)
    n_sub = 1 << k_active
    min_ones = max(1, math.ceil(min_balance * n_sub))
    max_ones = min(n_sub - 1, math.floor(max_balance * n_sub))
    masks = _nondegenerate_subtable_masks(k_active)
    sub_indices = list(range(n_sub))
    var_range = list(range(n_vars))

    seen: set[tuple[tuple[int, ...], int]] = set()
    by_active: dict[tuple[int, ...], list[int]] = {}
    ordered_pairs: list[tuple[tuple[int, ...], int]] = []

    max_attempts = max(sample_size * 20, 10_000)
    consecutive_misses = 0

    for _ in range(max_attempts):
        if len(ordered_pairs) >= sample_size or consecutive_misses >= 5_000:
            break
        active_vars = tuple(sorted(rng.sample(var_range, k_active)))
        n_ones = rng.randint(min_ones, max_ones)
        sub_bits = 0
        for pos in rng.sample(sub_indices, n_ones):
            sub_bits |= 1 << pos

        if not all(((sub_bits ^ (sub_bits >> shift)) & even_mask) != 0 for shift, even_mask in masks):
            consecutive_misses += 1
            continue

        key = (active_vars, sub_bits)
        if key in seen:
            consecutive_misses += 1
            continue

        seen.add(key)
        ordered_pairs.append(key)
        by_active.setdefault(active_vars, []).append(sub_bits)
        consecutive_misses = 0

    if gt_bits is not None:
        gt_active_list, gt_sub = restrict_to_active(gt_bits, n_vars)
        gt_key = (tuple(gt_active_list), gt_sub)
        if gt_key not in seen:
            if ordered_pairs:
                removed_active, removed_sub = ordered_pairs.pop()
                seen.discard((removed_active, removed_sub))
                by_active[removed_active].remove(removed_sub)
                if not by_active[removed_active]:
                    del by_active[removed_active]
            seen.add(gt_key)
            ordered_pairs.append(gt_key)
            by_active.setdefault(gt_key[0], []).append(gt_sub)

    n_words = max(1, (1 << n_vars) // 64)
    if not ordered_pairs:
        empty = np.zeros((0, n_words), dtype=np.uint64)
        return empty, []

    chunks: list[np.ndarray] = []
    metadata: list[tuple[tuple[int, ...], int]] = []
    for active_vars, sub_list in by_active.items():
        chunks.append(_expand_subtables_to_u64(n_vars, active_vars, sub_list))
        for sub_bits in sub_list:
            metadata.append((active_vars, sub_bits))

    return np.vstack(chunks), metadata


class VersionSpace:
    """Exact (or sampled) Bayesian version-space tracker over ``k_active``-juntas."""

    def __init__(
        self,
        n_vars: int,
        k_active: int,
        noise_rate: float = 0.0,
        sample_size: int = 4096,
        seed: int = 0,
        gt_bits: np.ndarray | None = None,
        min_balance: float = 0.125,
        max_balance: float = 0.875,
    ) -> None:
        if n_vars < 1:
            raise ValueError(f"n_vars must be >= 1, got {n_vars}")
        if not (1 <= k_active <= n_vars):
            raise ValueError(f"k_active={k_active} must be in [1, {n_vars}]")
        if not (0.0 <= noise_rate < 0.5):
            raise ValueError(f"noise_rate must be in [0.0, 0.5), got {noise_rate}")

        self.n_vars = n_vars
        self.k_active = k_active
        self.noise_rate = float(noise_rate)
        self.sample_size = sample_size
        self.seed = seed
        self.n_inputs = 1 << n_vars

        if n_vars <= 6 and k_active <= 3:
            self.is_exact = True
            tables_u64, metadata = enumerate_k_juntas(
                n_vars,
                k_active,
                min_balance=min_balance,
                max_balance=max_balance,
            )
            self.tables_u64 = tables_u64
            self.metadata = metadata
        else:
            self.is_exact = False
            self.tables_u64, self.metadata = _sample_k_juntas(
                n_vars=n_vars,
                k_active=k_active,
                sample_size=sample_size,
                seed=seed,
                min_balance=min_balance,
                max_balance=max_balance,
                gt_bits=gt_bits,
            )

        n_hypotheses = len(self.metadata)
        if n_hypotheses == 0:
            raise RuntimeError(
                f"VersionSpace has 0 hypotheses for n_vars={n_vars}, k_active={k_active}"
            )

        unpacked = np.unpackbits(
            np.asarray(self.tables_u64, dtype="<u8").view(np.uint8),
            axis=1,
            bitorder="little",
        )
        self._bit_matrix: np.ndarray = unpacked[:, : self.n_inputs]

        self.alive: np.ndarray = np.ones(n_hypotheses, dtype=bool)
        self.log_weights: np.ndarray = np.zeros(n_hypotheses, dtype=np.float64)
        self.probs: np.ndarray = np.full(n_hypotheses, 1.0 / n_hypotheses, dtype=np.float64)

    def size(self) -> int:
        """Return number of alive hypotheses (deterministic) or effective support (noisy)."""
        if self.noise_rate == 0.0:
            return int(self.alive.sum())
        return int((self.probs > 1e-12).sum())

    def entropy(self) -> float:
        """Return Shannon entropy of the posterior over hypotheses in bits."""
        if self.noise_rate == 0.0:
            n_alive = int(self.alive.sum())
            return math.log2(n_alive) if n_alive > 1 else 0.0
        pos = self.probs[self.probs > 0.0]
        if len(pos) <= 1:
            return 0.0
        return float(-np.sum(pos * np.log2(pos)))

    def max_posterior_prob(self) -> float:
        """Return the maximum posterior probability across all hypotheses."""
        if self.noise_rate == 0.0:
            n_alive = int(self.alive.sum())
            return 1.0 / n_alive if n_alive > 0 else 0.0
        return float(self.probs.max())

    def _split_prob_vector(self) -> np.ndarray:
        """Return vector of ``P(h(x) == 1)`` across all ``2**n_vars`` inputs."""
        if self.noise_rate == 0.0:
            n_alive = int(self.alive.sum())
            if n_alive == 0:
                return np.zeros(self.n_inputs, dtype=np.float64)
            counts = self._bit_matrix[self.alive].sum(axis=0, dtype=np.float64)
            return counts / float(n_alive)

        support = self.probs > 1e-12
        if not np.any(support):
            return np.zeros(self.n_inputs, dtype=np.float64)
        return self.probs[support] @ self._bit_matrix[support].astype(np.float64)

    def query_split_prob(self, x_idx: int) -> float:
        """Return posterior probability that a hypothesis outputs ``1`` at ``x_idx``."""
        if self.noise_rate == 0.0:
            n_alive = int(self.alive.sum())
            if n_alive == 0:
                return 0.0
            return float(self._bit_matrix[self.alive, x_idx].mean())
        return float(np.dot(self.probs, self._bit_matrix[:, x_idx]))

    def query_info_gain(self, x_idx: int) -> float:
        """Return expected mutual information ``I(H; Y | x = x_idx)`` in bits."""
        p = self.query_split_prob(x_idx)
        if self.noise_rate == 0.0:
            return _binary_entropy(p)
        eps = self.noise_rate
        p_obs = p * (1.0 - eps) + (1.0 - p) * eps
        return max(0.0, _binary_entropy(p_obs) - _binary_entropy(eps))

    def best_query(self, exclude_indices: set[int] | None = None) -> tuple[int, float]:
        """Return ``(best_x_idx, expected_ig)`` maximizing information gain across all inputs."""
        p_vec = self._split_prob_vector()
        eps = self.noise_rate
        p_obs = p_vec if eps == 0.0 else p_vec * (1.0 - eps) + (1.0 - p_vec) * eps

        valid = (p_obs > 0.0) & (p_obs < 1.0)
        safe_p = np.where(valid, p_obs, 0.5)
        h_obs = np.where(
            valid,
            -(safe_p * np.log2(safe_p) + (1.0 - safe_p) * np.log2(1.0 - safe_p)),
            0.0,
        )
        ig_vec = np.maximum(0.0, h_obs - _binary_entropy(eps))

        if exclude_indices:
            excluded = [idx for idx in exclude_indices if 0 <= idx < self.n_inputs]
            if excluded and len(excluded) < self.n_inputs:
                ig_vec[excluded] = -1.0

        best_x_idx = int(np.argmax(ig_vec))
        best_ig = max(0.0, float(ig_vec[best_x_idx]))
        return best_x_idx, best_ig

    def update(self, x_idx: int, y: int) -> float:
        """Condition posterior on observation ``f(x_idx) = y`` and return realized IG."""
        h_before = self.entropy()
        preds = self._bit_matrix[:, x_idx]

        if self.noise_rate == 0.0:
            new_alive = self.alive & (preds == y)
            if np.any(new_alive):
                self.alive = new_alive
                n_alive = int(self.alive.sum())
                self.probs = np.where(self.alive, 1.0 / n_alive, 0.0)
            return max(0.0, h_before - self.entropy())

        eps = min(max(self.noise_rate, 1e-12), 1.0 - 1e-12)
        ll_match = math.log(1.0 - eps)
        ll_mismatch = math.log(eps)
        self.log_weights = self.log_weights + np.where(preds == y, ll_match, ll_mismatch)

        max_lw = float(np.max(self.log_weights))
        shifted = self.log_weights - max_lw
        weights = np.exp(shifted)
        weight_sum = float(np.sum(weights))
        self.probs = weights / weight_sum
        self.log_weights = shifted - math.log(weight_sum)
        return h_before - self.entropy()

    def map_hypothesis_expr(self) -> str:
        """Return a compact Boolean expression for the MAP (or first alive) hypothesis."""
        if self.noise_rate == 0.0:
            alive_idx = np.flatnonzero(self.alive)
            idx = int(alive_idx[0]) if len(alive_idx) > 0 else 0
        else:
            idx = int(np.argmax(self.probs))
        active_vars, sub_bits = self.metadata[idx]
        return subtable_to_expr(sub_bits, active_vars)


class GreedyInfoGainOracle:
    """Optimal 1-step greedy information-gain oracle for BoolLab discovery."""

    def __init__(
        self,
        sample_size: int = 4096,
        posterior_threshold: float = 0.995,
        include_think: bool = False,
    ) -> None:
        self.sample_size = sample_size
        self.posterior_threshold = posterior_threshold
        self.include_think = include_think

    def run_episode(
        self,
        env: BoolLabEnv,
        config: EpisodeConfig,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Execute a full active-discovery episode using greedy info-gain queries."""
        messages = list(env.reset(config, seed=seed))
        vs = VersionSpace(
            n_vars=config.n_vars,
            k_active=config.k_active,
            noise_rate=config.noise_rate,
            sample_size=self.sample_size,
            seed=seed,
        )

        query_indices: list[int] = []
        outputs: list[int] = []
        ig_per_step: list[float] = []
        entropy_curve: list[float] = [vs.entropy()]
        splitting_scores: list[float] = []

        final_reward = 0.0
        final_info: dict[str, Any] = {}
        submitted_expr = ""

        while not env.done:
            ready_to_submit = (
                (config.noise_rate == 0.0 and vs.size() <= 1)
                or (config.noise_rate > 0.0 and vs.max_posterior_prob() >= self.posterior_threshold)
                or (env.queries_used >= config.budget)
            )

            if ready_to_submit:
                submitted_expr = vs.map_hypothesis_expr()
                call_json = json.dumps(
                    {
                        "name": "submit_hypothesis",
                        "arguments": {"expression": submitted_expr},
                    }
                )
                if self.include_think:
                    think = (
                        f"<think>Version space narrowed to {vs.size()} hypothesis(es) "
                        f"(entropy {vs.entropy():.3f} bits, MAP posterior {vs.max_posterior_prob():.3f}). "
                        f"Submitting {submitted_expr}.</think>\n"
                    )
                else:
                    think = ""
                assistant_msg = f"{think}<tool_call>{call_json}</tool_call>"
                _, final_reward, _, final_info = env.step(assistant_msg)
                messages.append({"role": "assistant", "content": assistant_msg})
                break

            exclude = None if config.noise_rate > 0.0 else env.queried_indices
            x_idx, expected_ig = vs.best_query(exclude_indices=exclude)
            p_split = vs.query_split_prob(x_idx)
            splitting_scores.append(min(p_split, 1.0 - p_split))

            inputs_dict = index_to_inputs(x_idx, config.n_vars)
            call_json = json.dumps(
                {
                    "name": "run_experiment",
                    "arguments": {"inputs": inputs_dict},
                }
            )
            if self.include_think:
                think = (
                    f"<think>Version space size={vs.size()} (entropy {vs.entropy():.3f} bits). "
                    f"Querying {inputs_dict} has split p={p_split:.3f} and expected IG={expected_ig:.3f} bits.</think>\n"
                )
            else:
                think = ""
            assistant_msg = f"{think}<tool_call>{call_json}</tool_call>"

            next_msg, final_reward, done, final_info = env.step(assistant_msg)
            messages.append({"role": "assistant", "content": assistant_msg})
            if next_msg is not None:
                messages.append(next_msg)

            y = int(env.history[-1]["output"])
            realized_ig = vs.update(x_idx, y)
            query_indices.append(x_idx)
            outputs.append(y)
            ig_per_step.append(realized_ig)
            entropy_curve.append(vs.entropy())

            if done:
                break

        return {
            "instance_id": config.instance_id,
            "exact_match": bool(final_info.get("exact_match", False)),
            "valid_syntax": bool(final_info.get("valid_syntax", False)),
            "reward": float(final_reward),
            "queries_used": int(env.queries_used),
            "query_indices": query_indices,
            "outputs": outputs,
            "ig_per_step": ig_per_step,
            "entropy_curve": entropy_curve,
            "splitting_scores": splitting_scores,
            "messages": messages,
            "submitted_expr": submitted_expr,
            "verify_result": final_info.get("verify_result"),
        }
