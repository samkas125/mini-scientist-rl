"""Baseline policies, OpenAI-compatible LLM clients, and SFT trajectory export."""

from __future__ import annotations

import json
import math
import os
import random
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from mini_scientist.core.mod_law import (
    ModLawEnv,
    ModLawInstance,
    _generate_monomials,
    _inputs_to_mod_index,
)
from mini_scientist.core.truth_table import active_variables, hex_to_bits, index_to_inputs
from mini_scientist.env.bool_lab_env import BoolLabEnv, EpisodeConfig
from mini_scientist.eval.behavior_metrics import (
    active_variable_focus,
    duplicate_query_rate,
    evaluate_trajectory_info_gain,
    noise_replication_rate,
    ofat_rate,
)
from mini_scientist.oracle.version_space import GreedyInfoGainOracle, VersionSpace

_TOOL_RESPONSE_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)


class LLMClientError(RuntimeError):
    """Raised when an OpenAI-compatible HTTP endpoint fails or returns invalid data."""


@dataclass
class EpisodeRecord:
    """Structured record of one evaluated discovery episode."""

    instance_id: str
    tier: str
    policy: str
    exact_match: bool
    valid_syntax: bool
    reward: float
    queries_used: int
    budget: int
    query_indices: list[int]
    outputs: list[int]
    ofat_rate: float
    duplicate_rate: float
    active_focus: float
    noise_replication_rate: float
    mean_bits_per_query: float
    mean_splitting_score: float
    entropy_curve: list[float]
    submitted_expr: str
    messages: list[dict[str, str]]


class AgentPolicy(ABC):
    """Abstract base class for active scientific discovery policies."""

    name: str

    @abstractmethod
    def run(self, row: Mapping[str, Any], seed: int = 0) -> EpisodeRecord:
        """Run one episode on dataset ``row`` and return an ``EpisodeRecord``."""


def _infer_domain(row: Mapping[str, Any]) -> str:
    if "domain" in row and row["domain"]:
        return str(row["domain"])
    if int(row.get("modulus", 0)) >= 2:
        return "mod_law"
    return "bool_lab"


def _row_to_episode_config(row: Mapping[str, Any]) -> EpisodeConfig:
    gt_bits_hex = row.get("gt_bits_hex")
    if gt_bits_hex is None:
        gt_bits_hex = row.get("bits_hex", "")
    gt_expr = row.get("gt_expr")
    if gt_expr is None:
        gt_expr = row.get("expr", "")
    return EpisodeConfig(
        instance_id=str(row["instance_id"]),
        n_vars=int(row["n_vars"]),
        k_active=int(row["k_active"]),
        budget=int(row["budget"]),
        noise_rate=float(row.get("noise_rate", 0.0)),
        gt_expr=str(gt_expr),
        gt_bits_hex=str(gt_bits_hex),
    )


def _row_to_mod_law_instance(row: Mapping[str, Any]) -> ModLawInstance:
    table_hex = row.get("gt_bits_hex")
    if table_hex is None:
        table_hex = row.get("table_hex", "")
    expr = row.get("gt_expr")
    if expr is None:
        expr = row.get("expr", "")
    active_raw = row.get("active_vars", ())
    return ModLawInstance(
        instance_id=str(row["instance_id"]),
        n_vars=int(row["n_vars"]),
        k_active=int(row["k_active"]),
        modulus=int(row["modulus"]),
        max_degree=int(row.get("max_degree", 2)),
        budget=int(row["budget"]),
        noise_rate=float(row.get("noise_rate", 0.0)),
        expr=str(expr),
        active_vars=tuple(int(v) for v in active_raw),
        canonical_hash=str(row.get("canonical_hash", "")),
        table_hex=str(table_hex),
    )


def _parse_tool_response_json(msg: dict[str, str] | None) -> dict[str, Any]:
    if msg is None:
        return {}
    content = msg.get("content", "")
    match = _TOOL_RESPONSE_RE.search(content)
    if match is None:
        return {}
    try:
        data = json.loads(match.group(1))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _format_bool_tool_call(name: str, arguments: dict[str, Any], think: str = "") -> str:
    payload = json.dumps({"name": name, "arguments": arguments})
    prefix = f"<think>{think}</think>\n" if think else ""
    return f"{prefix}<tool_call>{payload}</tool_call>"


def _build_bool_record(
    *,
    row: Mapping[str, Any],
    config: EpisodeConfig,
    policy_name: str,
    exact_match: bool,
    valid_syntax: bool,
    reward: float,
    queries_used: int,
    query_indices: list[int],
    outputs: list[int],
    submitted_expr: str,
    messages: list[dict[str, str]],
    precomputed_ig: dict[str, Any] | None = None,
) -> EpisodeRecord:
    gt_bits = hex_to_bits(config.gt_bits_hex, config.n_vars)
    raw_active = row.get("active_vars")
    active_vars = (
        [int(v) for v in raw_active]
        if raw_active is not None
        else active_variables(gt_bits, config.n_vars)
    )

    if precomputed_ig is not None:
        ig_stats = precomputed_ig
    else:
        ig_stats = evaluate_trajectory_info_gain(
            query_indices=query_indices,
            outputs=outputs,
            n_vars=config.n_vars,
            k_active=config.k_active,
            gt_bits=gt_bits,
            noise_rate=config.noise_rate,
        )

    entropy_curve = [float(x) for x in ig_stats["entropy_curve"]]
    if "mean_bits_per_query" in ig_stats:
        mean_bits = float(ig_stats["mean_bits_per_query"])
    else:
        ig_steps = ig_stats.get("ig_per_step", [])
        mean_bits = float(sum(ig_steps) / len(ig_steps)) if ig_steps else 0.0

    if "mean_splitting_score" in ig_stats:
        mean_split = float(ig_stats["mean_splitting_score"])
    else:
        splits = ig_stats.get("splitting_scores", [])
        mean_split = float(sum(splits) / len(splits)) if splits else 0.0

    return EpisodeRecord(
        instance_id=config.instance_id,
        tier=str(row.get("tier", "unknown")),
        policy=policy_name,
        exact_match=bool(exact_match),
        valid_syntax=bool(valid_syntax),
        reward=float(reward),
        queries_used=int(queries_used),
        budget=config.budget,
        query_indices=list(query_indices),
        outputs=list(outputs),
        ofat_rate=ofat_rate(query_indices, config.n_vars),
        duplicate_rate=duplicate_query_rate(query_indices),
        active_focus=active_variable_focus(query_indices, active_vars, config.n_vars),
        noise_replication_rate=noise_replication_rate(query_indices, outputs),
        mean_bits_per_query=mean_bits,
        mean_splitting_score=mean_split,
        entropy_curve=entropy_curve,
        submitted_expr=submitted_expr,
        messages=messages,
    )


def _mod_index_to_values(idx: int, n_vars: int, modulus: int) -> list[int]:
    vals: list[int] = []
    rem = idx
    for _ in range(n_vars):
        vals.append(rem % modulus)
        rem //= modulus
    return vals


def _mod_ofat_and_focus(
    query_values: list[list[int]],
    active_vars: Sequence[int],
    n_vars: int,
) -> tuple[float, float]:
    if len(query_values) < 2:
        return 0.0, 0.0
    active_set = set(active_vars)
    ofat_count = 0
    total_changes = 0
    active_changes = 0
    for t in range(1, len(query_values)):
        prev = query_values[t - 1]
        curr = query_values[t]
        diffs = [i for i in range(n_vars) if prev[i] != curr[i]]
        if len(diffs) == 1:
            ofat_count += 1
        total_changes += len(diffs)
        active_changes += sum(1 for i in diffs if i in active_set)
    ofat = ofat_count / (len(query_values) - 1)
    focus = active_changes / total_changes if total_changes > 0 else 0.0
    return ofat, focus


def _build_mod_record(
    *,
    row: Mapping[str, Any],
    inst: ModLawInstance,
    policy_name: str,
    final_info: Mapping[str, Any],
    final_reward: float,
    query_values: list[list[int]],
    query_indices: list[int],
    outputs: list[int],
    submitted_expr: str,
    messages: list[dict[str, str]],
) -> EpisodeRecord:
    ofat, focus = _mod_ofat_and_focus(query_values, inst.active_vars, inst.n_vars)
    return EpisodeRecord(
        instance_id=inst.instance_id,
        tier=str(row.get("tier", "ood_mod_law")),
        policy=policy_name,
        exact_match=bool(final_info.get("exact_match", False)),
        valid_syntax=bool(final_info.get("valid_syntax", False)),
        reward=float(final_reward),
        queries_used=int(final_info.get("queries_used", len(query_indices))),
        budget=inst.budget,
        query_indices=query_indices,
        outputs=outputs,
        ofat_rate=ofat,
        duplicate_rate=duplicate_query_rate(query_indices),
        active_focus=focus,
        noise_replication_rate=noise_replication_rate(query_indices, outputs),
        mean_bits_per_query=0.0,
        mean_splitting_score=0.0,
        entropy_curve=[],
        submitted_expr=submitted_expr,
        messages=messages,
    )


def _eval_monomial(values: Sequence[int], exps: tuple[int, ...], modulus: int) -> int:
    acc = 1
    for val, exp in zip(values, exps, strict=True):
        if exp > 0:
            acc = (acc * pow(val, exp, modulus)) % modulus
    return acc


def _solve_linear_mod(
    rows_x: list[list[int]],
    outputs: list[int],
    monomials: list[tuple[int, ...]],
    modulus: int,
) -> list[int]:
    """Solve ``A @ coeffs = outputs (mod modulus)`` via Gaussian elimination."""
    n_eqs = len(rows_x)
    n_cols = len(monomials)
    if n_eqs == 0 or n_cols == 0:
        return [0] * n_cols

    mat = [
        [_eval_monomial(vals, mono, modulus) for mono in monomials] + [int(y) % modulus]
        for vals, y in zip(rows_x, outputs, strict=True)
    ]

    pivot_rows: dict[int, int] = {}
    r = 0
    for col in range(n_cols):
        if r >= n_eqs:
            break
        pivot = -1
        for cand in range(r, n_eqs):
            if math.gcd(mat[cand][col] % modulus, modulus) == 1 and mat[cand][col] % modulus != 0:
                pivot = cand
                break
        if pivot == -1:
            continue

        mat[r], mat[pivot] = mat[pivot], mat[r]
        inv = pow(mat[r][col] % modulus, -1, modulus)
        for j in range(col, n_cols + 1):
            mat[r][j] = (mat[r][j] * inv) % modulus

        for other in range(n_eqs):
            if other == r:
                continue
            factor = mat[other][col] % modulus
            if factor == 0:
                continue
            for j in range(col, n_cols + 1):
                mat[other][j] = (mat[other][j] - factor * mat[r][j]) % modulus

        pivot_rows[col] = r
        r += 1

    coeffs = [0] * n_cols
    for col, row_idx in pivot_rows.items():
        coeffs[col] = mat[row_idx][n_cols] % modulus
    return coeffs


def _format_mod_expr(monomials: list[tuple[int, ...]], coeffs: list[int], modulus: int) -> str:
    """Format recovered monomials and coefficients into a valid ModLaw expression."""
    parts: list[str] = []
    const_val = 0
    for exps, raw_c in zip(monomials, coeffs, strict=True):
        c = raw_c % modulus
        if c == 0:
            continue
        if not any(exps):
            const_val = (const_val + c) % modulus
            continue
        factors: list[str] = []
        for var_idx, exp in enumerate(exps):
            if exp == 1:
                factors.append(f"x{var_idx}")
            elif exp > 1:
                factors.append(f"x{var_idx}**{exp}")
        mono = "*".join(factors)
        parts.append(mono if c == 1 else f"{c}*{mono}")
    if const_val != 0:
        parts.append(str(const_val))
    return " + ".join(parts) if parts else "0"


def _run_mod_queries_and_submit(
    env: ModLawEnv,
    inst: ModLawInstance,
    seed: int,
    planned_points: list[list[int]],
    monomials: list[tuple[int, ...]],
) -> tuple[list[dict[str, str]], float, dict[str, Any], list[list[int]], list[int], list[int], str]:
    messages = list(env.reset(inst, seed=seed))
    query_values: list[list[int]] = []
    query_indices: list[int] = []
    outputs: list[int] = []

    for vals in planned_points[: inst.budget]:
        inputs_dict = {f"x{i}": vals[i] for i in range(inst.n_vars)}
        assistant_msg = _format_bool_tool_call("run_experiment", {"inputs": inputs_dict})
        next_msg, _, done, _ = env.step(assistant_msg)
        messages.append({"role": "assistant", "content": assistant_msg})
        if next_msg is not None:
            messages.append(next_msg)
        payload = _parse_tool_response_json(next_msg)
        if "output" in payload:
            query_values.append(list(vals))
            query_indices.append(_inputs_to_mod_index(vals, inst.modulus))
            outputs.append(int(payload["output"]))
        if done:
            break

    coeffs = _solve_linear_mod(query_values, outputs, monomials, inst.modulus)
    expr = _format_mod_expr(monomials, coeffs, inst.modulus)
    submit_msg = _format_bool_tool_call("submit_hypothesis", {"expression": expr})
    _, final_reward, _, final_info = env.step(submit_msg)
    messages.append({"role": "assistant", "content": submit_msg})
    return messages, final_reward, final_info, query_values, query_indices, outputs, expr


class GreedyOraclePolicy(AgentPolicy):
    """Information-gain greedy oracle for BoolLab and algebraic solver for ModLaw."""

    name = "greedy_oracle"

    def __init__(
        self,
        sample_size: int = 4096,
        posterior_threshold: float = 0.995,
        include_think: bool = False,
    ) -> None:
        self.sample_size = sample_size
        self.posterior_threshold = posterior_threshold
        self.include_think = include_think
        self._bool_oracle = GreedyInfoGainOracle(
            sample_size=sample_size,
            posterior_threshold=posterior_threshold,
            include_think=include_think,
        )

    def run(self, row: Mapping[str, Any], seed: int = 0) -> EpisodeRecord:
        domain = _infer_domain(row)
        if domain == "mod_law":
            return self._run_mod_law(row, seed=seed)

        config = _row_to_episode_config(row)
        env = BoolLabEnv()
        res = self._bool_oracle.run_episode(env, config, seed=seed)

        is_exact_vs = config.n_vars <= 6 and config.k_active <= 3
        precomputed_ig = res if is_exact_vs else None

        return _build_bool_record(
            row=row,
            config=config,
            policy_name=self.name,
            exact_match=res["exact_match"],
            valid_syntax=res["valid_syntax"],
            reward=res["reward"],
            queries_used=res["queries_used"],
            query_indices=res["query_indices"],
            outputs=res["outputs"],
            submitted_expr=res["submitted_expr"],
            messages=res["messages"],
            precomputed_ig=precomputed_ig,
        )

    def _run_mod_law(self, row: Mapping[str, Any], seed: int) -> EpisodeRecord:
        inst = _row_to_mod_law_instance(row)
        env = ModLawEnv()
        n = inst.n_vars

        # Exact finite-difference design for degree <= 2 over Z_p: 0, e_i, 2*e_i, e_i + e_j.
        planned: list[list[int]] = [[0] * n]
        for i in range(n):
            e_i = [0] * n
            e_i[i] = 1
            planned.append(e_i)
            if inst.modulus > 2:
                e2_i = [0] * n
                e2_i[i] = 2
                planned.append(e2_i)
        for i, j in combinations(range(n), 2):
            e_ij = [0] * n
            e_ij[i] = 1
            e_ij[j] = 1
            planned.append(e_ij)

        if len(planned) < inst.budget and inst.max_degree > 2:
            rng = random.Random(seed)
            seen = {tuple(p) for p in planned}
            while len(planned) < inst.budget:
                cand = [rng.randrange(inst.modulus) for _ in range(n)]
                t_cand = tuple(cand)
                if t_cand not in seen:
                    seen.add(t_cand)
                    planned.append(cand)

        monomials = [(0,) * n] + sorted(
            _generate_monomials(n, inst.max_degree), key=lambda m: (-sum(m), m)
        )
        messages, final_reward, final_info, q_vals, q_idx, outs, expr = (
            _run_mod_queries_and_submit(env, inst, seed, planned, monomials)
        )
        return _build_mod_record(
            row=row,
            inst=inst,
            policy_name=self.name,
            final_info=final_info,
            final_reward=final_reward,
            query_values=q_vals,
            query_indices=q_idx,
            outputs=outs,
            submitted_expr=expr,
            messages=messages,
        )


class OFATHeuristicPolicy(AgentPolicy):
    """One-factor-at-a-time screening baseline with version-space / linear solver."""

    name = "ofat_heuristic"

    def __init__(self, sample_size: int = 4096) -> None:
        self.sample_size = sample_size

    def run(self, row: Mapping[str, Any], seed: int = 0) -> EpisodeRecord:
        domain = _infer_domain(row)
        if domain == "mod_law":
            return self._run_mod_law(row, seed=seed)

        config = _row_to_episode_config(row)
        env = BoolLabEnv()
        messages = list(env.reset(config, seed=seed))
        vs = VersionSpace(
            n_vars=config.n_vars,
            k_active=config.k_active,
            noise_rate=config.noise_rate,
            sample_size=self.sample_size,
            seed=seed,
        )
        rng = random.Random(seed)

        query_indices: list[int] = []
        outputs: list[int] = []
        sensitive_vars: list[int] = []
        y0: int | None = None

        def _query(x_idx: int) -> int:
            inputs_dict = index_to_inputs(x_idx, config.n_vars)
            msg_text = _format_bool_tool_call("run_experiment", {"inputs": inputs_dict})
            next_msg, _, _, _ = env.step(msg_text)
            messages.append({"role": "assistant", "content": msg_text})
            if next_msg is not None:
                messages.append(next_msg)
            y = int(env.history[-1]["output"])
            vs.update(x_idx, y)
            query_indices.append(x_idx)
            outputs.append(y)
            return y

        def _done_budget_or_solved() -> bool:
            if env.done or env.queries_used >= config.budget:
                return True
            if config.noise_rate == 0.0 and vs.size() <= 1:
                return True
            return False

        if not _done_budget_or_solved():
            y0 = _query(0)

        for var_idx in range(config.n_vars):
            if _done_budget_or_solved():
                break
            y_flip = _query(1 << var_idx)
            if y0 is not None and y_flip != y0:
                sensitive_vars.append(var_idx)

        # Pairwise probes on sensitive variables (or all variables if few flagged).
        probe_pool = sensitive_vars if len(sensitive_vars) >= 2 else list(range(config.n_vars))
        pair_candidates = [(1 << i) | (1 << j) for i, j in combinations(probe_pool, 2)]
        rng.shuffle(pair_candidates)
        for cand_idx in pair_candidates:
            if _done_budget_or_solved():
                break
            if cand_idx not in env.queried_indices:
                _query(cand_idx)

        # Remaining budget: random distinct unqueried points.
        n_inputs = 1 << config.n_vars
        while not _done_budget_or_solved():
            if len(env.queried_indices) >= n_inputs:
                cand_idx = rng.randrange(n_inputs)
            else:
                cand_idx = rng.randrange(n_inputs)
                while cand_idx in env.queried_indices:
                    cand_idx = rng.randrange(n_inputs)
            _query(cand_idx)

        submitted_expr = vs.map_hypothesis_expr()
        submit_msg = _format_bool_tool_call("submit_hypothesis", {"expression": submitted_expr})
        _, final_reward, _, final_info = env.step(submit_msg)
        messages.append({"role": "assistant", "content": submit_msg})

        return _build_bool_record(
            row=row,
            config=config,
            policy_name=self.name,
            exact_match=bool(final_info.get("exact_match", False)),
            valid_syntax=bool(final_info.get("valid_syntax", False)),
            reward=float(final_reward),
            queries_used=int(env.queries_used),
            query_indices=query_indices,
            outputs=outputs,
            submitted_expr=submitted_expr,
            messages=messages,
        )

    def _run_mod_law(self, row: Mapping[str, Any], seed: int) -> EpisodeRecord:
        inst = _row_to_mod_law_instance(row)
        env = ModLawEnv()
        n = inst.n_vars

        # OFAT probes strictly along coordinate axes: 0, e_i, 2*e_i.
        planned: list[list[int]] = [[0] * n]
        for i in range(n):
            e_i = [0] * n
            e_i[i] = 1
            planned.append(e_i)
            if inst.modulus > 2:
                e2_i = [0] * n
                e2_i[i] = 2
                planned.append(e2_i)

        # Linear + pure diagonal monomials only (no cross terms identifiable from OFAT).
        monomials: list[tuple[int, ...]] = [(0,) * n]
        for i in range(n):
            lin = [0] * n
            lin[i] = 1
            monomials.append(tuple(lin))
            if inst.max_degree >= 2:
                quad = [0] * n
                quad[i] = 2
                monomials.append(tuple(quad))

        messages, final_reward, final_info, q_vals, q_idx, outs, expr = (
            _run_mod_queries_and_submit(env, inst, seed, planned, monomials)
        )
        return _build_mod_record(
            row=row,
            inst=inst,
            policy_name=self.name,
            final_info=final_info,
            final_reward=final_reward,
            query_values=q_vals,
            query_indices=q_idx,
            outputs=outs,
            submitted_expr=expr,
            messages=messages,
        )


class RandomQuerySolverPolicy(AgentPolicy):
    """Uniform random non-duplicate querying paired with exact version-space / linear solver."""

    name = "random_query_solver"

    def __init__(self, sample_size: int = 4096) -> None:
        self.sample_size = sample_size

    def run(self, row: Mapping[str, Any], seed: int = 0) -> EpisodeRecord:
        domain = _infer_domain(row)
        if domain == "mod_law":
            return self._run_mod_law(row, seed=seed)

        config = _row_to_episode_config(row)
        env = BoolLabEnv()
        messages = list(env.reset(config, seed=seed))
        vs = VersionSpace(
            n_vars=config.n_vars,
            k_active=config.k_active,
            noise_rate=config.noise_rate,
            sample_size=self.sample_size,
            seed=seed,
        )
        rng = random.Random(seed)
        n_inputs = 1 << config.n_vars
        n_queries = min(config.budget, n_inputs)
        chosen_indices = rng.sample(range(n_inputs), n_queries)

        query_indices: list[int] = []
        outputs: list[int] = []

        for x_idx in chosen_indices:
            if env.done or env.queries_used >= config.budget:
                break
            inputs_dict = index_to_inputs(x_idx, config.n_vars)
            msg_text = _format_bool_tool_call("run_experiment", {"inputs": inputs_dict})
            next_msg, _, done, _ = env.step(msg_text)
            messages.append({"role": "assistant", "content": msg_text})
            if next_msg is not None:
                messages.append(next_msg)
            y = int(env.history[-1]["output"])
            vs.update(x_idx, y)
            query_indices.append(x_idx)
            outputs.append(y)
            if done:
                break

        submitted_expr = vs.map_hypothesis_expr()
        submit_msg = _format_bool_tool_call("submit_hypothesis", {"expression": submitted_expr})
        _, final_reward, _, final_info = env.step(submit_msg)
        messages.append({"role": "assistant", "content": submit_msg})

        return _build_bool_record(
            row=row,
            config=config,
            policy_name=self.name,
            exact_match=bool(final_info.get("exact_match", False)),
            valid_syntax=bool(final_info.get("valid_syntax", False)),
            reward=float(final_reward),
            queries_used=int(env.queries_used),
            query_indices=query_indices,
            outputs=outputs,
            submitted_expr=submitted_expr,
            messages=messages,
        )

    def _run_mod_law(self, row: Mapping[str, Any], seed: int) -> EpisodeRecord:
        inst = _row_to_mod_law_instance(row)
        env = ModLawEnv()
        rng = random.Random(seed)
        n_points = inst.modulus**inst.n_vars
        n_queries = min(inst.budget, n_points)
        chosen_indices = rng.sample(range(n_points), n_queries)
        planned = [_mod_index_to_values(idx, inst.n_vars, inst.modulus) for idx in chosen_indices]

        monomials = [(0,) * inst.n_vars] + sorted(
            _generate_monomials(inst.n_vars, inst.max_degree),
            key=lambda m: (-sum(m), m),
        )
        messages, final_reward, final_info, q_vals, q_idx, outs, expr = (
            _run_mod_queries_and_submit(env, inst, seed, planned, monomials)
        )
        return _build_mod_record(
            row=row,
            inst=inst,
            policy_name=self.name,
            final_info=final_info,
            final_reward=final_reward,
            query_values=q_vals,
            query_indices=q_idx,
            outputs=outs,
            submitted_expr=expr,
            messages=messages,
        )


class _OpenAIChatClient:
    """Zero-dependency OpenAI-compatible ``/chat/completions`` HTTP client."""

    def __init__(
        self,
        api_base: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: float = 60.0,
        stop: Sequence[str] | None = None,
        disable_thinking: bool = False,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.stop = tuple(stop) if stop is not None else None
        self.disable_thinking = disable_thinking

    def chat(self, messages: list[dict[str, str]]) -> str:
        """Send ``messages`` to ``/chat/completions`` and return assistant message content."""
        url = f"{self.api_base}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.stop:
            payload["stop"] = list(self.stop)
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.api_key_env, "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            raise LLMClientError(
                f"LLM endpoint HTTP {exc.code} from {url}: {body or exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMClientError(f"LLM endpoint unavailable ({url}): {exc}") from exc

        try:
            data = json.loads(raw)
            choice = data["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason")
        except (json.JSONDecodeError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMClientError(
                f"Malformed JSON response from LLM endpoint ({url}): {exc}"
            ) from exc

        if not isinstance(content, str):
            raise LLMClientError(f"Expected string content from LLM endpoint, got {type(content)}")

        if (
            self.stop
            and "</tool_call>" in self.stop
            and finish_reason == "stop"
            and "<tool_call>" in content
            and "</tool_call>" not in content
        ):
            content = f"{content}</tool_call>"

        return content


class MultiTurnLLMPolicy(AgentPolicy):
    """Multi-turn LLM agent interacting directly with BoolLabEnv or ModLawEnv."""

    name = "multi_turn_llm"

    def __init__(
        self,
        api_base: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: float = 60.0,
        raise_on_error: bool = True,
        stop: Sequence[str] | None = ("</tool_call>",),
        disable_thinking: bool = False,
    ) -> None:
        self.client = _OpenAIChatClient(
            api_base=api_base,
            model=model,
            api_key_env=api_key_env,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            stop=stop,
            disable_thinking=disable_thinking,
        )
        self.raise_on_error = raise_on_error

    def run(self, row: Mapping[str, Any], seed: int = 0) -> EpisodeRecord:
        domain = _infer_domain(row)
        if domain == "mod_law":
            return self._run_mod_law(row, seed=seed)

        config = _row_to_episode_config(row)
        env = BoolLabEnv()
        messages = list(env.reset(config, seed=seed))
        final_reward = 0.0
        final_info: dict[str, Any] = {}
        submitted_expr = ""

        while not env.done:
            try:
                reply = self.client.chat(messages)
            except LLMClientError:
                if self.raise_on_error:
                    raise
                break

            next_msg, final_reward, done, final_info = env.step(reply)
            messages.append({"role": "assistant", "content": reply})
            if next_msg is not None:
                messages.append(next_msg)
            if done:
                submitted_expr = _extract_submitted_expr(reply)
                break

        query_indices = [int(item["index"]) for item in env.history]
        outputs = [int(item["output"]) for item in env.history]
        return _build_bool_record(
            row=row,
            config=config,
            policy_name=self.name,
            exact_match=bool(final_info.get("exact_match", False)),
            valid_syntax=bool(final_info.get("valid_syntax", False)),
            reward=float(final_reward),
            queries_used=int(env.queries_used),
            query_indices=query_indices,
            outputs=outputs,
            submitted_expr=submitted_expr,
            messages=messages,
        )

    def _run_mod_law(self, row: Mapping[str, Any], seed: int) -> EpisodeRecord:
        inst = _row_to_mod_law_instance(row)
        env = ModLawEnv()
        messages = list(env.reset(inst, seed=seed))
        query_values: list[list[int]] = []
        query_indices: list[int] = []
        outputs: list[int] = []
        final_reward = 0.0
        final_info: dict[str, Any] = {}
        submitted_expr = ""

        while True:
            try:
                reply = self.client.chat(messages)
            except LLMClientError:
                if self.raise_on_error:
                    raise
                break

            next_msg, final_reward, done, final_info = env.step(reply)
            messages.append({"role": "assistant", "content": reply})
            if next_msg is not None:
                messages.append(next_msg)
                payload = _parse_tool_response_json(next_msg)
                if "output" in payload and isinstance(payload.get("inputs"), dict):
                    vals = [int(payload["inputs"][f"x{i}"]) for i in range(inst.n_vars)]
                    query_values.append(vals)
                    query_indices.append(_inputs_to_mod_index(vals, inst.modulus))
                    outputs.append(int(payload["output"]))
            if done:
                submitted_expr = str(final_info.get("submitted_expr", ""))
                break

        return _build_mod_record(
            row=row,
            inst=inst,
            policy_name=self.name,
            final_info=final_info,
            final_reward=final_reward,
            query_values=query_values,
            query_indices=query_indices,
            outputs=outputs,
            submitted_expr=submitted_expr,
            messages=messages,
        )


class RandomQueryLLMPolicy(AgentPolicy):
    """Random non-duplicate querying followed by single-turn LLM hypothesis induction."""

    name = "random_query_llm"

    def __init__(
        self,
        api_base: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: float = 60.0,
        raise_on_error: bool = True,
        disable_thinking: bool = False,
    ) -> None:
        self.client = _OpenAIChatClient(
            api_base=api_base,
            model=model,
            api_key_env=api_key_env,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            disable_thinking=disable_thinking,
        )
        self.raise_on_error = raise_on_error

    def run(self, row: Mapping[str, Any], seed: int = 0) -> EpisodeRecord:
        domain = _infer_domain(row)
        if domain == "mod_law":
            return self._run_mod_law(row, seed=seed)

        config = _row_to_episode_config(row)
        env = BoolLabEnv()
        messages = list(env.reset(config, seed=seed))
        rng = random.Random(seed)

        n_inputs = 1 << config.n_vars
        chosen = rng.sample(range(n_inputs), min(config.budget, n_inputs))
        for x_idx in chosen:
            if env.done or env.queries_used >= config.budget:
                break
            inputs_dict = index_to_inputs(x_idx, config.n_vars)
            msg_text = _format_bool_tool_call("run_experiment", {"inputs": inputs_dict})
            next_msg, _, done, _ = env.step(msg_text)
            messages.append({"role": "assistant", "content": msg_text})
            if next_msg is not None:
                messages.append(next_msg)
            if done:
                break

        final_reward = 0.0
        final_info: dict[str, Any] = {}
        submitted_expr = ""
        if not env.done:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "All budget experiments are complete. Infer the exact hidden law from "
                        "the observed data and submit it now using submit_hypothesis."
                    ),
                }
            )
            while not env.done:
                try:
                    reply = self.client.chat(messages)
                except LLMClientError:
                    if self.raise_on_error:
                        raise
                    break
                next_msg, final_reward, done, final_info = env.step(reply)
                messages.append({"role": "assistant", "content": reply})
                if next_msg is not None:
                    messages.append(next_msg)
                if done:
                    submitted_expr = _extract_submitted_expr(reply)
                    break

        query_indices = [int(item["index"]) for item in env.history]
        outputs = [int(item["output"]) for item in env.history]
        return _build_bool_record(
            row=row,
            config=config,
            policy_name=self.name,
            exact_match=bool(final_info.get("exact_match", False)),
            valid_syntax=bool(final_info.get("valid_syntax", False)),
            reward=float(final_reward),
            queries_used=int(env.queries_used),
            query_indices=query_indices,
            outputs=outputs,
            submitted_expr=submitted_expr,
            messages=messages,
        )

    def _run_mod_law(self, row: Mapping[str, Any], seed: int) -> EpisodeRecord:
        inst = _row_to_mod_law_instance(row)
        env = ModLawEnv()
        messages = list(env.reset(inst, seed=seed))
        rng = random.Random(seed)

        n_points = inst.modulus**inst.n_vars
        chosen = rng.sample(range(n_points), min(inst.budget, n_points))
        query_values: list[list[int]] = []
        query_indices: list[int] = []
        outputs: list[int] = []

        for idx in chosen:
            vals = _mod_index_to_values(idx, inst.n_vars, inst.modulus)
            inputs_dict = {f"x{i}": vals[i] for i in range(inst.n_vars)}
            msg_text = _format_bool_tool_call("run_experiment", {"inputs": inputs_dict})
            next_msg, _, done, _ = env.step(msg_text)
            messages.append({"role": "assistant", "content": msg_text})
            if next_msg is not None:
                messages.append(next_msg)
            payload = _parse_tool_response_json(next_msg)
            if "output" in payload:
                query_values.append(vals)
                query_indices.append(idx)
                outputs.append(int(payload["output"]))
            if done:
                break

        final_reward = 0.0
        final_info: dict[str, Any] = {}
        submitted_expr = ""
        messages.append(
            {
                "role": "user",
                "content": (
                    "All budget experiments are complete. Infer the exact modular polynomial "
                    "from the observed data and submit it now using submit_hypothesis."
                ),
            }
        )
        while True:
            try:
                reply = self.client.chat(messages)
            except LLMClientError:
                if self.raise_on_error:
                    raise
                break
            next_msg, final_reward, done, final_info = env.step(reply)
            messages.append({"role": "assistant", "content": reply})
            if next_msg is not None:
                messages.append(next_msg)
            if done:
                submitted_expr = str(final_info.get("submitted_expr", ""))
                break

        return _build_mod_record(
            row=row,
            inst=inst,
            policy_name=self.name,
            final_info=final_info,
            final_reward=final_reward,
            query_values=query_values,
            query_indices=query_indices,
            outputs=outputs,
            submitted_expr=submitted_expr,
            messages=messages,
        )


def _extract_submitted_expr(assistant_text: str) -> str:
    match = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", assistant_text, re.DOTALL)
    if match is None:
        return ""
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return ""
    if isinstance(payload, dict) and payload.get("name") == "submit_hypothesis":
        args = payload.get("arguments")
        if isinstance(args, dict) and isinstance(args.get("expression"), str):
            return args["expression"]
    return ""


def generate_sft_trajectories(
    episodes_data: Sequence[Mapping[str, Any]],
    output_jsonl: str | Path,
    max_samples: int = 1000,
    seed: int = 0,
) -> int:
    """Run ``GreedyOraclePolicy`` with ``<think>`` rationales and write solved JSONL trajectories."""
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    policy = GreedyOraclePolicy(include_think=True)
    written = 0

    with out_path.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(episodes_data):
            if written >= max_samples:
                break
            rec = policy.run(row, seed=seed + idx)
            if not rec.exact_match:
                continue
            record_payload = {
                "instance_id": rec.instance_id,
                "tier": rec.tier,
                "queries_used": rec.queries_used,
                "budget": rec.budget,
                "reward": rec.reward,
                "gt_expr": str(row.get("gt_expr", "")),
                "submitted_expr": rec.submitted_expr,
                "messages": rec.messages,
            }
            fh.write(json.dumps(record_payload) + "\n")
            written += 1

    return written
