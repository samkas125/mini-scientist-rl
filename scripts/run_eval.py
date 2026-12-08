#!/usr/bin/env python3
"""Evaluate baseline and LLM policies on BoolLab/ModLaw Parquet datasets."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from mini_scientist.eval.baselines import (
    AgentPolicy,
    EpisodeRecord,
    GreedyOraclePolicy,
    MultiTurnLLMPolicy,
    OFATHeuristicPolicy,
    RandomQueryLLMPolicy,
    RandomQuerySolverPolicy,
)
from mini_scientist.eval.behavior_metrics import aggregate_eval_metrics

CANONICAL_TIER_ORDER: tuple[str, ...] = (
    "easy",
    "medium",
    "hard",
    "ood_scale",
    "ood_noisy",
    "ood_mod_law",
)
SUPPORTED_POLICIES: tuple[str, ...] = (
    "random",
    "ofat",
    "oracle",
    "llm",
    "random_llm",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for policy evaluation."""
    parser = argparse.ArgumentParser(
        description="Run BoolLab/ModLaw policy evaluation and export behavioral metrics."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/default"),
        help="Directory containing train/val/test.parquet (default: data/default).",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="test",
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument(
        "--tiers",
        nargs="+",
        default=None,
        help="Optional list of tiers to evaluate (default: all tiers present in split).",
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=SUPPORTED_POLICIES,
        default=["random", "ofat", "oracle"],
        help="Policies to evaluate (default: random ofat oracle).",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional cap on episodes evaluated per tier.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=2048,
        help="VersionSpace hypothesis sample size for large tiers (default: 2048).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for evaluation (default: 42).",
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default=None,
        help="OpenAI-compatible base URL (required for llm/random_llm policies).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name (required for llm/random_llm policies).",
    )
    parser.add_argument(
        "--api-key-env",
        type=str,
        default="OPENAI_API_KEY",
        help="Environment variable holding the API key (default: OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum completion tokens per LLM turn (default: 512).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for LLM policies (default: 0.0).",
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Send chat_template_kwargs.enable_thinking=False to OpenAI-compatible endpoints.",
    )
    parser.add_argument(
        "--no-stop-tag",
        action="store_true",
        help="Disable stopping generation on '</tool_call>' for MultiTurnLLMPolicy.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/eval_results.json"),
        help="Output JSON path (default: outputs/eval_results.json).",
    )
    return parser.parse_args(argv)


def build_policy(name: str, args: argparse.Namespace) -> AgentPolicy:
    """Instantiate an ``AgentPolicy`` for the requested CLI policy identifier."""
    if name == "random":
        return RandomQuerySolverPolicy(sample_size=args.sample_size)
    if name == "ofat":
        return OFATHeuristicPolicy(sample_size=args.sample_size)
    if name == "oracle":
        return GreedyOraclePolicy(sample_size=args.sample_size)
    if name in ("llm", "random_llm"):
        if not args.api_base or not args.model:
            raise ValueError(
                f"Policy '{name}' requires both --api-base and --model to be specified."
            )
        if name == "llm":
            return MultiTurnLLMPolicy(
                api_base=args.api_base,
                model=args.model,
                api_key_env=args.api_key_env,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                stop=None if args.no_stop_tag else ("</tool_call>",),
                disable_thinking=args.disable_thinking,
            )
        return RandomQueryLLMPolicy(
            api_base=args.api_base,
            model=args.model,
            api_key_env=args.api_key_env,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            disable_thinking=args.disable_thinking,
        )
    raise ValueError(f"Unsupported policy {name!r}; expected one of {SUPPORTED_POLICIES}.")


def order_tiers(present: set[str], requested: Sequence[str] | None) -> list[str]:
    """Order tiers canonically or validate the user-specified tier list."""
    if requested is not None:
        missing = [tier for tier in requested if tier not in present]
        if missing:
            raise ValueError(
                f"Requested tier(s) {missing} not present in dataset (available: {sorted(present)})."
            )
        return list(dict.fromkeys(requested))

    ordered = [tier for tier in CANONICAL_TIER_ORDER if tier in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def compute_mean_entropy_curve(records: Sequence[EpisodeRecord], tier_budget: int) -> list[float]:
    """Compute mean per-turn entropy curve forward-filled up to ``tier_budget + 1`` turns."""
    curves = [rec.entropy_curve for rec in records if rec.entropy_curve]
    if not curves:
        return []

    target_len = max(tier_budget + 1, max(len(c) for c in curves))
    sums = [0.0] * target_len
    for curve in curves:
        last_val = float(curve[-1])
        for t in range(target_len):
            val = float(curve[t]) if t < len(curve) else last_val
            sums[t] += val

    n = len(curves)
    return [total / n for total in sums]


def evaluate_policy_on_tier(
    policy: AgentPolicy,
    rows: Sequence[dict[str, Any]],
    base_seed: int,
) -> dict[str, Any]:
    """Run ``policy`` across ``rows`` and aggregate evaluation metrics + entropy curve."""
    records: list[EpisodeRecord] = []
    for idx, row in enumerate(rows):
        records.append(policy.run(row, seed=base_seed + idx))

    metrics = aggregate_eval_metrics(records)
    tier_budget = max((int(row["budget"]) for row in rows), default=0)
    mean_entropy_curve = compute_mean_entropy_curve(records, tier_budget=tier_budget)

    return {
        **metrics,
        "n_episodes": len(records),
        "mean_entropy_curve": mean_entropy_curve,
    }


def print_summary_table(
    results: dict[str, dict[str, dict[str, Any]]],
    policies: Sequence[str],
    tiers: Sequence[str],
) -> None:
    """Print a compact summary table of evaluation results to stdout."""
    header = (
        f"{'Policy':<12} {'Tier':<12} {'N':>4} {'Pass@1':>8} {'Queries':>8} "
        f"{'Reward':>8} {'Bits/Q':>8} {'OFAT':>7} {'Dup':>7} {'Focus':>7} {'Split':>7}"
    )
    print(header)
    print("-" * len(header))
    for tier in tiers:
        for policy in policies:
            stats = results.get(policy, {}).get(tier)
            if stats is None:
                continue
            print(
                f"{policy:<12} {tier:<12} {stats['n_episodes']:>4d} "
                f"{stats['pass_at_1'] * 100:>7.1f}% {stats['mean_queries']:>8.2f} "
                f"{stats['mean_reward']:>8.3f} {stats['mean_bits_per_query']:>8.3f} "
                f"{stats['ofat_rate']:>7.3f} {stats['duplicate_rate']:>7.3f} "
                f"{stats['active_focus']:>7.3f} {stats['splitting_score']:>7.3f}"
            )


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for BoolLab/ModLaw policy evaluation."""
    args = parse_args(argv)
    parquet_path = args.data_dir / f"{args.split}.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(
            f"Dataset split not found: {parquet_path}. "
            f"Run: python -m mini_scientist.data.build_datasets --output-dir {args.data_dir}"
        )

    table = pq.read_table(parquet_path)
    all_rows: list[dict[str, Any]] = table.to_pylist()
    rows_by_tier: dict[str, list[dict[str, Any]]] = {}
    for row in all_rows:
        tier = str(row["tier"])
        rows_by_tier.setdefault(tier, []).append(row)

    tiers = order_tiers(set(rows_by_tier), args.tiers)
    policies_list = list(dict.fromkeys(args.policies))
    policy_objs = {name: build_policy(name, args) for name in policies_list}

    results: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in policies_list}
    for tier_idx, tier in enumerate(tiers):
        tier_rows = rows_by_tier[tier]
        if args.max_episodes is not None:
            tier_rows = tier_rows[: args.max_episodes]
        tier_seed = args.seed + tier_idx * 10_000
        for policy_name in policies_list:
            results[policy_name][tier] = evaluate_policy_on_tier(
                policy=policy_objs[policy_name],
                rows=tier_rows,
                base_seed=tier_seed,
            )

    payload = {
        "metadata": {
            "data_dir": str(args.data_dir),
            "split": args.split,
            "seed": args.seed,
            "max_episodes": args.max_episodes,
            "sample_size": args.sample_size,
            "tiers": tiers,
            "policies": policies_list,
        },
        "results": results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print_summary_table(results, policies=policies_list, tiers=tiers)
    print(f"\nSaved evaluation results to {args.output}")


if __name__ == "__main__":
    main()
