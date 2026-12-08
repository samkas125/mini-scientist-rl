"""Baseline runners and scientific behavior metrics."""

from mini_scientist.eval.baselines import (
    AgentPolicy,
    EpisodeRecord,
    GreedyOraclePolicy,
    LLMClientError,
    MultiTurnLLMPolicy,
    OFATHeuristicPolicy,
    RandomQueryLLMPolicy,
    RandomQuerySolverPolicy,
    generate_sft_trajectories,
)
from mini_scientist.eval.behavior_metrics import (
    active_variable_focus,
    aggregate_eval_metrics,
    duplicate_query_rate,
    evaluate_trajectory_info_gain,
    noise_replication_rate,
    ofat_rate,
)

__all__ = [
    "AgentPolicy",
    "EpisodeRecord",
    "GreedyOraclePolicy",
    "LLMClientError",
    "MultiTurnLLMPolicy",
    "OFATHeuristicPolicy",
    "RandomQueryLLMPolicy",
    "RandomQuerySolverPolicy",
    "active_variable_focus",
    "aggregate_eval_metrics",
    "duplicate_query_rate",
    "evaluate_trajectory_info_gain",
    "generate_sft_trajectories",
    "noise_replication_rate",
    "ofat_rate",
]