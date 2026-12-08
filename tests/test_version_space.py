"""Tests for VersionSpace, GreedyInfoGainOracle, baselines, and behavioral metrics."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from mini_scientist.core.generator import TIER_CONFIGS, deterministic_seed, generate_circuit
from mini_scientist.core.mod_law import generate_mod_law
from mini_scientist.core.truth_table import (
    active_variables,
    bits_to_hex,
    eval_expr_bits,
    eval_point,
    subtable_to_expr,
)
from mini_scientist.eval.baselines import (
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
from mini_scientist.oracle.version_space import VersionSpace, enumerate_k_juntas


def _make_bool_row_from_circuit(circuit) -> dict[str, object]:
    return {
        "instance_id": circuit.instance_id,
        "tier": circuit.tier,
        "domain": "bool_lab",
        "n_vars": circuit.n_vars,
        "k_active": circuit.k_active,
        "budget": circuit.budget,
        "noise_rate": circuit.noise_rate,
        "modulus": 0,
        "gt_expr": circuit.expr,
        "gt_bits_hex": circuit.bits_hex,
        "active_vars": list(circuit.active_vars),
    }


def _make_mod_row(inst) -> dict[str, object]:
    return {
        "instance_id": inst.instance_id,
        "tier": "ood_mod_law",
        "domain": "mod_law",
        "n_vars": inst.n_vars,
        "k_active": inst.k_active,
        "budget": inst.budget,
        "noise_rate": inst.noise_rate,
        "modulus": inst.modulus,
        "max_degree": inst.max_degree,
        "gt_expr": inst.expr,
        "gt_bits_hex": inst.table_hex,
        "canonical_hash": inst.canonical_hash,
        "active_vars": list(inst.active_vars),
    }


def test_all_2_and_3_juntas_expr_roundtrip() -> None:
    tables_easy, meta_easy = enumerate_k_juntas(4, 2)
    assert tables_easy.shape == (60, 1)
    assert len(meta_easy) == 60

    tables_med, meta_med = enumerate_k_juntas(6, 3)
    assert tables_med.shape == (4360, 1)
    assert len(meta_med) == 4360

    # Round-trip all 10 2-junta functions on (0, 1) in n_vars=4.
    seen_2 = 0
    for idx, (active_vars, sub_bits) in enumerate(meta_easy):
        if active_vars == (0, 1):
            expr = subtable_to_expr(sub_bits, active_vars)
            re_bits = eval_expr_bits(expr, 4)
            assert np.array_equal(re_bits, tables_easy[idx])
            seen_2 += 1
    assert seen_2 == 10

    # Round-trip all 218 3-junta functions on (0, 1, 2) in n_vars=6.
    seen_3 = 0
    for idx, (active_vars, sub_bits) in enumerate(meta_med):
        if active_vars == (0, 1, 2):
            expr = subtable_to_expr(sub_bits, active_vars)
            re_bits = eval_expr_bits(expr, 6)
            assert np.array_equal(re_bits, tables_med[idx])
            seen_3 += 1
    assert seen_3 == 218


def test_oracle_solves_easy() -> None:
    tables_easy, meta_easy = enumerate_k_juntas(4, 2)
    policy = GreedyOraclePolicy()
    records = []

    for idx, (active_vars, sub_bits) in enumerate(meta_easy):
        bits = tables_easy[idx]
        expr = subtable_to_expr(sub_bits, active_vars)
        row = {
            "instance_id": f"easy_all_{idx:02d}",
            "tier": "easy",
            "domain": "bool_lab",
            "n_vars": 4,
            "k_active": 2,
            "budget": 8,
            "noise_rate": 0.0,
            "modulus": 0,
            "gt_expr": expr,
            "gt_bits_hex": bits_to_hex(bits),
            "active_vars": list(active_vars),
        }
        records.append(policy.run(row, seed=idx))

    metrics = aggregate_eval_metrics(records)
    assert metrics["pass_at_1"] == 1.0
    assert metrics["mean_queries"] <= 6.5
    assert metrics["duplicate_rate"] == 0.0
    assert metrics["valid_syntax_rate"] == 1.0


def test_oracle_solves_medium() -> None:
    cfg = TIER_CONFIGS["medium"]
    policy = GreedyOraclePolicy()
    records = []

    for idx in range(40):
        seed = deterministic_seed("test", "medium", idx)
        circuit = generate_circuit(cfg, seed=seed, instance_id=f"med_{idx:03d}")
        records.append(policy.run(_make_bool_row_from_circuit(circuit), seed=seed))

    metrics = aggregate_eval_metrics(records)
    assert metrics["pass_at_1"] >= 0.98
    assert metrics["valid_syntax_rate"] == 1.0


def test_noisy_version_space_bayesian_update() -> None:
    tables_easy, meta_easy = enumerate_k_juntas(4, 2)
    gt_idx = 17
    gt_bits = tables_easy[gt_idx]
    gt_active, gt_sub = meta_easy[gt_idx]

    vs = VersionSpace(n_vars=4, k_active=2, noise_rate=0.10, seed=42)
    rng = random.Random(12345)

    for _ in range(32):
        x_idx, _ = vs.best_query(exclude_indices=None)
        y_true = eval_point(gt_bits, x_idx)
        y_obs = y_true ^ 1 if rng.random() < 0.10 else y_true
        vs.update(x_idx, y_obs)
        if vs.max_posterior_prob() > 0.95:
            break

    assert vs.max_posterior_prob() > 0.90
    map_idx = int(np.argmax(vs.probs))
    assert vs.metadata[map_idx] == (gt_active, gt_sub)
    pred_bits = eval_expr_bits(vs.map_hypothesis_expr(), 4)
    assert np.array_equal(pred_bits, gt_bits)


def test_info_gain_oracle_beats_random() -> None:
    cfg = TIER_CONFIGS["medium"]
    oracle = GreedyOraclePolicy()
    rand_solver = RandomQuerySolverPolicy()

    oracle_recs = []
    random_recs = []
    for idx in range(25):
        seed = deterministic_seed("compare", "medium", idx)
        circuit = generate_circuit(cfg, seed=seed, instance_id=f"cmp_{idx:03d}")
        row = _make_bool_row_from_circuit(circuit)
        oracle_recs.append(oracle.run(row, seed=seed))
        random_recs.append(rand_solver.run(row, seed=seed))

    oracle_metrics = aggregate_eval_metrics(oracle_recs)
    random_metrics = aggregate_eval_metrics(random_recs)
    assert oracle_metrics["pass_at_1"] > random_metrics["pass_at_1"]
    assert oracle_metrics["mean_bits_per_query"] > random_metrics["mean_bits_per_query"]


def test_behavior_metrics() -> None:
    # 4-bit Gray-code single-bit path: 0 -> 1 -> 3 -> 2 -> 6
    gray_path = [0, 1, 3, 2, 6]
    assert ofat_rate(gray_path, n_vars=4) == 1.0
    assert ofat_rate([0, 3, 12], n_vars=4) == 0.0
    assert ofat_rate([0], n_vars=4) == 0.0

    # Duplicate & noise replication rates
    dup_queries = [0, 1, 0, 2, 1]
    assert duplicate_query_rate(dup_queries) == 2 / 5
    assert duplicate_query_rate([]) == 0.0
    assert noise_replication_rate(dup_queries, [0, 1, 0, 1, 1]) == 2 / 5
    assert noise_replication_rate([], []) == 0.0

    # Active variable focus: path flips bit 0, bit 1, bit 1, bit 2
    # Total flips = 4; active_vars = [0, 1] -> 3 active flips -> 0.75
    assert active_variable_focus(gray_path, active_vars=[0, 1], n_vars=4) == 0.75
    assert active_variable_focus([1, 1], active_vars=[0], n_vars=4) == 0.0

    # Trajectory IG evaluation (also exercise sampled mode with gt_bits for Hard tier)
    cfg_hard = TIER_CONFIGS["hard"]
    hard_circuit = generate_circuit(cfg_hard, seed=77, instance_id="hard_0")
    hard_gt = eval_expr_bits(hard_circuit.expr, cfg_hard.n_vars)
    q_indices = [0, 1, 2, 4, 8, 16]
    q_outputs = [eval_point(hard_gt, idx) for idx in q_indices]
    ig_res = evaluate_trajectory_info_gain(
        q_indices,
        q_outputs,
        n_vars=cfg_hard.n_vars,
        k_active=cfg_hard.k_active,
        gt_bits=hard_gt,
        noise_rate=0.0,
        sample_size=512,
    )
    assert len(ig_res["entropy_curve"]) == len(q_indices) + 1
    assert len(ig_res["ig_per_step"]) == len(q_indices)
    assert ig_res["entropy_curve"][0] >= ig_res["entropy_curve"][-1]
    assert 0.0 <= ig_res["mean_splitting_score"] <= 0.5

    # Aggregate eval metrics
    agg = aggregate_eval_metrics(
        [
            {
                "exact_match": True,
                "valid_syntax": True,
                "queries_used": 5,
                "reward": 1.1,
                "mean_bits_per_query": 0.9,
                "ofat_rate": 0.5,
                "duplicate_rate": 0.0,
                "active_focus": 0.8,
                "mean_splitting_score": 0.45,
                "noise_replication_rate": 0.0,
            },
            {
                "exact_match": False,
                "valid_syntax": True,
                "queries_used": 8,
                "reward": 0.0,
                "mean_bits_per_query": 0.5,
                "ofat_rate": 0.25,
                "duplicate_rate": 0.25,
                "active_focus": 0.4,
                "mean_splitting_score": 0.35,
                "noise_replication_rate": 0.25,
            },
        ]
    )
    assert agg["pass_at_1"] == 0.5
    assert agg["mean_queries"] == 6.5
    assert agg["mean_queries_solved"] == 5.0
    assert agg["splitting_score"] == 0.4
    assert agg["valid_syntax_rate"] == 1.0


def test_sft_trajectory_export_and_mod_law_policies(tmp_path: Path) -> None:
    # 1. SFT trajectory export on Easy circuits
    cfg_easy = TIER_CONFIGS["easy"]
    easy_rows = []
    for idx in range(8):
        seed = deterministic_seed("sft", "easy", idx)
        circuit = generate_circuit(cfg_easy, seed=seed, instance_id=f"sft_easy_{idx}")
        easy_rows.append(_make_bool_row_from_circuit(circuit))

    out_jsonl = tmp_path / "sft.jsonl"
    written = generate_sft_trajectories(easy_rows, out_jsonl, max_samples=5, seed=0)
    assert written == 5
    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5
    sample_obj = json.loads(lines[0])
    assert "messages" in sample_obj
    assistant_msgs = [m["content"] for m in sample_obj["messages"] if m["role"] == "assistant"]
    assert any("<think>" in m and "<tool_call>" in m for m in assistant_msgs)

    # 2. ModLaw policies (Oracle, OFAT, Random)
    mod_rows = [
        _make_mod_row(
            generate_mod_law(n_vars=4, k_active=2 + (i % 2), modulus=5, max_degree=2, budget=16, seed=100 + i)
        )
        for i in range(6)
    ]
    oracle = GreedyOraclePolicy()
    ofat = OFATHeuristicPolicy()
    rand_pol = RandomQuerySolverPolicy()

    oracle_recs = [oracle.run(r, seed=i) for i, r in enumerate(mod_rows)]
    ofat_recs = [ofat.run(r, seed=i) for i, r in enumerate(mod_rows)]
    rand_recs = [rand_pol.run(r, seed=i) for i, r in enumerate(mod_rows)]

    assert all(rec.exact_match for rec in oracle_recs)
    assert all(rec.valid_syntax for rec in ofat_recs)
    assert all(rec.valid_syntax for rec in rand_recs)

    # 3. BoolLab OFAT baseline runs cleanly
    ofat_bool = ofat.run(easy_rows[0], seed=0)
    assert ofat_bool.valid_syntax
    assert active_variables(eval_expr_bits(easy_rows[0]["gt_expr"], 4), 4) == easy_rows[0]["active_vars"]

    # 4. LLM client clean error handling on unavailable endpoint
    llm_multi = MultiTurnLLMPolicy(api_base="http://127.0.0.1:1/v1", model="dummy", timeout=0.5)
    llm_rand = RandomQueryLLMPolicy(api_base="http://127.0.0.1:1/v1", model="dummy", timeout=0.5)
    for pol in (llm_multi, llm_rand):
        try:
            pol.run(easy_rows[0], seed=0)
            raise AssertionError("Expected LLMClientError for unavailable endpoint")
        except LLMClientError as exc:
            assert "unavailable" in str(exc).lower()
