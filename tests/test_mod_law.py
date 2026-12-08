"""Tests for the OOD ModLaw modular algebraic polynomial domain."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from mini_scientist.core.mod_law import (
    MAX_MOD_AST_DEPTH,
    MAX_MOD_AST_NODES,
    MAX_MOD_EXPR_CHARS,
    ModLawEnv,
    ModLawInstance,
    ModLawVerifier,
    ModParseError,
    ModVerifyResult,
    eval_mod_expr_table,
    eval_mod_point,
    eval_mod_table_point,
    generate_mod_law,
    hex_to_mod_table,
    mod_active_variables,
    mod_canonical_hash,
    mod_table_to_hex,
    parse_mod_expr,
)


def _extract_response(msg: dict[str, str] | None) -> dict[str, object]:
    assert msg is not None
    assert msg["role"] == "user"
    match = re.fullmatch(r"<tool_response>(.*)</tool_response>", msg["content"], re.DOTALL)
    assert match is not None
    return json.loads(match.group(1))


@pytest.mark.parametrize(
    "bad_expr",
    [
        "__import__('os')",
        "__import__('os').system('ls')",
        "lambda x0: x0",
        "x0 / x1",
        "x0 // 2",
        "x0 % 5",
        "x0 & x1",
        "x0 | x1",
        "x0 ^ x1",
        "~x0",
        "1.5",
        "x0 + 2.0",
        "True",
        "False",
        "'x0'",
        "None",
        "x99",
        "x4",
        "x00",
        "x01",
        "y0",
        "x0 ** 10",
        "x0 ** 5",
        "x0 ** -1",
        "x0 ** x1",
        "x0 ** (1 + 1)",
        "",
        "   ",
        "x0 + " * (MAX_MOD_AST_DEPTH + 1) + "x1",
        " + ".join(["x0"] * 22),
        "x0" + " + x1" * 65,
    ],
)
def test_mod_parser_safety(bad_expr: str) -> None:
    with pytest.raises(ModParseError):
        parse_mod_expr(bad_expr, n_vars=4, modulus=5)


def test_mod_parser_boundary_and_types() -> None:
    with pytest.raises(ModParseError):
        parse_mod_expr(None, n_vars=4, modulus=5)  # type: ignore[arg-type]
    with pytest.raises(ModParseError):
        parse_mod_expr("x0", n_vars=0, modulus=5)
    with pytest.raises(ModParseError):
        parse_mod_expr("x0", n_vars=4, modulus=1)

    assert len("x0" + " + x1" * 65) > MAX_MOD_EXPR_CHARS
    assert len(" + ".join(["x0"] * 22)) <= MAX_MOD_EXPR_CHARS
    # Depth exactly MAX_MOD_AST_DEPTH (11 nested unary '-' over leaf x0) is accepted.
    ok_expr = "-" * (MAX_MOD_AST_DEPTH - 1) + "x0"
    tree = parse_mod_expr(ok_expr, n_vars=4, modulus=5)
    assert tree is not None
    # Depth 13 (> MAX_MOD_AST_DEPTH) is rejected.
    with pytest.raises(ModParseError):
        parse_mod_expr("-" * MAX_MOD_AST_DEPTH + "x0", n_vars=4, modulus=5)
    # Exponents 0..4 are accepted.
    for exp in range(5):
        parse_mod_expr(f"x0 ** {exp}", n_vars=2, modulus=5)

    # Balanced tree of 16 leaves has 63 AST nodes (<= MAX_MOD_AST_NODES=64) and depth 5.
    eight = "((x0 + x0) + (x0 + x0)) + ((x0 + x0) + (x0 + x0))"
    sixteen = f"({eight}) + ({eight})"
    assert parse_mod_expr(sixteen, n_vars=2, modulus=5, max_nodes=MAX_MOD_AST_NODES) is not None
    # 17 leaves -> 67 AST nodes (> MAX_MOD_AST_NODES=64).
    with pytest.raises(ModParseError):
        parse_mod_expr(f"({sixteen}) + x0", n_vars=2, modulus=5, max_nodes=MAX_MOD_AST_NODES)


def test_mod_equivalence_identities() -> None:
    n_vars = 3
    modulus = 5

    # Polynomial algebraic identities mod 5
    t_sq_a = eval_mod_expr_table("(x0 + x1) ** 2", n_vars, modulus)
    t_sq_b = eval_mod_expr_table("x0**2 + 2*x0*x1 + x1**2", n_vars, modulus)
    assert t_sq_a.dtype == np.uint8
    assert t_sq_a.shape == (modulus**n_vars,)
    assert np.array_equal(t_sq_a, t_sq_b)

    # Scalar reduction mod 5
    assert np.array_equal(
        eval_mod_expr_table("6*x0", n_vars, modulus),
        eval_mod_expr_table("x0", n_vars, modulus),
    )
    assert np.array_equal(
        eval_mod_expr_table("x0 + 5", n_vars, modulus),
        eval_mod_expr_table("x0", n_vars, modulus),
    )
    assert np.array_equal(
        eval_mod_expr_table("-x0", n_vars, modulus),
        eval_mod_expr_table("4*x0", n_vars, modulus),
    )

    # Indexing convention: x0 is least significant digit in base modulus
    expr = "2*x0 + x1**2 + 3*x2"
    table = eval_mod_expr_table(expr, n_vars, modulus)
    for x2 in range(modulus):
        for x1 in range(modulus):
            for x0 in range(modulus):
                idx = x0 + x1 * modulus + x2 * (modulus**2)
                inputs = {"x0": x0, "x1": x1, "x2": x2}
                expected = (2 * x0 + x1**2 + 3 * x2) % modulus
                assert int(table[idx]) == expected
                assert eval_mod_point(expr, inputs, n_vars, modulus) == expected
                assert eval_mod_table_point(table, inputs, n_vars, modulus) == expected

    # Hex roundtrip, active variables, and canonical hash
    hex_str = mod_table_to_hex(table)
    assert np.array_equal(hex_to_mod_table(hex_str, n_vars, modulus), table)
    assert mod_active_variables(t_sq_a, n_vars, modulus) == [0, 1]
    assert mod_active_variables(eval_mod_expr_table("3", n_vars, modulus), n_vars, modulus) == []
    assert mod_canonical_hash(t_sq_a, n_vars, modulus) == mod_canonical_hash(
        t_sq_b, n_vars, modulus
    )

    # Verifier equivalence & reward behavior
    verifier = ModLawVerifier()
    res_eq = verifier.verify(
        expr="x0**2 + 2*x0*x1 + x1**2",
        gt_table=t_sq_a,
        n_vars=n_vars,
        modulus=modulus,
        queries_used=8,
        budget=16,
    )
    assert isinstance(res_eq, ModVerifyResult)
    assert res_eq.valid_syntax is True
    assert res_eq.exact_match is True
    assert res_eq.accuracy_all == 1.0
    assert res_eq.reward == pytest.approx(1.0 + 0.25 * (16 - 8) / 16)

    res_wrong = verifier.verify(
        expr="x0 + x1",
        gt_table=t_sq_a,
        n_vars=n_vars,
        modulus=modulus,
        queries_used=4,
        budget=16,
    )
    assert res_wrong.valid_syntax is True
    assert res_wrong.exact_match is False
    assert 0.0 < res_wrong.accuracy_all < 1.0
    assert res_wrong.reward == pytest.approx(0.0)

    res_bad = verifier.verify(
        expr="x0 / x1",
        gt_table=t_sq_a,
        n_vars=n_vars,
        modulus=modulus,
        queries_used=4,
        budget=16,
    )
    assert res_bad.valid_syntax is False
    assert res_bad.reward == pytest.approx(-0.20)


def test_generate_mod_law_non_degeneracy_and_determinism() -> None:
    for seed in range(20):
        inst_a = generate_mod_law(
            n_vars=4,
            k_active=2,
            modulus=5,
            max_degree=2,
            budget=16,
            seed=seed,
        )
        inst_b = generate_mod_law(
            n_vars=4,
            k_active=2,
            modulus=5,
            max_degree=2,
            budget=16,
            seed=seed,
        )
        assert inst_a == inst_b
        assert len(inst_a.active_vars) == 2
        assert parse_mod_expr(inst_a.expr, inst_a.n_vars, inst_a.modulus) is not None

        table = eval_mod_expr_table(inst_a.expr, inst_a.n_vars, inst_a.modulus)
        assert not bool(np.all(table == table[0]))
        assert mod_active_variables(table, inst_a.n_vars, inst_a.modulus) == list(
            inst_a.active_vars
        )
        assert mod_table_to_hex(table) == inst_a.table_hex
        assert mod_canonical_hash(table, inst_a.n_vars, inst_a.modulus) == inst_a.canonical_hash

    # Also verify k_active=3 with modulus=7 and max_degree=2
    inst_p7 = generate_mod_law(
        n_vars=4,
        k_active=3,
        modulus=7,
        max_degree=2,
        budget=16,
        seed=42,
        instance_id="p7_test",
    )
    assert inst_p7.instance_id == "p7_test"
    t7 = hex_to_mod_table(inst_p7.table_hex, 4, 7)
    assert mod_active_variables(t7, 4, 7) == list(inst_p7.active_vars)


def test_mod_law_env_multi_turn_and_budget() -> None:
    n_vars = 4
    modulus = 5
    gt_expr = "2*x0 + x1**2"
    gt_table = eval_mod_expr_table(gt_expr, n_vars, modulus)
    instance = ModLawInstance(
        instance_id="mod_test_0",
        n_vars=n_vars,
        k_active=2,
        modulus=modulus,
        max_degree=2,
        budget=4,
        noise_rate=0.0,
        expr=gt_expr,
        active_vars=(0, 1),
        canonical_hash=mod_canonical_hash(gt_table, n_vars, modulus),
        table_hex=mod_table_to_hex(gt_table),
    )

    # 1) Multi-turn solve trajectory with invalid input, malformed call, and exact submission
    env = ModLawEnv()
    messages = env.reset(instance, seed=0)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "mod 5" in messages[0]["content"]

    # Turn 1: Valid experiment (0, 0, 0, 0) -> 0
    msg, reward, done, info = env.step(
        '<think>Baseline</think><tool_call>{"name": "run_experiment", '
        '"arguments": {"inputs": {"x0": 0, "x1": 0, "x2": 0, "x3": 0}}}</tool_call>'
    )
    assert not done and reward == 0.0
    resp = _extract_response(msg)
    assert resp["output"] == 0
    assert resp["queries_used"] == 1
    assert resp["queries_remaining"] == 3

    # Turn 2: Out-of-range input (>= modulus) -> malformed error without consuming query budget
    msg, reward, done, info = env.step(
        '<tool_call>{"name": "run_experiment", '
        '"arguments": {"inputs": {"x0": 5, "x1": 0, "x2": 0, "x3": 0}}}</tool_call>'
    )
    assert not done and reward == 0.0
    resp = _extract_response(msg)
    assert "error" in resp
    assert resp["queries_used"] == 1
    assert info["malformed_calls"] == 1

    # Turn 3: Malformed JSON -> malformed error without consuming query budget
    msg, reward, done, info = env.step("<tool_call>{not valid json</tool_call>")
    assert not done and reward == 0.0
    resp = _extract_response(msg)
    assert "error" in resp
    assert resp["queries_used"] == 1
    assert info["malformed_calls"] == 2

    # Turn 4: Valid experiment (1, 2, 0, 0) -> (2*1 + 4) % 5 = 1
    msg, reward, done, info = env.step(
        '<tool_call>{"name": "run_experiment", '
        '"arguments": {"inputs": {"x0": 1, "x1": 2, "x2": 0, "x3": 0}}}</tool_call>'
    )
    assert not done
    resp = _extract_response(msg)
    assert resp["output"] == 1
    assert resp["queries_used"] == 2
    assert resp["queries_remaining"] == 2

    # Turn 5: Submit equivalent algebraic form: 2*x0 + x1*x1 + 5
    msg, reward, done, info = env.step(
        '<tool_call>{"name": "submit_hypothesis", '
        '"arguments": {"expression": "2*x0 + x1*x1 + 5"}}</tool_call>'
    )
    assert msg is None
    assert done is True
    assert info["exact_match"] is True
    assert info["valid_syntax"] is True
    assert info["queries_used"] == 2
    assert info["malformed_calls"] == 2
    # Reward: 1.0 + 0.25 * (4 - 2) / 4 - 2 * 0.02 = 1.125 - 0.04 = 1.085
    assert reward == pytest.approx(1.085)

    # 2) Budget exhaustion and T_max = B + 2 enforcement
    env2 = ModLawEnv()
    env2.reset(instance, seed=0)  # budget = 4, T_max = 6
    for q in range(4):
        msg, reward, done, _ = env2.step(
            f'<tool_call>{{"name": "run_experiment", "arguments": {{"inputs": '
            f'{{"x0": {q}, "x1": 0, "x2": 0, "x3": 0}}}}}}</tool_call>'
        )
        assert not done
        assert _extract_response(msg)["queries_remaining"] == 4 - (q + 1)

    # Turn 5 (over budget): run_experiment returns error without consuming budget
    msg, reward, done, info = env2.step(
        '<tool_call>{"name": "run_experiment", '
        '"arguments": {"inputs": {"x0": 4, "x1": 0, "x2": 0, "x3": 0}}}</tool_call>'
    )
    assert not done
    resp = _extract_response(msg)
    assert "error" in resp
    assert resp["queries_used"] == 4
    assert resp["queries_remaining"] == 0

    # Turn 6 (= T_max = B + 2) without submission forces termination with -0.20 penalty
    msg, reward, done, info = env2.step(
        '<tool_call>{"name": "run_experiment", '
        '"arguments": {"inputs": {"x0": 4, "x1": 0, "x2": 0, "x3": 0}}}</tool_call>'
    )
    assert msg is None
    assert done is True
    assert info["done_reason"] == "max_turns"
    assert reward == pytest.approx(-0.20)
