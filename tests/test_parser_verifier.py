"""Tests for safe Boolean parsing, bit-packed truth tables, and sub-ms verification."""

from __future__ import annotations

import time

import numpy as np
import pytest

from mini_scientist.core.parser import (
    MAX_AST_DEPTH,
    MAX_AST_NODES,
    MAX_EXPR_CHARS,
    ParseError,
    count_ast_stats,
    parse_boolean_expr,
)
from mini_scientist.core.truth_table import (
    active_variables,
    all_influences,
    bits_to_hex,
    canonical_hash,
    eval_expr_bits,
    eval_point,
    get_basis,
    hex_to_bits,
    index_to_inputs,
    inputs_to_index,
    output_balance,
    p_equivalence_canonical,
    p_equivalence_hash,
    popcount_bits,
    restrict_to_active,
    subtable_to_expr,
    variable_influence,
)
from mini_scientist.core.verifier import BoolLabVerifier, VerifyResult


@pytest.mark.parametrize(
    "bad_expr",
    [
        "__import__('os')",
        "__import__('os').system('ls')",
        "lambda x0: x0",
        "True",
        "False",
        "1.5",
        "'x0'",
        "None",
        "2",
        "-1",
        "x0 + x1",
        "x0 and x1",
        "x0 or x1",
        "not x0",
        "x0 == x1",
        "x99",
        "x4",
        "x00",
        "x01",
        "x-1",
        "y0",
        "",
        "   ",
        "~" * MAX_AST_DEPTH + "x0",  # depth = 13 > 12
        " & ".join(["x0"] * 22),  # 64+ AST nodes
        "x0" + " & x1" * 65,  # > 256 chars
    ],
)
def test_parser_rejects_unsafe(bad_expr: str) -> None:
    with pytest.raises(ParseError):
        parse_boolean_expr(bad_expr, n_vars=4)


def test_parser_accepts_boundary_and_rejects_non_string() -> None:
    with pytest.raises(ParseError):
        parse_boolean_expr(None, n_vars=4)  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        parse_boolean_expr("x0", n_vars=0)

    # Depth == 12 (11 unary ~ over leaf x0) is allowed; 12 unary ~ (depth 13) is rejected.
    ok_tree = parse_boolean_expr("~" * (MAX_AST_DEPTH - 1) + "x0", n_vars=4)
    nodes, depth = count_ast_stats(ok_tree)
    assert depth == MAX_AST_DEPTH
    assert nodes <= MAX_AST_NODES
    assert len("~" * (MAX_AST_DEPTH - 1) + "x0") <= MAX_EXPR_CHARS


def test_equivalence_identities() -> None:
    # De Morgan's laws
    assert np.array_equal(eval_expr_bits("~(x0 & x1)", 4), eval_expr_bits("~x0 | ~x1", 4))
    assert np.array_equal(eval_expr_bits("~(x0 | x1)", 4), eval_expr_bits("~x0 & ~x1", 4))

    # Distributivity
    assert np.array_equal(
        eval_expr_bits("x0 & (x1 | x2)", 4),
        eval_expr_bits("(x0 & x1) | (x0 & x2)", 4),
    )

    # XOR equivalence
    assert np.array_equal(
        eval_expr_bits("x0 ^ x1", 4),
        eval_expr_bits("(x0 & ~x1) | (~x0 & x1)", 4),
    )

    # Constants
    assert np.array_equal(eval_expr_bits("x0 ^ x0", 4), eval_expr_bits("0", 4))
    assert np.array_equal(eval_expr_bits("x0 | ~x0", 4), eval_expr_bits("1", 4))

    # n_vars < 6 upper-bit masking invariants
    for n in (1, 2, 4, 5):
        ones = eval_expr_bits("1", n)
        zeros = eval_expr_bits("0", n)
        inv_zero = eval_expr_bits("~0", n)
        inv_x0 = eval_expr_bits("~x0", n)
        assert np.array_equal(ones, inv_zero)
        assert popcount_bits(ones, n) == (1 << n)
        assert popcount_bits(zeros, n) == 0
        assert popcount_bits(inv_x0, n) == (1 << (n - 1))
        assert output_balance(inv_x0, n) == 0.5
        assert int(ones[0]) == (1 << (1 << n)) - 1
        assert np.array_equal(hex_to_bits(bits_to_hex(inv_x0), n), inv_x0)

    # Point indexing and basis read-only property
    basis = get_basis(4)
    assert not basis[0].flags.writeable
    bits = eval_expr_bits("(x0 & ~x2) ^ x3", 4)
    for idx in range(16):
        inp = index_to_inputs(idx, 4)
        assert inputs_to_index(inp, n_vars=4) == idx
        expected = (inp["x0"] & (1 - inp["x2"])) ^ inp["x3"]
        assert eval_point(bits, idx) == expected

    # Multi-word (n_vars >= 7) influence verification against exact point flips
    bits8 = eval_expr_bits("(x0 & x3) ^ x6 ^ ~x7", 8)
    infs = all_influences(bits8, 8)
    for var_idx in range(8):
        diffs = sum(
            eval_point(bits8, x) != eval_point(bits8, x ^ (1 << var_idx)) for x in range(256)
        )
        assert infs[var_idx] == pytest.approx(diffs / 256.0)
        assert variable_influence(bits8, 8, var_idx) == pytest.approx(diffs / 256.0)
    assert active_variables(bits8, 8) == [0, 3, 6, 7]


def test_verifier_rewards_and_anti_hacking() -> None:
    verifier = BoolLabVerifier()
    n_vars = 4
    gt_bits = eval_expr_bits("x0 & x1", n_vars)  # 25% 1s, 75% 0s

    # Exact match with efficiency bonus: 1.0 + 0.25 * (8 - 6) / 8 = 1.0625
    res = verifier.verify(
        expr="x1 & x0",
        gt_bits=gt_bits,
        n_vars=n_vars,
        queries_used=6,
        budget=8,
        queried_indices={0, 1, 2, 3, 4, 5},
    )
    assert isinstance(res, VerifyResult)
    assert res.valid_syntax is True
    assert res.exact_match is True
    assert res.accuracy_all == 1.0
    assert res.accuracy_unqueried == 1.0
    assert res.balanced_accuracy == 1.0
    assert res.reward == pytest.approx(1.0625)

    # Constant 0 prediction gets 0.0 reward (no partial credit by default)
    const_zero = verifier.verify(
        expr="0",
        gt_bits=gt_bits,
        n_vars=n_vars,
        queries_used=0,
        budget=8,
        queried_indices=set(),
    )
    assert const_zero.valid_syntax is True
    assert const_zero.exact_match is False
    assert const_zero.accuracy_all == pytest.approx(0.75)
    assert const_zero.balanced_accuracy == pytest.approx(0.50)
    assert const_zero.reward == pytest.approx(0.0)

    # Duplicate penalty when noise_rate == 0.0 (capped at -0.10) vs disabled when noise_rate > 0
    dup_clean = verifier.verify(
        expr="x0 & x1",
        gt_bits=gt_bits,
        n_vars=n_vars,
        queries_used=8,
        budget=8,
        queried_indices={0, 1, 2, 3},
        duplicate_queries=7,  # 7 * 0.02 = 0.14 -> capped at 0.10
        noise_rate=0.0,
    )
    assert dup_clean.reward == pytest.approx(0.90)

    dup_noisy = verifier.verify(
        expr="x0 & x1",
        gt_bits=gt_bits,
        n_vars=n_vars,
        queries_used=8,
        budget=8,
        queried_indices={0, 1, 2, 3},
        duplicate_queries=7,
        noise_rate=0.1,
    )
    assert dup_noisy.reward == pytest.approx(1.0)

    # Malformed call penalty cap (-0.10)
    malformed_res = verifier.verify(
        expr="x0 & x1",
        gt_bits=gt_bits,
        n_vars=n_vars,
        queries_used=8,
        budget=8,
        queried_indices={0},
        malformed_calls=12,
    )
    assert malformed_res.reward == pytest.approx(0.90)

    # Missing submission (-0.20)
    missing_res = verifier.verify(
        expr="",
        gt_bits=gt_bits,
        n_vars=n_vars,
        queries_used=4,
        budget=8,
        queried_indices={0, 1, 2, 3},
        no_submission=True,
    )
    assert missing_res.valid_syntax is False
    assert missing_res.exact_match is False
    assert missing_res.reward == pytest.approx(-0.20)
    assert missing_res.error is not None

    # Unparseable submission also incurs -0.20 missing submission penalty
    bad_syntax_res = verifier.verify(
        expr="x0 + x1",
        gt_bits=gt_bits,
        n_vars=n_vars,
        queries_used=4,
        budget=8,
        queried_indices={0, 1},
    )
    assert bad_syntax_res.valid_syntax is False
    assert bad_syntax_res.reward == pytest.approx(-0.20)

    # Partial credit ablation: constant 0 still gets 0.0, informative hypothesis capped <= 0.30
    partial_zero = verifier.verify(
        expr="0",
        gt_bits=gt_bits,
        n_vars=n_vars,
        queries_used=2,
        budget=8,
        queried_indices={0, 1},
        enable_partial_credit=True,
    )
    assert partial_zero.reward == pytest.approx(0.0)

    partial_x0 = verifier.verify(
        expr="x0",
        gt_bits=gt_bits,
        n_vars=n_vars,
        queries_used=2,
        budget=8,
        queried_indices={0, 1},
        enable_partial_credit=True,
        partial_credit_cap=0.30,
    )
    assert 0.0 < partial_x0.reward <= 0.30


def test_verifier_latency() -> None:
    verifier = BoolLabVerifier()
    n_vars = 10
    gt_expr = "(x1 & ~x4) ^ (x7 | x9)"
    gt_bits = eval_expr_bits(gt_expr, n_vars)
    queried = set(range(28))

    exprs = [
        "(x1 & ~x4) ^ (x7 | x9)",  # exact match
        "(x1 & x4) ^ (x7 | x9)",  # non-matching
    ]

    # Warm up lru_cache basis once before measuring steady-state latency
    verifier.verify(exprs[0], gt_bits, n_vars, 12, 28, queried)

    start = time.perf_counter()
    for i in range(1000):
        res = verifier.verify(
            expr=exprs[i & 1],
            gt_bits=gt_bits,
            n_vars=n_vars,
            queries_used=12,
            budget=28,
            queried_indices=queried,
        )
        assert res.valid_syntax is True
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 500.0, f"1000 verifications took {elapsed_ms:.2f} ms (limit: 500 ms)"


def test_p_equivalence_canonicalization() -> None:
    bits_a = eval_expr_bits("x0 & x1", 4)
    bits_b = eval_expr_bits("x2 & x3", 4)
    bits_xor = eval_expr_bits("x0 ^ x1", 4)

    assert canonical_hash(bits_a, 4) != canonical_hash(bits_b, 4)
    assert p_equivalence_hash(bits_a, 4) == p_equivalence_hash(bits_b, 4)
    assert p_equivalence_hash(bits_a, 4) != p_equivalence_hash(bits_xor, 4)

    act_a, sub_a = restrict_to_active(bits_a, 4)
    act_b, sub_b = restrict_to_active(bits_b, 4)
    assert act_a == [0, 1]
    assert act_b == [2, 3]
    assert p_equivalence_canonical(sub_a, 2) == p_equivalence_canonical(sub_b, 2)

    # Permutation invariance for asymmetric 3-variable function
    bits_p1 = eval_expr_bits("(x0 & ~x1) ^ x2", 5)
    bits_p2 = eval_expr_bits("(x4 & ~x0) ^ x2", 5)
    assert p_equivalence_hash(bits_p1, 5) == p_equivalence_hash(bits_p2, 5)

    # k_active == 0 and guard against k_active > 6
    assert p_equivalence_canonical(0, 0) == 0
    assert p_equivalence_canonical(1, 0) == 1
    assert p_equivalence_hash(eval_expr_bits("0", 4), 4) != p_equivalence_hash(
        eval_expr_bits("1", 4), 4
    )
    with pytest.raises(ValueError):
        p_equivalence_canonical(0, 7)


def test_subtable_to_expr_roundtrip() -> None:
    # k = 0 constants
    assert subtable_to_expr(0, []) == "0"
    assert subtable_to_expr(1, []) == "1"

    # All 16 truth tables for k = 2 mapped onto non-contiguous variables [1, 3]
    n_vars = 4
    active_k2 = [1, 3]
    for sub_bits in range(16):
        expr = subtable_to_expr(sub_bits, active_k2)
        bits = eval_expr_bits(expr, n_vars)
        _, roundtrip_sub = restrict_to_active(bits, n_vars, active_vars=active_k2)
        assert roundtrip_sub == sub_bits

    # All 256 truth tables for k = 3 mapped onto [0, 2, 4]
    n_vars_5 = 5
    active_k3 = [0, 2, 4]
    for sub_bits in range(256):
        expr = subtable_to_expr(sub_bits, active_k3)
        bits = eval_expr_bits(expr, n_vars_5)
        _, roundtrip_sub = restrict_to_active(bits, n_vars_5, active_vars=active_k3)
        assert roundtrip_sub == sub_bits

    # Representative and challenging k = 4 truth tables
    for sub_bits in (0x0000, 0xFFFF, 0x6996, 0x17E8, 0xCAFE, 0x0116, 0x817E):
        expr = subtable_to_expr(sub_bits, [0, 1, 2, 3])
        bits = eval_expr_bits(expr, 4)
        assert int(bits[0]) == sub_bits
