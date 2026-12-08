"""Bit-packed uint64 truth-table evaluator, influence analyzer, and P-canonicalizer."""

from __future__ import annotations

import ast
import hashlib
from collections.abc import Mapping, Sequence
from functools import lru_cache
from itertools import permutations

import numpy as np

from mini_scientist.core.parser import parse_boolean_expr

_ALL_ONES_U64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def _validate_n_vars(n_vars: int) -> None:
    if n_vars < 1:
        raise ValueError(f"n_vars must be >= 1, got {n_vars}")


def _word_count(n_vars: int) -> int:
    _validate_n_vars(n_vars)
    return max(1, (1 << n_vars) // 64)


def _domain_mask_int(n_vars: int) -> int:
    if n_vars < 6:
        return (1 << (1 << n_vars)) - 1
    return 0xFFFFFFFFFFFFFFFF


@lru_cache(maxsize=32)
def get_basis(n_vars: int) -> tuple[np.ndarray, ...]:
    """Return ``n_vars`` read-only ``uint64`` basis vectors of shape ``(W,)``."""
    _validate_n_vars(n_vars)
    n_words = _word_count(n_vars)
    n_inputs = 1 << n_vars
    basis: list[np.ndarray] = []

    for var_idx in range(n_vars):
        if var_idx < 6:
            pattern = 0
            limit = min(64, n_inputs)
            for b in range(limit):
                if (b >> var_idx) & 1:
                    pattern |= 1 << b
            arr = np.full(n_words, np.uint64(pattern), dtype=np.uint64)
        else:
            word_indices = np.arange(n_words, dtype=np.uint64)
            bit_set = ((word_indices >> np.uint64(var_idx - 6)) & np.uint64(1)) != 0
            arr = np.where(bit_set, _ALL_ONES_U64, np.uint64(0)).astype(np.uint64)
        arr.setflags(write=False)
        basis.append(arr)

    return tuple(basis)


def _validate_bit(val: object) -> int:
    if isinstance(val, bool) or val not in (0, 1):
        raise ValueError(f"Expected bit 0 or 1, got {val!r}")
    return int(val)


def inputs_to_index(
    inputs: Mapping[str, int] | Sequence[int],
    n_vars: int | None = None,
) -> int:
    """Convert a variable mapping or bit sequence into its truth-table bit index."""
    if isinstance(inputs, (str, bytes)):
        raise TypeError("inputs must be a Mapping or Sequence of bits, not str/bytes")

    idx = 0
    if isinstance(inputs, Mapping):
        if n_vars is None:
            n_vars = len(inputs)
        _validate_n_vars(n_vars)
        if len(inputs) != n_vars:
            raise ValueError(f"Expected {n_vars} variables, got {len(inputs)}")
        for i in range(n_vars):
            key = f"x{i}"
            if key not in inputs:
                raise ValueError(f"Missing variable {key!r} in inputs")
            bit = _validate_bit(inputs[key])
            if bit:
                idx |= 1 << i
        return idx

    if n_vars is None:
        n_vars = len(inputs)
    _validate_n_vars(n_vars)
    if len(inputs) != n_vars:
        raise ValueError(f"Expected {n_vars} bits, got {len(inputs)}")
    for i, val in enumerate(inputs):
        bit = _validate_bit(val)
        if bit:
            idx |= 1 << i
    return idx


def index_to_inputs(index: int, n_vars: int) -> dict[str, int]:
    """Convert a truth-table bit index into ``{'x0': ..., ..., 'x{n-1}': ...}``."""
    _validate_n_vars(n_vars)
    n_inputs = 1 << n_vars
    if not (0 <= index < n_inputs):
        raise ValueError(f"index {index} out of range [0, {n_inputs})")
    return {f"x{i}": (index >> i) & 1 for i in range(n_vars)}


def eval_ast_bits(tree: ast.Expression, n_vars: int) -> np.ndarray:
    """Evaluate a validated Boolean ``ast.Expression`` into bit-packed ``uint64`` words."""
    _validate_n_vars(n_vars)
    basis = get_basis(n_vars)
    n_words = _word_count(n_vars)
    mask_u64 = np.uint64(_domain_mask_int(n_vars)) if n_vars < 6 else None
    ones_u64 = mask_u64 if mask_u64 is not None else _ALL_ONES_U64

    def _eval(node: ast.AST) -> np.ndarray:
        if isinstance(node, ast.Name):
            return basis[int(node.id[1:])]
        if isinstance(node, ast.Constant):
            fill = ones_u64 if node.value == 1 else np.uint64(0)
            return np.full(n_words, fill, dtype=np.uint64)
        if isinstance(node, ast.UnaryOp):
            res = ~_eval(node.operand)
            if mask_u64 is not None:
                res &= mask_u64
            return res
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            op = node.op
            if isinstance(op, ast.BitAnd):
                return left & right
            if isinstance(op, ast.BitOr):
                return left | right
            if isinstance(op, ast.BitXor):
                return left ^ right
            raise TypeError(f"Unsupported binary operator: {type(op).__name__}")
        raise TypeError(f"Unsupported AST node: {type(node).__name__}")

    result = _eval(tree.body)
    if not result.flags.writeable:
        return result.copy()
    return result


def eval_expr_bits(expr: str, n_vars: int) -> np.ndarray:
    """Parse and evaluate a Boolean expression string into bit-packed ``uint64`` words."""
    tree = parse_boolean_expr(expr, n_vars)
    return eval_ast_bits(tree, n_vars)


def eval_point(bits: np.ndarray, index: int) -> int:
    """Return the bit value (``0`` or ``1``) at ``index`` in O(1) time."""
    if index < 0 or (index >> 6) >= len(bits):
        raise IndexError(f"Bit index {index} out of range for {len(bits)} words")
    return (int(bits[index >> 6]) >> (index & 63)) & 1


def bits_to_hex(bits: np.ndarray) -> str:
    """Serialize bit-packed truth-table words into little-endian hex."""
    return np.asarray(bits, dtype="<u8").tobytes().hex()


def hex_to_bits(hex_str: str, n_vars: int) -> np.ndarray:
    """Deserialize little-endian hex into a ``uint64`` truth-table array of shape ``(W,)``."""
    n_words = _word_count(n_vars)
    raw = bytes.fromhex(hex_str)
    expected_bytes = n_words * 8
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Expected {expected_bytes} bytes for n_vars={n_vars}, got {len(raw)}"
        )
    arr = np.frombuffer(raw, dtype="<u8").astype(np.uint64, copy=True)
    if n_vars < 6:
        arr[0] &= np.uint64(_domain_mask_int(n_vars))
    return arr


def popcount_bits(bits: np.ndarray, n_vars: int) -> int:
    """Count the number of ``1`` outputs across the ``2**n_vars`` domain."""
    _validate_n_vars(n_vars)
    if n_vars < 6:
        return (int(bits[0]) & _domain_mask_int(n_vars)).bit_count()
    return sum(w.bit_count() for w in bits.tolist())


def output_balance(bits: np.ndarray, n_vars: int) -> float:
    """Return the fraction of ``2**n_vars`` inputs where the function outputs ``1``."""
    return popcount_bits(bits, n_vars) / (1 << n_vars)


def variable_influence(bits: np.ndarray, n_vars: int, var_idx: int) -> float:
    """Return ``Pr_x[f(x) != f(x ^ (1 << var_idx))]`` using vectorized ``uint64`` ops."""
    _validate_n_vars(n_vars)
    if not (0 <= var_idx < n_vars):
        raise ValueError(f"var_idx {var_idx} out of range for n_vars={n_vars}")

    if var_idx < 6:
        shift = np.uint64(1 << var_idx)
        even_mask = ~get_basis(n_vars)[var_idx]
        if n_vars < 6:
            even_mask &= np.uint64(_domain_mask_int(n_vars))
        diff = (bits ^ (bits >> shift)) & even_mask
        pair_diffs = sum(w.bit_count() for w in diff.tolist())
    else:
        stride = 1 << (var_idx - 6)
        blocks = bits.reshape(-1, 2 * stride)
        diff = blocks[:, :stride] ^ blocks[:, stride:]
        pair_diffs = sum(w.bit_count() for w in diff.ravel().tolist())

    return (2 * pair_diffs) / (1 << n_vars)


def all_influences(bits: np.ndarray, n_vars: int) -> list[float]:
    """Return variable influences ``[Inf_0(f), ..., Inf_{n-1}(f)]``."""
    _validate_n_vars(n_vars)
    return [variable_influence(bits, n_vars, i) for i in range(n_vars)]


def active_variables(bits: np.ndarray, n_vars: int) -> list[int]:
    """Return sorted indices of variables with strictly positive influence."""
    _validate_n_vars(n_vars)
    return [i for i in range(n_vars) if variable_influence(bits, n_vars, i) > 0.0]


def restrict_to_active(
    bits: np.ndarray,
    n_vars: int,
    active_vars: Sequence[int] | None = None,
) -> tuple[list[int], int]:
    """Restrict ``bits`` to ``active_vars`` (inactive vars fixed to 0).

    Returns ``(sorted_active_vars, sub_bits_int)`` where bit ``sub_idx`` of
    ``sub_bits_int`` equals ``f`` evaluated with ``sorted_active_vars[j]`` set
    to bit ``j`` of ``sub_idx``.
    """
    _validate_n_vars(n_vars)
    if active_vars is None:
        sorted_active = active_variables(bits, n_vars)
    else:
        sorted_active = sorted(set(active_vars))
        for v in sorted_active:
            if not (0 <= v < n_vars):
                raise ValueError(f"Active variable {v} out of range for n_vars={n_vars}")

    k = len(sorted_active)
    sub_bits_int = 0
    for sub_idx in range(1 << k):
        full_idx = 0
        for j, var_idx in enumerate(sorted_active):
            if (sub_idx >> j) & 1:
                full_idx |= 1 << var_idx
        if eval_point(bits, full_idx):
            sub_bits_int |= 1 << sub_idx

    return sorted_active, sub_bits_int


@lru_cache(maxsize=8)
def _perm_index_tables(k_active: int) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Precompute ``(old_idx, 1 << new_idx)`` tables for all ``k_active!`` permutations."""
    n_sub = 1 << k_active
    tables: list[tuple[tuple[int, int], ...]] = []
    for perm in permutations(range(k_active)):
        pairs: list[tuple[int, int]] = []
        for new_idx in range(n_sub):
            old_idx = 0
            for j in range(k_active):
                if (new_idx >> j) & 1:
                    old_idx |= 1 << perm[j]
            pairs.append((old_idx, 1 << new_idx))
        tables.append(tuple(pairs))
    return tuple(tables)


@lru_cache(maxsize=4)
def _perm_numpy_table(k_active: int) -> np.ndarray:
    """Precompute ``(k_active!, 2**k_active)`` source-index matrix for vectorized P-canon."""
    n_sub = 1 << k_active
    rows: list[list[int]] = []
    for perm in permutations(range(k_active)):
        row = []
        for new_idx in range(n_sub):
            old_idx = 0
            for j in range(k_active):
                if (new_idx >> j) & 1:
                    old_idx |= 1 << perm[j]
            row.append(old_idx)
        rows.append(row)
    return np.array(rows, dtype=np.intp)


def p_equivalence_canonical(sub_bits: int, k_active: int) -> int:
    """Return the minimum ``2**k_active``-bit integer over all ``k_active!`` permutations."""
    if k_active < 0 or k_active > 6:
        raise ValueError(f"k_active must be in [0, 6], got {k_active}")

    sub_bits &= (1 << (1 << k_active)) - 1
    if k_active <= 1:
        return sub_bits

    if k_active <= 4:
        best = sub_bits
        for pairs in _perm_index_tables(k_active):
            val = 0
            for old_idx, new_bit in pairs:
                if (sub_bits >> old_idx) & 1:
                    val |= new_bit
            if val < best:
                best = val
        return best

    n_sub = 1 << k_active
    bits_vec = np.array([(sub_bits >> i) & 1 for i in range(n_sub)], dtype=np.uint64)
    perm_mat = _perm_numpy_table(k_active)
    weights = np.uint64(1) << np.arange(n_sub, dtype=np.uint64)
    permuted = (bits_vec[perm_mat] * weights).sum(axis=1)
    return int(permuted.min())


def canonical_hash(bits: np.ndarray, n_vars: int) -> str:
    """Return 16-byte blake2b hex digest of ``(n_vars, truth_table_hex)``."""
    payload = f"{n_vars}:{bits_to_hex(bits)}".encode()
    return hashlib.blake2b(payload, digest_size=16).hexdigest()


def p_equivalence_hash(bits: np.ndarray, n_vars: int) -> str:
    """Return 16-byte blake2b hex digest of ``(k_active, p_equivalence_canonical)``."""
    active_vars, sub_bits = restrict_to_active(bits, n_vars)
    k_active = len(active_vars)
    p_canon = p_equivalence_canonical(sub_bits, k_active)
    payload = f"{k_active}:{p_canon}".encode()
    return hashlib.blake2b(payload, digest_size=16).hexdigest()


def _split_subtable(sub_bits: int, k: int, pos: int) -> tuple[int, int]:
    """Split a ``2**k``-bit subtable on variable position ``pos`` into ``(f0, f1)``."""
    half = 1 << (k - 1)
    low_mask = (1 << pos) - 1
    f0 = 0
    f1 = 0
    for sub_idx in range(half):
        idx0 = ((sub_idx & ~low_mask) << 1) | (sub_idx & low_mask)
        idx1 = idx0 | (1 << pos)
        if (sub_bits >> idx0) & 1:
            f0 |= 1 << sub_idx
        if (sub_bits >> idx1) & 1:
            f1 |= 1 << sub_idx
    return f0, f1


def subtable_to_expr(sub_bits: int, active_vars: Sequence[int]) -> str:
    """Convert a ``2**k``-bit subtable over ``active_vars`` into a compact Boolean expression."""
    vars_tuple = tuple(active_vars)
    k0 = len(vars_tuple)
    sub_bits &= (1 << (1 << k0)) - 1

    # Return tuple: (expr_str, ast_node_count, ast_depth, is_atomic)
    memo: dict[tuple[int, tuple[int, ...]], tuple[str, int, int, bool]] = {}

    def _wrap(expr: str, is_atomic: bool) -> str:
        return expr if is_atomic else f"({expr})"

    def _solve(bits: int, v_tuple: tuple[int, ...]) -> tuple[str, int, int, bool]:
        key = (bits, v_tuple)
        cached = memo.get(key)
        if cached is not None:
            return cached

        k = len(v_tuple)
        if k == 0:
            res = ("1" if (bits & 1) else "0", 1, 1, True)
            memo[key] = res
            return res

        full_mask = (1 << (1 << k)) - 1
        if bits == 0:
            res = ("0", 1, 1, True)
            memo[key] = res
            return res
        if bits == full_mask:
            res = ("1", 1, 1, True)
            memo[key] = res
            return res

        half_mask = (1 << (1 << (k - 1))) - 1

        # First check if any variable is redundant or flips the remainder cleanly.
        best: tuple[str, int, int, bool] | None = None

        def _consider(expr: str, nodes: int, depth: int, is_atomic: bool) -> None:
            nonlocal best
            if best is None or (nodes, depth, len(expr)) < (best[1], best[2], len(best[0])):
                best = (expr, nodes, depth, is_atomic)

        for pos in range(k):
            f0, f1 = _split_subtable(bits, k, pos)
            rem = v_tuple[:pos] + v_tuple[pos + 1 :]
            if f0 == f1:
                res = _solve(f0, rem)
                memo[key] = res
                return res

            x = f"x{v_tuple[pos]}"
            # Variable literal has 2 AST nodes (Name + Load), depth 1.
            # ~x has 4 AST nodes (UnaryOp + Invert + Name + Load), depth 2.
            if f1 == ((~f0) & half_mask):
                if f0 == 0:
                    _consider(x, 2, 1, True)
                elif f0 == half_mask:
                    _consider(f"~{x}", 4, 2, True)
                else:
                    e0, n0, d0, a0 = _solve(f0, rem)
                    _consider(f"{x} ^ {_wrap(e0, a0)}", 4 + n0, 1 + max(1, d0), False)
                continue

            if f1 == 0:
                if f0 == half_mask:
                    _consider(f"~{x}", 4, 2, True)
                else:
                    e0, n0, d0, a0 = _solve(f0, rem)
                    _consider(f"~{x} & {_wrap(e0, a0)}", 6 + n0, 1 + max(2, d0), False)
                continue

            if f0 == 0:
                if f1 == half_mask:
                    _consider(x, 2, 1, True)
                else:
                    e1, n1, d1, a1 = _solve(f1, rem)
                    _consider(f"{x} & {_wrap(e1, a1)}", 4 + n1, 1 + max(1, d1), False)
                continue

            if f1 == half_mask:
                e0, n0, d0, a0 = _solve(f0, rem)
                _consider(f"{x} | {_wrap(e0, a0)}", 4 + n0, 1 + max(1, d0), False)
                continue

            if f0 == half_mask:
                e1, n1, d1, a1 = _solve(f1, rem)
                _consider(f"~{x} | {_wrap(e1, a1)}", 6 + n1, 1 + max(2, d1), False)
                continue

            e0, n0, d0, a0 = _solve(f0, rem)
            e1, n1, d1, a1 = _solve(f1, rem)

            if (f0 & f1) == f0:
                # f0 <= f1 => f0 | (x & f1)
                rhs_nodes = 4 + n1
                rhs_depth = 1 + max(1, d1)
                _consider(
                    f"{_wrap(e0, a0)} | ({x} & {_wrap(e1, a1)})",
                    2 + n0 + rhs_nodes,
                    1 + max(d0, rhs_depth),
                    False,
                )
            elif (f0 & f1) == f1:
                # f1 <= f0 => f1 | (~x & f0)
                rhs_nodes = 6 + n0
                rhs_depth = 1 + max(2, d0)
                _consider(
                    f"{_wrap(e1, a1)} | (~{x} & {_wrap(e0, a0)})",
                    2 + n1 + rhs_nodes,
                    1 + max(d1, rhs_depth),
                    False,
                )
            else:
                # Candidate 1: standard Shannon MUX (x & e1) | (~x & e0)
                left_d = 1 + max(1, d1)
                right_d = 1 + max(2, d0)
                _consider(
                    f"({x} & {_wrap(e1, a1)}) | (~{x} & {_wrap(e0, a0)})",
                    12 + n1 + n0,
                    1 + max(left_d, right_d),
                    False,
                )

                # Candidate 2: Reed-Muller step f0 ^ (x & (f0 ^ f1))
                exor, nx, dx, ax = _solve(f0 ^ f1, rem)
                and_d = 1 + max(1, dx)
                _consider(
                    f"{_wrap(e0, a0)} ^ ({x} & {_wrap(exor, ax)})",
                    6 + n0 + nx,
                    1 + max(d0, and_d),
                    False,
                )

                # Candidate 3: complement MUX ~f? Not needed if XOR/MUX already tiny,
                # but f1 ^ (~x & (f0 ^ f1)) can save if e1 is simpler than e0.
                _consider(
                    f"{_wrap(e1, a1)} ^ (~{x} & {_wrap(exor, ax)})",
                    8 + n1 + nx,
                    1 + max(d1, 1 + max(2, dx)),
                    False,
                )

        assert best is not None
        memo[key] = best
        return best

    expr_str, _, _, _ = _solve(sub_bits, vars_tuple)
    return expr_str
