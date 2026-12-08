"""OOD modular algebraic polynomial domain (ModLaw): parser, evaluator, generator, verifier, and env."""

from __future__ import annotations

import ast
import hashlib
import json
import random
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

MAX_MOD_EXPR_CHARS = 256
MAX_MOD_AST_NODES = 64
MAX_MOD_AST_DEPTH = 12
MAX_MOD_EXPONENT = 4

ALLOWED_MOD_AST_NODES: frozenset[type[ast.AST]] = frozenset(
    {
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Name,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Pow,
        ast.UAdd,
        ast.USub,
        ast.Load,
    }
)

_ALLOWED_BIN_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Pow)
_ALLOWED_UNARY_OPS = (ast.UAdd, ast.USub)
_VAR_NAME_RE = re.compile(r"x(?:0|[1-9][0-9]*)")
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


class ModParseError(ValueError):
    """Raised when a modular polynomial expression violates syntax, safety, or budget rules."""


def _validate_domain_params(n_vars: int, modulus: int) -> None:
    if isinstance(n_vars, bool) or not isinstance(n_vars, int) or n_vars < 1:
        raise ValueError(f"n_vars must be an integer >= 1, got {n_vars!r}")
    if isinstance(modulus, bool) or not isinstance(modulus, int) or not (2 <= modulus <= 256):
        raise ValueError(f"modulus must be an integer in [2, 256], got {modulus!r}")


def _validate_mod_node(node: ast.AST, n_vars: int) -> tuple[int, int]:
    """Validate every AST node against the ModLaw whitelist and return ``(count, depth)``."""
    if type(node) not in ALLOWED_MOD_AST_NODES:
        raise ModParseError(f"Disallowed AST node: {type(node).__name__}")

    if isinstance(node, ast.Expression):
        body_count, body_depth = _validate_mod_node(node.body, n_vars)
        return 1 + body_count, body_depth

    if isinstance(node, ast.BinOp):
        if type(node.op) not in _ALLOWED_BIN_OPS:
            raise ModParseError(f"Disallowed binary operator: {type(node.op).__name__}")
        if isinstance(node.op, ast.Pow):
            if (
                not isinstance(node.right, ast.Constant)
                or type(node.right.value) is not int
                or not (0 <= node.right.value <= MAX_MOD_EXPONENT)
            ):
                raise ModParseError(
                    f"Pow exponent must be an integer constant in [0, {MAX_MOD_EXPONENT}]"
                )
        left_count, left_depth = _validate_mod_node(node.left, n_vars)
        right_count, right_depth = _validate_mod_node(node.right, n_vars)
        op_count, _ = _validate_mod_node(node.op, n_vars)
        return 1 + left_count + right_count + op_count, 1 + max(left_depth, right_depth)

    if isinstance(node, ast.UnaryOp):
        if type(node.op) not in _ALLOWED_UNARY_OPS:
            raise ModParseError(f"Disallowed unary operator: {type(node.op).__name__}")
        operand_count, operand_depth = _validate_mod_node(node.operand, n_vars)
        op_count, _ = _validate_mod_node(node.op, n_vars)
        return 1 + operand_count + op_count, 1 + operand_depth

    if isinstance(node, ast.Name):
        if _VAR_NAME_RE.fullmatch(node.id) is None:
            raise ModParseError(f"Invalid variable name: {node.id!r}")
        var_idx = int(node.id[1:])
        if not (0 <= var_idx < n_vars):
            raise ModParseError(f"Variable {node.id!r} out of range for n_vars={n_vars}")
        ctx_count, _ = _validate_mod_node(node.ctx, n_vars)
        return 1 + ctx_count, 1

    if isinstance(node, ast.Constant):
        if type(node.value) is not int:
            raise ModParseError(
                f"Invalid constant {node.value!r}; only integer constants are allowed"
            )
        return 1, 1

    # Remaining whitelisted leaf operator/context singletons: Add, Sub, Mult, Pow, UAdd, USub, Load
    return 1, 1


def parse_mod_expr(
    expr: str,
    n_vars: int,
    modulus: int = 5,
    *,
    max_chars: int = MAX_MOD_EXPR_CHARS,
    max_nodes: int = MAX_MOD_AST_NODES,
    max_depth: int = MAX_MOD_AST_DEPTH,
) -> ast.Expression:
    """Safely parse and validate a modular polynomial expression over ``x0..x{n_vars-1}``."""
    if isinstance(n_vars, bool) or not isinstance(n_vars, int) or n_vars < 1:
        raise ModParseError(f"n_vars must be >= 1, got {n_vars!r}")
    if isinstance(modulus, bool) or not isinstance(modulus, int) or not (2 <= modulus <= 256):
        raise ModParseError(f"modulus must be in [2, 256], got {modulus!r}")
    if not isinstance(expr, str):
        raise ModParseError(f"Expression must be a string, got {type(expr).__name__}")
    if len(expr) > max_chars:
        raise ModParseError(f"Expression exceeds max_chars={max_chars} (len={len(expr)})")

    stripped = expr.strip()
    if not stripped:
        raise ModParseError("Expression is empty")

    try:
        tree = ast.parse(stripped, mode="eval")
    except (SyntaxError, RecursionError, ValueError) as exc:
        raise ModParseError(f"Invalid modular expression syntax: {exc}") from exc

    if not isinstance(tree, ast.Expression):
        raise ModParseError(f"Expected ast.Expression, got {type(tree).__name__}")

    node_count, ast_depth = _validate_mod_node(tree, n_vars)
    if node_count > max_nodes:
        raise ModParseError(f"AST node count {node_count} exceeds max_nodes={max_nodes}")
    if ast_depth > max_depth:
        raise ModParseError(f"AST depth {ast_depth} exceeds max_depth={max_depth}")

    return tree


@lru_cache(maxsize=32)
def get_mod_basis(n_vars: int, modulus: int) -> tuple[np.ndarray, ...]:
    """Return ``n_vars`` read-only ``int64`` coordinate vectors of shape ``(modulus**n_vars,)``."""
    _validate_domain_params(n_vars, modulus)
    n_points = modulus**n_vars
    indices = np.arange(n_points, dtype=np.int64)
    basis: list[np.ndarray] = []
    stride = 1
    for _ in range(n_vars):
        arr = (indices // stride) % modulus
        arr.setflags(write=False)
        basis.append(arr)
        stride *= modulus
    return tuple(basis)


def _eval_mod_ast_table(tree: ast.Expression, n_vars: int, modulus: int) -> np.ndarray:
    """Evaluate a validated modular ``ast.Expression`` into a 1D ``uint8`` table."""
    _validate_domain_params(n_vars, modulus)
    basis = get_mod_basis(n_vars, modulus)
    n_points = modulus**n_vars

    def _eval(node: ast.AST) -> np.ndarray:
        if isinstance(node, ast.Name):
            return basis[int(node.id[1:])]
        if isinstance(node, ast.Constant):
            return np.full(n_points, int(node.value) % modulus, dtype=np.int64)
        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return (-operand) % modulus
            raise TypeError(f"Unsupported unary operator: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            op = node.op
            if isinstance(op, ast.Pow):
                assert isinstance(node.right, ast.Constant)
                exp = int(node.right.value)
                if exp == 0:
                    return np.ones(n_points, dtype=np.int64)
                if exp == 1:
                    return left % modulus
                if exp == 2:
                    return (left * left) % modulus
                if exp == 3:
                    sq = (left * left) % modulus
                    return (sq * left) % modulus
                sq = (left * left) % modulus
                return (sq * sq) % modulus
            right = _eval(node.right)
            if isinstance(op, ast.Add):
                return (left + right) % modulus
            if isinstance(op, ast.Sub):
                return (left - right) % modulus
            if isinstance(op, ast.Mult):
                return (left * right) % modulus
            raise TypeError(f"Unsupported binary operator: {type(op).__name__}")
        raise TypeError(f"Unsupported AST node: {type(node).__name__}")

    return _eval(tree.body).astype(np.uint8)


def eval_mod_expr_table(expr: str, n_vars: int, modulus: int = 5) -> np.ndarray:
    """Evaluate ``expr`` over all ``modulus**n_vars`` points in ``Z_modulus^n``."""
    tree = parse_mod_expr(expr, n_vars, modulus)
    return _eval_mod_ast_table(tree, n_vars, modulus)


def _validate_mod_inputs(
    inputs: Mapping[str, int],
    n_vars: int,
    modulus: int,
) -> list[int]:
    """Validate an input dict ``{'x0': v0, ...}`` and return ordered integer values."""
    _validate_domain_params(n_vars, modulus)
    if not isinstance(inputs, Mapping):
        raise ValueError(f"inputs must be a Mapping, got {type(inputs).__name__}")

    expected_keys = {f"x{i}" for i in range(n_vars)}
    actual_keys = set(inputs.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        parts: list[str] = []
        if missing:
            parts.append(f"missing variables {missing}")
        if extra:
            parts.append(f"unexpected variables {extra}")
        raise ValueError(
            f"Invalid inputs ({', '.join(parts)}). Expected integer values in 0..{modulus - 1} for x0..x{n_vars - 1}."
        )

    values: list[int] = []
    for i in range(n_vars):
        key = f"x{i}"
        val = inputs[key]
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(
                f"Variable {key!r} must be an integer in 0..{modulus - 1}, got {val!r}"
            )
        if not (0 <= val < modulus):
            raise ValueError(
                f"Variable {key!r} value {val} out of range [0, {modulus - 1}]"
            )
        values.append(val)
    return values


def _inputs_to_mod_index(values: list[int], modulus: int) -> int:
    idx = 0
    weight = 1
    for val in values:
        idx += val * weight
        weight *= modulus
    return idx


def eval_mod_point(expr: str, inputs: Mapping[str, int], n_vars: int, modulus: int = 5) -> int:
    """Evaluate a modular expression at a single input assignment."""
    tree = parse_mod_expr(expr, n_vars, modulus)
    values = _validate_mod_inputs(inputs, n_vars, modulus)

    def _eval_scalar(node: ast.AST) -> int:
        if isinstance(node, ast.Name):
            return values[int(node.id[1:])] % modulus
        if isinstance(node, ast.Constant):
            return int(node.value) % modulus
        if isinstance(node, ast.UnaryOp):
            val = _eval_scalar(node.operand)
            return val if isinstance(node.op, ast.UAdd) else (-val) % modulus
        if isinstance(node, ast.BinOp):
            left = _eval_scalar(node.left)
            if isinstance(node.op, ast.Pow):
                assert isinstance(node.right, ast.Constant)
                return pow(left, int(node.right.value), modulus)
            right = _eval_scalar(node.right)
            if isinstance(node.op, ast.Add):
                return (left + right) % modulus
            if isinstance(node.op, ast.Sub):
                return (left - right) % modulus
            if isinstance(node.op, ast.Mult):
                return (left * right) % modulus
            raise TypeError(f"Unsupported binary operator: {type(node.op).__name__}")
        raise TypeError(f"Unsupported AST node: {type(node).__name__}")

    return _eval_scalar(tree.body)


def eval_mod_table_point(
    table: np.ndarray,
    inputs: Mapping[str, int],
    n_vars: int,
    modulus: int = 5,
) -> int:
    """Look up a modular function table at a single input assignment."""
    values = _validate_mod_inputs(inputs, n_vars, modulus)
    arr = np.asarray(table, dtype=np.uint8)
    expected_len = modulus**n_vars
    if arr.ndim != 1 or len(arr) != expected_len:
        raise ValueError(
            f"Expected 1D table of length {expected_len}, got shape {arr.shape}"
        )
    idx = _inputs_to_mod_index(values, modulus)
    return int(arr[idx]) % modulus


def mod_table_to_hex(table: np.ndarray) -> str:
    """Serialize a 1D ``uint8`` modular value table into lowercase hex."""
    arr = np.asarray(table, dtype=np.uint8)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D table, got shape {arr.shape}")
    return arr.tobytes().hex()


def hex_to_mod_table(hex_str: str, n_vars: int, modulus: int = 5) -> np.ndarray:
    """Deserialize hex into a 1D ``uint8`` table of shape ``(modulus**n_vars,)``."""
    _validate_domain_params(n_vars, modulus)
    raw = bytes.fromhex(hex_str)
    expected_len = modulus**n_vars
    if len(raw) != expected_len:
        raise ValueError(
            f"Expected {expected_len} bytes for n_vars={n_vars}, modulus={modulus}, got {len(raw)}"
        )
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    if np.any(arr >= modulus):
        raise ValueError(f"Deserialized table contains values >= modulus={modulus}")
    return arr


def mod_active_variables(table: np.ndarray, n_vars: int, modulus: int = 5) -> list[int]:
    """Return sorted indices of variables ``i`` where changing ``x_i`` changes ``f(x)``."""
    _validate_domain_params(n_vars, modulus)
    arr = np.asarray(table, dtype=np.uint8)
    expected_len = modulus**n_vars
    if arr.ndim != 1 or len(arr) != expected_len:
        raise ValueError(
            f"Expected 1D table of length {expected_len}, got shape {arr.shape}"
        )
    active: list[int] = []
    stride = 1
    for var_idx in range(n_vars):
        reshaped = arr.reshape(-1, modulus, stride)
        if bool(np.any(reshaped != reshaped[:, :1, :])):
            active.append(var_idx)
        stride *= modulus
    return active


def mod_canonical_hash(table: np.ndarray, n_vars: int, modulus: int = 5) -> str:
    """Return 16-byte blake2b hex digest of ``mod:{modulus}:{n_vars}:{table_hex}``."""
    _validate_domain_params(n_vars, modulus)
    payload = f"mod:{modulus}:{n_vars}:{mod_table_to_hex(table)}".encode()
    return hashlib.blake2b(payload, digest_size=16).hexdigest()


@dataclass(frozen=True)
class ModLawInstance:
    """Single procedurally generated ModLaw polynomial discovery episode."""

    instance_id: str
    n_vars: int
    k_active: int
    modulus: int
    max_degree: int
    budget: int
    noise_rate: float
    expr: str
    active_vars: tuple[int, ...]
    canonical_hash: str
    table_hex: str


def _generate_monomials(k_active: int, max_degree: int) -> list[tuple[int, ...]]:
    """Return all non-zero exponent tuples of total degree ``1..max_degree``."""
    max_var_deg = min(MAX_MOD_EXPONENT, max_degree)
    monomials: list[tuple[int, ...]] = []

    def _backtrack(pos: int, rem_deg: int, current: list[int]) -> None:
        if pos == k_active:
            if any(current):
                monomials.append(tuple(current))
            return
        limit = min(max_var_deg, rem_deg)
        for deg in range(limit + 1):
            current.append(deg)
            _backtrack(pos + 1, rem_deg - deg, current)
            current.pop()

    _backtrack(0, max_degree, [])
    return monomials


def _format_polynomial(
    active_vars: tuple[int, ...],
    terms: list[tuple[tuple[int, ...], int]],
    const_term: int,
) -> str:
    """Format monomial terms and constant term into a clean Python expression."""
    parts: list[str] = []
    for exps, coeff in terms:
        factors: list[str] = []
        for var_idx, exp in zip(active_vars, exps, strict=True):
            if exp == 1:
                factors.append(f"x{var_idx}")
            elif exp > 1:
                factors.append(f"x{var_idx}**{exp}")
        mono = "*".join(factors)
        parts.append(mono if coeff == 1 else f"{coeff}*{mono}")
    if const_term != 0:
        parts.append(str(const_term))
    return " + ".join(parts) if parts else "0"


def generate_mod_law(
    n_vars: int = 4,
    k_active: int = 2,
    modulus: int = 5,
    max_degree: int = 2,
    budget: int = 16,
    noise_rate: float = 0.0,
    seed: int = 0,
    instance_id: str = "",
) -> ModLawInstance:
    """Generate a non-degenerate degree ``<= max_degree`` polynomial over ``Z_modulus``."""
    _validate_domain_params(n_vars, modulus)
    if k_active < 1 or k_active > n_vars:
        raise ValueError(f"k_active must be in [1, {n_vars}], got {k_active}")
    if max_degree < 1:
        raise ValueError(f"max_degree must be >= 1, got {max_degree}")
    if budget < 1:
        raise ValueError(f"budget must be >= 1, got {budget}")

    rng = random.Random(seed)
    active_vars = tuple(sorted(rng.sample(range(n_vars), k_active)))
    monomials = _generate_monomials(k_active, max_degree)
    by_var = [[m for m in monomials if m[j] > 0] for j in range(k_active)]

    resolved_id = instance_id or f"mod_n{n_vars}_k{k_active}_p{modulus}_d{max_degree}_s{seed}"
    expected_active = list(active_vars)

    for attempt in range(256):
        order = list(range(k_active))
        rng.shuffle(order)
        chosen_set: set[tuple[int, ...]] = set()
        for j in order:
            if not any(m[j] > 0 for m in chosen_set):
                chosen_set.add(rng.choice(by_var[j]))

        remaining = [m for m in monomials if m not in chosen_set]
        if remaining and attempt < 64:
            n_extra = rng.randint(0, min(3, len(remaining)))
            chosen_set.update(rng.sample(remaining, n_extra))

        chosen_list = sorted(chosen_set, key=lambda m: (-sum(m), m))
        terms = [(m, rng.randint(1, modulus - 1)) for m in chosen_list]
        const_term = rng.randint(0, modulus - 1)
        expr = _format_polynomial(active_vars, terms, const_term)

        try:
            table = eval_mod_expr_table(expr, n_vars, modulus)
        except ModParseError:
            continue

        if bool(np.all(table == table[0])):
            continue
        if mod_active_variables(table, n_vars, modulus) != expected_active:
            continue

        return ModLawInstance(
            instance_id=resolved_id,
            n_vars=n_vars,
            k_active=k_active,
            modulus=modulus,
            max_degree=max_degree,
            budget=budget,
            noise_rate=noise_rate,
            expr=expr,
            active_vars=active_vars,
            canonical_hash=mod_canonical_hash(table, n_vars, modulus),
            table_hex=mod_table_to_hex(table),
        )

    # Guaranteed non-degenerate linear fallback over active_vars.
    const_term = rng.randint(0, modulus - 1)
    fallback_terms = [
        (tuple(1 if i == j else 0 for i in range(k_active)), 1) for j in range(k_active)
    ]
    expr = _format_polynomial(active_vars, fallback_terms, const_term)
    table = eval_mod_expr_table(expr, n_vars, modulus)
    return ModLawInstance(
        instance_id=resolved_id,
        n_vars=n_vars,
        k_active=k_active,
        modulus=modulus,
        max_degree=max_degree,
        budget=budget,
        noise_rate=noise_rate,
        expr=expr,
        active_vars=active_vars,
        canonical_hash=mod_canonical_hash(table, n_vars, modulus),
        table_hex=mod_table_to_hex(table),
    )


@dataclass(frozen=True)
class ModVerifyResult:
    """Verification outcome and reward breakdown for a submitted ModLaw hypothesis."""

    valid_syntax: bool
    exact_match: bool
    accuracy_all: float
    reward: float
    error: str | None = None


class ModLawVerifier:
    """Exact verifier and anti-hacking reward calculator for modular polynomial discovery."""

    def verify(
        self,
        expr: str,
        gt_table: np.ndarray,
        n_vars: int,
        modulus: int,
        queries_used: int,
        budget: int,
        duplicate_queries: int = 0,
        malformed_calls: int = 0,
        noise_rate: float = 0.0,
        alpha_eff: float = 0.25,
        no_submission: bool = False,
    ) -> ModVerifyResult:
        """Verify ``expr`` against ``gt_table`` over ``Z_modulus^n`` and compute episode reward."""
        malformed_pen = min(0.10, 0.02 * max(0, malformed_calls))
        dup_pen = min(0.10, 0.02 * max(0, duplicate_queries)) if noise_rate == 0.0 else 0.0

        if no_submission:
            total_pen = -(malformed_pen + dup_pen + 0.20)
            return ModVerifyResult(
                valid_syntax=False,
                exact_match=False,
                accuracy_all=0.0,
                reward=total_pen,
                error="No hypothesis submitted",
            )

        try:
            tree = parse_mod_expr(expr, n_vars, modulus)
        except ModParseError as exc:
            total_pen = -(malformed_pen + dup_pen + 0.20)
            return ModVerifyResult(
                valid_syntax=False,
                exact_match=False,
                accuracy_all=0.0,
                reward=total_pen,
                error=str(exc),
            )

        pred_table = _eval_mod_ast_table(tree, n_vars, modulus)
        gt_arr = np.asarray(gt_table, dtype=np.uint8)
        exact_match = bool(np.array_equal(pred_table, gt_arr))
        accuracy_all = 1.0 if exact_match else float(np.mean(pred_table == gt_arr))

        total_pen = -(malformed_pen + dup_pen)
        r_exact = 1.0 if exact_match else 0.0
        r_eff = (
            alpha_eff * max(0, budget - queries_used) / max(1, budget)
            if exact_match
            else 0.0
        )

        return ModVerifyResult(
            valid_syntax=True,
            exact_match=exact_match,
            accuracy_all=accuracy_all,
            reward=r_exact + r_eff + total_pen,
            error=None,
        )


def _format_tool_response(payload: dict[str, object]) -> dict[str, str]:
    return {
        "role": "user",
        "content": f"<tool_response>{json.dumps(payload)}</tool_response>",
    }


def _parse_tool_call(assistant_text: str) -> tuple[str, dict[str, object]] | str:
    """Extract ``(tool_name, arguments_dict)`` from ``assistant_text`` or return error string."""
    match = _TOOL_CALL_RE.search(assistant_text)
    if match is None:
        return "Missing <tool_call>...</tool_call> block."

    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        return f"Invalid JSON inside <tool_call>: {exc}"

    if not isinstance(payload, dict):
        return "Tool call JSON must be an object with 'name' and 'arguments'."

    name = payload.get("name")
    arguments = payload.get("arguments")
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return "Tool call must provide string 'name' and object 'arguments'."

    return name, arguments


class ModLawEnv:
    """Multi-turn text environment for OOD modular polynomial discovery."""

    def __init__(self, *, alpha_eff: float = 0.25) -> None:
        self._alpha_eff = alpha_eff
        self._verifier = ModLawVerifier()
        self._instance: ModLawInstance | None = None
        self._gt_table: np.ndarray | None = None
        self._rng = random.Random(0)
        self._queries_used = 0
        self._turns_used = 0
        self._max_turns = 0
        self._queried_indices: set[int] = set()
        self._duplicate_queries = 0
        self._malformed_calls = 0
        self._done = True

    def reset(self, instance: ModLawInstance, seed: int = 0) -> list[dict[str, str]]:
        """Reset the environment for ``instance`` and return initial ``[system, user]`` messages."""
        self._instance = instance
        self._gt_table = hex_to_mod_table(instance.table_hex, instance.n_vars, instance.modulus)
        self._rng = random.Random(seed)
        self._queries_used = 0
        self._turns_used = 0
        self._max_turns = instance.budget + 2
        self._queried_indices = set()
        self._duplicate_queries = 0
        self._malformed_calls = 0
        self._done = False

        vars_desc = f"x0..x{instance.n_vars - 1}" if instance.n_vars > 1 else "x0"
        system_prompt = (
            f"You are a scientist discovering a hidden modular polynomial law "
            f"f({vars_desc}) mod {instance.modulus} -> {{0..{instance.modulus - 1}}}.\n"
            f"Valid inputs are integers in 0..{instance.modulus - 1} for all {instance.n_vars} "
            f"variables ({vars_desc}).\n"
            f"You have a budget of {instance.budget} experiments. Noise rate: {instance.noise_rate}.\n"
            f"Allowed operators: +, -, *, ** (integer exponents 0..{MAX_MOD_EXPONENT}), parentheses.\n"
            f'Use <tool_call>{{"name": "run_experiment", "arguments": {{"inputs": {{...}}}}}}</tool_call>\n'
            f'and finish with <tool_call>{{"name": "submit_hypothesis", "arguments": {{"expression": "..."}}}}</tool_call>.'
        )
        user_prompt = (
            f"Begin your investigation. You have {instance.budget} queries remaining."
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _finish_no_submission(self, done_reason: str) -> tuple[None, float, bool, dict[str, object]]:
        assert self._instance is not None and self._gt_table is not None
        self._done = True
        res = self._verifier.verify(
            expr="",
            gt_table=self._gt_table,
            n_vars=self._instance.n_vars,
            modulus=self._instance.modulus,
            queries_used=self._queries_used,
            budget=self._instance.budget,
            duplicate_queries=self._duplicate_queries,
            malformed_calls=self._malformed_calls,
            noise_rate=self._instance.noise_rate,
            alpha_eff=self._alpha_eff,
            no_submission=True,
        )
        info: dict[str, object] = {
            "queries_used": self._queries_used,
            "turns_used": self._turns_used,
            "duplicate_queries": self._duplicate_queries,
            "malformed_calls": self._malformed_calls,
            "done_reason": done_reason,
            "valid_syntax": res.valid_syntax,
            "exact_match": res.exact_match,
            "accuracy_all": res.accuracy_all,
            "reward": res.reward,
            "error": res.error,
        }
        return None, res.reward, True, info

    def _step_info(self, *, error: str | None = None) -> dict[str, object]:
        return {
            "queries_used": self._queries_used,
            "turns_used": self._turns_used,
            "duplicate_queries": self._duplicate_queries,
            "malformed_calls": self._malformed_calls,
            "done_reason": None,
            "error": error,
        }

    def step(self, assistant_text: str) -> tuple[dict[str, str] | None, float, bool, dict]:
        """Parse one ``<tool_call>`` turn, run an experiment or verify final hypothesis."""
        if self._done or self._instance is None or self._gt_table is None:
            raise RuntimeError("Episode is finished or not initialized; call reset() first.")

        inst = self._instance
        self._turns_used += 1
        parsed = _parse_tool_call(assistant_text)

        if isinstance(parsed, str):
            self._malformed_calls += 1
            if self._turns_used >= self._max_turns:
                return self._finish_no_submission("max_turns")
            msg = _format_tool_response(
                {
                    "error": parsed,
                    "queries_used": self._queries_used,
                    "queries_remaining": inst.budget - self._queries_used,
                }
            )
            return msg, 0.0, False, self._step_info(error=parsed)

        name, arguments = parsed

        if name == "submit_hypothesis":
            expr = arguments.get("expression")
            if not isinstance(expr, str):
                self._malformed_calls += 1
                err = "submit_hypothesis requires a string 'expression' argument."
                if self._turns_used >= self._max_turns:
                    return self._finish_no_submission("max_turns")
                msg = _format_tool_response(
                    {
                        "error": err,
                        "queries_used": self._queries_used,
                        "queries_remaining": inst.budget - self._queries_used,
                    }
                )
                return msg, 0.0, False, self._step_info(error=err)

            self._done = True
            res = self._verifier.verify(
                expr=expr,
                gt_table=self._gt_table,
                n_vars=inst.n_vars,
                modulus=inst.modulus,
                queries_used=self._queries_used,
                budget=inst.budget,
                duplicate_queries=self._duplicate_queries,
                malformed_calls=self._malformed_calls,
                noise_rate=inst.noise_rate,
                alpha_eff=self._alpha_eff,
            )
            info: dict[str, object] = {
                "queries_used": self._queries_used,
                "turns_used": self._turns_used,
                "duplicate_queries": self._duplicate_queries,
                "malformed_calls": self._malformed_calls,
                "done_reason": "submitted",
                "submitted_expr": expr,
                "valid_syntax": res.valid_syntax,
                "exact_match": res.exact_match,
                "accuracy_all": res.accuracy_all,
                "reward": res.reward,
                "error": res.error,
            }
            return None, res.reward, True, info

        if name == "run_experiment":
            if self._queries_used >= inst.budget:
                err = (
                    f"Query budget exhausted ({self._queries_used}/{inst.budget}). "
                    "Call submit_hypothesis now."
                )
                if self._turns_used >= self._max_turns:
                    return self._finish_no_submission("max_turns")
                msg = _format_tool_response(
                    {
                        "error": err,
                        "queries_used": self._queries_used,
                        "queries_remaining": 0,
                    }
                )
                return msg, 0.0, False, self._step_info(error=err)

            raw_inputs = arguments.get("inputs")
            try:
                values = _validate_mod_inputs(raw_inputs, inst.n_vars, inst.modulus)  # type: ignore[arg-type]
            except ValueError as exc:
                self._malformed_calls += 1
                err = str(exc)
                if self._turns_used >= self._max_turns:
                    return self._finish_no_submission("max_turns")
                msg = _format_tool_response(
                    {
                        "error": err,
                        "queries_used": self._queries_used,
                        "queries_remaining": inst.budget - self._queries_used,
                    }
                )
                return msg, 0.0, False, self._step_info(error=err)

            idx = _inputs_to_mod_index(values, inst.modulus)
            if idx in self._queried_indices:
                self._duplicate_queries += 1
            else:
                self._queried_indices.add(idx)

            self._queries_used += 1
            output = int(self._gt_table[idx])
            if inst.noise_rate > 0.0 and self._rng.random() < inst.noise_rate:
                output = (output + self._rng.randint(1, inst.modulus - 1)) % inst.modulus

            if self._turns_used >= self._max_turns:
                return self._finish_no_submission("max_turns")

            obs = {
                "experiment_id": self._queries_used,
                "inputs": {f"x{i}": values[i] for i in range(inst.n_vars)},
                "output": output,
                "queries_used": self._queries_used,
                "queries_remaining": inst.budget - self._queries_used,
            }
            return _format_tool_response(obs), 0.0, False, self._step_info()

        self._malformed_calls += 1
        err = f"Unknown tool name: {name!r}"
        if self._turns_used >= self._max_turns:
            return self._finish_no_submission("max_turns")
        msg = _format_tool_response(
            {
                "error": err,
                "queries_used": self._queries_used,
                "queries_remaining": inst.budget - self._queries_used,
            }
        )
        return msg, 0.0, False, self._step_info(error=err)
