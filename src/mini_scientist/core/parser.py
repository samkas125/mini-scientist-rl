"""Safe AST-based Boolean expression parser with strict resource limits."""

from __future__ import annotations

import ast
import re

MAX_EXPR_CHARS = 256
MAX_AST_NODES = 64
MAX_AST_DEPTH = 12

ALLOWED_AST_NODES: frozenset[type[ast.AST]] = frozenset(
    {
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Name,
        ast.Constant,
        ast.BitAnd,
        ast.BitOr,
        ast.BitXor,
        ast.Invert,
        ast.Load,
    }
)

_VAR_NAME_RE = re.compile(r"x(?:0|[1-9][0-9]*)")


class ParseError(ValueError):
    """Raised when a Boolean expression violates syntax, safety, or budget rules."""


def _inspect_ast(node: ast.AST) -> tuple[int, int]:
    """Return ``(node_count, max_depth)`` for an AST subtree."""
    if isinstance(node, ast.Expression):
        body_count, body_depth = _inspect_ast(node.body)
        return 1 + body_count, body_depth

    if isinstance(node, ast.BinOp):
        left_count, left_depth = _inspect_ast(node.left)
        right_count, right_depth = _inspect_ast(node.right)
        op_count, _ = _inspect_ast(node.op)
        return 1 + left_count + right_count + op_count, 1 + max(left_depth, right_depth)

    if isinstance(node, ast.UnaryOp):
        operand_count, operand_depth = _inspect_ast(node.operand)
        op_count, _ = _inspect_ast(node.op)
        return 1 + operand_count + op_count, 1 + operand_depth

    if isinstance(node, ast.Name):
        ctx_count, _ = _inspect_ast(node.ctx)
        return 1 + ctx_count, 1

    if isinstance(node, ast.Constant):
        return 1, 1

    children = list(ast.iter_child_nodes(node))
    if not children:
        return 1, 1

    total_count = 1
    max_child_depth = 0
    for child in children:
        c_count, c_depth = _inspect_ast(child)
        total_count += c_count
        if c_depth > max_child_depth:
            max_child_depth = c_depth
    return total_count, 1 + max_child_depth


def count_ast_stats(tree: ast.AST) -> tuple[int, int]:
    """Return ``(node_count, max_depth)`` for ``tree``."""
    return _inspect_ast(tree)


def _validate_node(node: ast.AST, n_vars: int) -> tuple[int, int]:
    """Validate every node in ``node`` against the whitelist and return ``(count, depth)``."""
    if type(node) not in ALLOWED_AST_NODES:
        raise ParseError(f"Disallowed AST node: {type(node).__name__}")

    if isinstance(node, ast.Expression):
        body_count, body_depth = _validate_node(node.body, n_vars)
        return 1 + body_count, body_depth

    if isinstance(node, ast.BinOp):
        if type(node.op) not in (ast.BitAnd, ast.BitOr, ast.BitXor):
            raise ParseError(f"Disallowed binary operator: {type(node.op).__name__}")
        left_count, left_depth = _validate_node(node.left, n_vars)
        right_count, right_depth = _validate_node(node.right, n_vars)
        op_count, _ = _validate_node(node.op, n_vars)
        return 1 + left_count + right_count + op_count, 1 + max(left_depth, right_depth)

    if isinstance(node, ast.UnaryOp):
        if type(node.op) is not ast.Invert:
            raise ParseError(f"Disallowed unary operator: {type(node.op).__name__}")
        operand_count, operand_depth = _validate_node(node.operand, n_vars)
        op_count, _ = _validate_node(node.op, n_vars)
        return 1 + operand_count + op_count, 1 + operand_depth

    if isinstance(node, ast.Name):
        if _VAR_NAME_RE.fullmatch(node.id) is None:
            raise ParseError(f"Invalid variable name: {node.id!r}")
        var_idx = int(node.id[1:])
        if not (0 <= var_idx < n_vars):
            raise ParseError(f"Variable {node.id!r} out of range for n_vars={n_vars}")
        ctx_count, _ = _validate_node(node.ctx, n_vars)
        return 1 + ctx_count, 1

    if isinstance(node, ast.Constant):
        if type(node.value) is not int or node.value not in (0, 1):
            raise ParseError(f"Invalid constant {node.value!r}; only integer 0 and 1 are allowed")
        return 1, 1

    # Remaining whitelisted leaf operator/context singletons: BitAnd, BitOr, BitXor, Invert, Load
    return 1, 1


def parse_boolean_expr(
    expr: str,
    n_vars: int,
    *,
    max_chars: int = MAX_EXPR_CHARS,
    max_nodes: int = MAX_AST_NODES,
    max_depth: int = MAX_AST_DEPTH,
) -> ast.Expression:
    """Safely parse and validate a Boolean expression string over ``x0..x{n_vars-1}``."""
    if n_vars < 1:
        raise ParseError(f"n_vars must be >= 1, got {n_vars}")
    if not isinstance(expr, str):
        raise ParseError(f"Expression must be a string, got {type(expr).__name__}")
    if len(expr) > max_chars:
        raise ParseError(f"Expression exceeds max_chars={max_chars} (len={len(expr)})")

    stripped = expr.strip()
    if not stripped:
        raise ParseError("Expression is empty")

    try:
        tree = ast.parse(stripped, mode="eval")
    except (SyntaxError, RecursionError, ValueError) as exc:
        raise ParseError(f"Invalid Boolean expression syntax: {exc}") from exc

    if not isinstance(tree, ast.Expression):
        raise ParseError(f"Expected ast.Expression, got {type(tree).__name__}")

    node_count, ast_depth = _validate_node(tree, n_vars)
    if node_count > max_nodes:
        raise ParseError(f"AST node count {node_count} exceeds max_nodes={max_nodes}")
    if ast_depth > max_depth:
        raise ParseError(f"AST depth {ast_depth} exceeds max_depth={max_depth}")

    return tree
