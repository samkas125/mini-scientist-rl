"""Sub-millisecond exact equivalence verifier and anti-hacking reward calculator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mini_scientist.core.parser import ParseError, parse_boolean_expr
from mini_scientist.core.truth_table import eval_ast_bits

_ALL_ONES_64 = 0xFFFFFFFFFFFFFFFF


@dataclass(frozen=True)
class VerifyResult:
    """Verification outcome and reward breakdown for a submitted hypothesis."""

    valid_syntax: bool
    exact_match: bool
    accuracy_all: float
    accuracy_unqueried: float
    balanced_accuracy: float
    reward: float
    error: str | None = None


class BoolLabVerifier:
    """Fast bit-packed verifier for Boolean scientific-discovery episodes."""

    def verify(
        self,
        expr: str,
        gt_bits: np.ndarray,
        n_vars: int,
        queries_used: int,
        budget: int,
        queried_indices: set[int],
        duplicate_queries: int = 0,
        malformed_calls: int = 0,
        noise_rate: float = 0.0,
        alpha_eff: float = 0.25,
        enable_partial_credit: bool = False,
        partial_credit_cap: float = 0.30,
        no_submission: bool = False,
    ) -> VerifyResult:
        """Verify ``expr`` against ``gt_bits`` and compute the episode reward."""
        malformed_pen = min(0.10, 0.02 * max(0, malformed_calls))
        dup_pen = min(0.10, 0.02 * max(0, duplicate_queries)) if noise_rate == 0.0 else 0.0

        if no_submission:
            total_pen = -(malformed_pen + dup_pen + 0.20)
            return VerifyResult(
                valid_syntax=False,
                exact_match=False,
                accuracy_all=0.0,
                accuracy_unqueried=0.0,
                balanced_accuracy=0.0,
                reward=total_pen,
                error="No hypothesis submitted",
            )

        try:
            tree = parse_boolean_expr(expr, n_vars)
        except ParseError as exc:
            total_pen = -(malformed_pen + dup_pen + 0.20)
            return VerifyResult(
                valid_syntax=False,
                exact_match=False,
                accuracy_all=0.0,
                accuracy_unqueried=0.0,
                balanced_accuracy=0.0,
                reward=total_pen,
                error=str(exc),
            )

        pred_bits = eval_ast_bits(tree, n_vars)
        exact_match = bool(np.array_equal(pred_bits, gt_bits))

        total_pen = -(malformed_pen + dup_pen)
        r_eff = (
            alpha_eff * max(0, budget - queries_used) / max(1, budget)
            if exact_match
            else 0.0
        )

        if exact_match:
            return VerifyResult(
                valid_syntax=True,
                exact_match=True,
                accuracy_all=1.0,
                accuracy_unqueried=1.0,
                balanced_accuracy=1.0,
                reward=1.0 + r_eff + total_pen,
                error=None,
            )

        total_inputs = 1 << n_vars
        n_words = max(1, total_inputs // 64)

        if n_words == 1:
            domain_mask = (1 << total_inputs) - 1 if n_vars < 6 else _ALL_ONES_64
            q_mask = 0
            for idx in queried_indices:
                if 0 <= idx < total_inputs:
                    q_mask |= 1 << idx
            u_mask = (~q_mask) & domain_mask

            pw = int(pred_bits[0]) & domain_mask
            gw = int(gt_bits[0]) & domain_mask
            eq = (~(pw ^ gw)) & domain_mask

            correct_all = eq.bit_count()
            accuracy_all = correct_all / total_inputs

            unqueried_count = u_mask.bit_count()
            accuracy_unqueried = (
                (eq & u_mask).bit_count() / unqueried_count if unqueried_count > 0 else 0.0
            )

            pos = gw.bit_count()
            neg = total_inputs - pos
            tp = (pw & gw).bit_count()
            tn = ((~pw) & (~gw) & domain_mask).bit_count()
            tpr = tp / pos if pos > 0 else 1.0
            tnr = tn / neg if neg > 0 else 1.0
            balanced_accuracy = 0.5 * (tpr + tnr)

            r_partial = 0.0
            if enable_partial_credit and unqueried_count > 0:
                pos_u = (gw & u_mask).bit_count()
                neg_u = unqueried_count - pos_u
                tp_u = (pw & gw & u_mask).bit_count()
                tn_u = ((~pw) & (~gw) & u_mask).bit_count()
                tpr_u = tp_u / pos_u if pos_u > 0 else 1.0
                tnr_u = tn_u / neg_u if neg_u > 0 else 1.0
                bal_acc_u = 0.5 * (tpr_u + tnr_u)
                chance_adj = max(0.0, 2.0 * bal_acc_u - 1.0)
                r_partial = min(partial_credit_cap, partial_credit_cap * chance_adj)
        else:
            q_words = [0] * n_words
            for idx in queried_indices:
                if 0 <= idx < total_inputs:
                    q_words[idx >> 6] |= 1 << (idx & 63)

            queried_arr = np.array(q_words, dtype=np.uint64)
            unqueried_arr = ~queried_arr
            eq_arr = ~(pred_bits ^ gt_bits)

            correct_all = sum(w.bit_count() for w in eq_arr.tolist())
            accuracy_all = correct_all / total_inputs

            unqueried_count = sum(w.bit_count() for w in unqueried_arr.tolist())
            correct_unqueried = sum(w.bit_count() for w in (eq_arr & unqueried_arr).tolist())
            accuracy_unqueried = (
                correct_unqueried / unqueried_count if unqueried_count > 0 else 0.0
            )

            pos = sum(w.bit_count() for w in gt_bits.tolist())
            neg = total_inputs - pos
            tp = sum(w.bit_count() for w in (pred_bits & gt_bits).tolist())
            tn = sum(w.bit_count() for w in ((~pred_bits) & (~gt_bits)).tolist())
            tpr = tp / pos if pos > 0 else 1.0
            tnr = tn / neg if neg > 0 else 1.0
            balanced_accuracy = 0.5 * (tpr + tnr)

            r_partial = 0.0
            if enable_partial_credit and unqueried_count > 0:
                pos_u = sum(w.bit_count() for w in (gt_bits & unqueried_arr).tolist())
                neg_u = unqueried_count - pos_u
                tp_u = sum(w.bit_count() for w in (pred_bits & gt_bits & unqueried_arr).tolist())
                tn_u = sum(
                    w.bit_count() for w in ((~pred_bits) & (~gt_bits) & unqueried_arr).tolist()
                )
                tpr_u = tp_u / pos_u if pos_u > 0 else 1.0
                tnr_u = tn_u / neg_u if neg_u > 0 else 1.0
                bal_acc_u = 0.5 * (tpr_u + tnr_u)
                chance_adj = max(0.0, 2.0 * bal_acc_u - 1.0)
                r_partial = min(partial_credit_cap, partial_credit_cap * chance_adj)

        return VerifyResult(
            valid_syntax=True,
            exact_match=False,
            accuracy_all=accuracy_all,
            accuracy_unqueried=accuracy_unqueried,
            balanced_accuracy=balanced_accuracy,
            reward=r_partial + total_pen,
            error=None,
        )
