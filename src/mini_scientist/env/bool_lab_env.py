"""Fast multi-turn Gymnasium-style environment for BoolLab active discovery."""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mini_scientist.core.truth_table import eval_point, hex_to_bits, inputs_to_index
from mini_scientist.core.verifier import BoolLabVerifier, VerifyResult
from mini_scientist.env.protocol import (
    ProtocolError,
    build_initial_user_message,
    build_system_prompt,
    format_tool_response,
    parse_tool_call,
    validate_experiment_inputs,
)


@dataclass
class EpisodeConfig:
    """Configuration for a single BoolLab discovery episode."""

    instance_id: str
    n_vars: int
    k_active: int
    budget: int
    noise_rate: float
    gt_expr: str
    gt_bits_hex: str

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> EpisodeConfig:
        """Construct an ``EpisodeConfig`` from a Parquet/dict dataset row."""
        return cls(
            instance_id=str(row["instance_id"]),
            n_vars=int(row["n_vars"]),
            k_active=int(row["k_active"]),
            budget=int(row["budget"]),
            noise_rate=float(row["noise_rate"]),
            gt_expr=str(row["gt_expr"]),
            gt_bits_hex=str(row["gt_bits_hex"]),
        )


class BoolLabEnv:
    """Fast pure-Python + NumPy multi-turn active experimentation environment."""

    def __init__(
        self,
        max_batch: int = 1,
        alpha_eff: float = 0.25,
        enable_partial_credit: bool = False,
        verifier: BoolLabVerifier | None = None,
    ) -> None:
        if max_batch < 1:
            raise ValueError(f"max_batch must be >= 1, got {max_batch}")
        self.max_batch = max_batch
        self.alpha_eff = alpha_eff
        self.enable_partial_credit = enable_partial_credit
        self.verifier = verifier if verifier is not None else BoolLabVerifier()

        self.config: EpisodeConfig | None = None
        self.rng: random.Random = random.Random(0)
        self.gt_bits: np.ndarray | None = None
        self.queries_used: int = 0
        self.turns: int = 0
        self.max_turns: int = 0
        self.queried_indices: set[int] = set()
        self.query_counts: dict[int, int] = {}
        self.duplicate_queries: int = 0
        self.malformed_calls: int = 0
        self.history: list[dict[str, Any]] = []
        self.done: bool = True

    def reset(self, config: EpisodeConfig, seed: int = 0) -> list[dict[str, str]]:
        """Reset environment state for ``config`` and return ``[system, user]`` messages."""
        self.config = config
        self.rng = random.Random(seed)
        self.gt_bits = hex_to_bits(config.gt_bits_hex, config.n_vars)
        self.queries_used = 0
        self.turns = 0
        self.max_turns = config.budget + 2
        self.queried_indices = set()
        self.query_counts = {}
        self.duplicate_queries = 0
        self.malformed_calls = 0
        self.history = []
        self.done = False

        return [
            {
                "role": "system",
                "content": build_system_prompt(
                    n_vars=config.n_vars,
                    budget=config.budget,
                    noise_rate=config.noise_rate,
                    max_batch=self.max_batch,
                ),
            },
            {
                "role": "user",
                "content": build_initial_user_message(config.budget),
            },
        ]

    def step(
        self, assistant_text: str
    ) -> tuple[dict[str, str] | None, float, bool, dict[str, Any]]:
        """Process one assistant turn and return ``(env_msg, reward, done, info)``."""
        if self.config is None or self.gt_bits is None:
            raise RuntimeError("Environment not initialized; call reset().")
        if self.done:
            raise RuntimeError("Episode already finished; call reset().")

        self.turns += 1

        try:
            tool_call = parse_tool_call(assistant_text)
        except ProtocolError as exc:
            return self._handle_malformed(str(exc))

        if tool_call.name == "run_experiment":
            return self._handle_run_experiment(tool_call.arguments)
        if tool_call.name == "submit_hypothesis":
            return self._handle_submit_hypothesis(tool_call.arguments)

        return self._handle_malformed(
            f"Unknown tool {tool_call.name!r}. Valid tools are 'run_experiment' and 'submit_hypothesis'."
        )

    def _parse_experiment_batch(self, arguments: dict[str, Any]) -> list[dict[str, int]]:
        """Validate ``run_experiment`` arguments and return a list of input dicts."""
        assert self.config is not None
        has_single = "inputs" in arguments
        has_batch = "inputs_list" in arguments

        if has_single and has_batch:
            raise ProtocolError("Provide either 'inputs' or 'inputs_list', not both.")
        if has_batch:
            if self.max_batch <= 1:
                raise ProtocolError(
                    "Batched 'inputs_list' is disabled (max_batch=1); use 'inputs'."
                )
            raw_list = arguments["inputs_list"]
            if not isinstance(raw_list, list) or not raw_list:
                raise ProtocolError("'inputs_list' must be a non-empty list of input objects.")
            if len(raw_list) > self.max_batch:
                raise ProtocolError(
                    f"Batch size {len(raw_list)} exceeds max_batch={self.max_batch}."
                )
            return [validate_experiment_inputs(item, self.config.n_vars) for item in raw_list]
        if has_single:
            return [validate_experiment_inputs(arguments["inputs"], self.config.n_vars)]
        raise ProtocolError("Missing 'inputs' in run_experiment arguments.")

    def _handle_run_experiment(
        self, arguments: dict[str, Any]
    ) -> tuple[dict[str, str] | None, float, bool, dict[str, Any]]:
        assert self.config is not None
        assert self.gt_bits is not None

        try:
            batch = self._parse_experiment_batch(arguments)
        except ProtocolError as exc:
            return self._handle_malformed(str(exc))

        batch_len = len(batch)
        remaining = self.config.budget - self.queries_used
        if self.queries_used + batch_len > self.config.budget:
            error_msg = (
                f"Query budget exceeded: requested {batch_len} experiment(s), "
                f"but only {remaining} queries remaining. "
                "Call submit_hypothesis with your final Boolean expression."
            )
            if self.turns >= self.max_turns:
                return self._finish_timeout(error_msg)
            payload = {
                "error": error_msg,
                "queries_used": self.queries_used,
                "queries_remaining": remaining,
            }
            return (
                {"role": "user", "content": format_tool_response(payload)},
                0.0,
                False,
                self._step_info(error=error_msg),
            )

        is_batched_call = "inputs_list" in arguments
        results: list[dict[str, Any]] = []
        n_vars = self.config.n_vars
        noise_rate = self.config.noise_rate

        for inputs_dict in batch:
            idx = inputs_to_index(inputs_dict, n_vars)
            is_dup = idx in self.queried_indices
            if is_dup:
                self.duplicate_queries += 1
            self.queried_indices.add(idx)
            self.query_counts[idx] = self.query_counts.get(idx, 0) + 1

            y = eval_point(self.gt_bits, idx)
            if noise_rate > 0.0 and self.rng.random() < noise_rate:
                y ^= 1

            self.queries_used += 1
            entry = {
                "experiment_id": self.queries_used,
                "inputs": inputs_dict,
                "index": idx,
                "output": y,
                "is_duplicate": is_dup,
            }
            self.history.append(entry)
            results.append(entry)

        if self.turns >= self.max_turns:
            return self._finish_timeout("Maximum turn limit reached without hypothesis submission.")

        remaining_after = self.config.budget - self.queries_used
        if is_batched_call:
            payload = {
                "experiments": [
                    {
                        "experiment_id": item["experiment_id"],
                        "inputs": item["inputs"],
                        "output": item["output"],
                    }
                    for item in results
                ],
                "queries_used": self.queries_used,
                "queries_remaining": remaining_after,
            }
        else:
            item = results[0]
            payload = {
                "experiment_id": item["experiment_id"],
                "inputs": item["inputs"],
                "output": item["output"],
                "queries_used": self.queries_used,
                "queries_remaining": remaining_after,
            }

        return (
            {"role": "user", "content": format_tool_response(payload)},
            0.0,
            False,
            self._step_info(),
        )

    def _handle_submit_hypothesis(
        self, arguments: dict[str, Any]
    ) -> tuple[dict[str, str] | None, float, bool, dict[str, Any]]:
        assert self.config is not None
        assert self.gt_bits is not None

        raw_expr = arguments.get("expression", "")
        if not isinstance(raw_expr, str):
            expr = ""
            no_submission = True
        else:
            expr = raw_expr
            no_submission = False

        result = self.verifier.verify(
            expr=expr,
            gt_bits=self.gt_bits,
            n_vars=self.config.n_vars,
            queries_used=self.queries_used,
            budget=self.config.budget,
            queried_indices=self.queried_indices,
            duplicate_queries=self.duplicate_queries,
            malformed_calls=self.malformed_calls,
            noise_rate=self.config.noise_rate,
            alpha_eff=self.alpha_eff,
            enable_partial_credit=self.enable_partial_credit,
            no_submission=no_submission,
        )
        self.done = True
        return None, result.reward, True, self._terminal_info(result, timeout=False)

    def _handle_malformed(
        self, error_msg: str
    ) -> tuple[dict[str, str] | None, float, bool, dict[str, Any]]:
        assert self.config is not None
        self.malformed_calls += 1
        if self.turns >= self.max_turns:
            return self._finish_timeout(error_msg)

        payload = {
            "error": error_msg,
            "queries_used": self.queries_used,
            "queries_remaining": self.config.budget - self.queries_used,
        }
        return (
            {"role": "user", "content": format_tool_response(payload)},
            0.0,
            False,
            self._step_info(error=error_msg),
        )

    def _finish_timeout(
        self, error_msg: str
    ) -> tuple[None, float, bool, dict[str, Any]]:
        assert self.config is not None
        assert self.gt_bits is not None
        result = self.verifier.verify(
            expr="",
            gt_bits=self.gt_bits,
            n_vars=self.config.n_vars,
            queries_used=self.queries_used,
            budget=self.config.budget,
            queried_indices=self.queried_indices,
            duplicate_queries=self.duplicate_queries,
            malformed_calls=self.malformed_calls,
            noise_rate=self.config.noise_rate,
            alpha_eff=self.alpha_eff,
            enable_partial_credit=self.enable_partial_credit,
            no_submission=True,
        )
        self.done = True
        info = self._terminal_info(result, timeout=True)
        info["error"] = error_msg
        return None, result.reward, True, info

    def _step_info(self, error: str | None = None) -> dict[str, Any]:
        assert self.config is not None
        info: dict[str, Any] = {
            "turns": self.turns,
            "queries_used": self.queries_used,
            "queries_remaining": self.config.budget - self.queries_used,
            "duplicate_queries": self.duplicate_queries,
            "malformed_calls": self.malformed_calls,
            "timeout": False,
        }
        if error is not None:
            info["error"] = error
        return info

    def _terminal_info(self, result: VerifyResult, timeout: bool) -> dict[str, Any]:
        assert self.config is not None
        return {
            "turns": self.turns,
            "verify_result": result,
            "exact_match": result.exact_match,
            "valid_syntax": result.valid_syntax,
            "queries_used": self.queries_used,
            "queries_remaining": self.config.budget - self.queries_used,
            "duplicate_queries": self.duplicate_queries,
            "malformed_calls": self.malformed_calls,
            "history": list(self.history),
            "timeout": timeout,
        }
