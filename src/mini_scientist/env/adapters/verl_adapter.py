"""``verl`` multi-turn tool adapter, reward scorer, and observation-token loss masking."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from mini_scientist.core.truth_table import hex_to_bits
from mini_scientist.core.verifier import BoolLabVerifier
from mini_scientist.env.bool_lab_env import BoolLabEnv, EpisodeConfig
from mini_scientist.env.protocol import ProtocolError, parse_tool_call

try:
    from verl.tools.base_tool import BaseTool as _VerlBaseTool  # type: ignore[import-not-found]

    HAS_VERL = True
except ImportError:
    _VerlBaseTool = None
    HAS_VERL = False


class _FallbackBaseTool:
    """Fallback ``BaseTool`` interface when ``verl`` is not installed."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        tool_schema: dict[str, Any] | None = None,
    ) -> None:
        self.config = config or {}
        self.tool_schema = tool_schema or {}

    def get_openai_tool_schema(self) -> dict[str, Any]:
        """Return the OpenAI-compatible JSON schema for this tool."""
        return self.tool_schema

    def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[str, float, dict[str, Any]]:
        """Execute a tool invocation for ``instance_id``."""
        raise NotImplementedError


BaseTool = _VerlBaseTool if _VerlBaseTool is not None else _FallbackBaseTool

_MASKED_ZERO_ROLES = frozenset({"system", "user", "tool_response", "tool"})
_VALID_SEGMENT_ROLES = frozenset({"assistant"}) | _MASKED_ZERO_ROLES


class _BoolLabToolMixin:
    """Shared environment lookup and lifecycle helpers for BoolLab ``verl`` tools."""

    tool_name: str = ""

    def _init_registry(self, env_registry: dict[str, BoolLabEnv] | None) -> None:
        self._envs: dict[str, BoolLabEnv] = env_registry if env_registry is not None else {}

    def register_env(self, instance_id: str, env: BoolLabEnv) -> None:
        """Register an active :class:`BoolLabEnv` instance under ``instance_id``."""
        self._envs[instance_id] = env

    def create(
        self,
        instance_id: str,
        episode_config: EpisodeConfig | Mapping[str, Any],
        seed: int = 0,
        max_batch: int = 1,
        alpha_eff: float = 0.25,
    ) -> list[dict[str, str]]:
        """Create, reset, and register a new :class:`BoolLabEnv` for ``instance_id``."""
        cfg = (
            episode_config
            if isinstance(episode_config, EpisodeConfig)
            else EpisodeConfig.from_row(episode_config)
        )
        env = BoolLabEnv(max_batch=max_batch, alpha_eff=alpha_eff)
        messages = env.reset(cfg, seed=seed)
        self._envs[instance_id] = env
        return messages

    def release(self, instance_id: str) -> None:
        """Remove ``instance_id`` from the active environment registry."""
        self._envs.pop(instance_id, None)

    def _resolve_env(self, instance_id: str, kwargs: Mapping[str, Any]) -> BoolLabEnv:
        env = kwargs.get("env")
        if isinstance(env, BoolLabEnv):
            return env
        if instance_id in self._envs:
            return self._envs[instance_id]
        raise KeyError(f"No BoolLabEnv registered for instance_id={instance_id!r}.")

    def _step_tool(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        kwargs: Mapping[str, Any],
    ) -> tuple[str, float, dict[str, Any]]:
        env = self._resolve_env(instance_id, kwargs)
        tool_payload = json.dumps({"name": self.tool_name, "arguments": parameters})
        env_msg, reward, done, info = env.step(f"<tool_call>{tool_payload}</tool_call>")
        obs_text = env_msg["content"] if env_msg is not None else ""
        step_metrics = dict(info)
        step_metrics["done"] = done
        return obs_text, float(reward), step_metrics


class RunExperimentTool(BaseTool, _BoolLabToolMixin):  # type: ignore[misc]
    """``verl`` tool wrapping BoolLab ``run_experiment``."""

    tool_name = "run_experiment"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        tool_schema: dict[str, Any] | None = None,
        env_registry: dict[str, BoolLabEnv] | None = None,
    ) -> None:
        default_schema = {
            "type": "function",
            "function": {
                "name": "run_experiment",
                "description": (
                    "Query the hidden Boolean law on a binary input assignment "
                    "x0..x{n_vars-1} (or batched inputs_list when enabled)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "inputs": {
                            "type": "object",
                            "description": "Mapping from variable name (x0, ...) to 0 or 1.",
                            "additionalProperties": {"type": "integer", "enum": [0, 1]},
                        },
                        "inputs_list": {
                            "type": "array",
                            "description": "Optional list of input assignments when batching.",
                            "items": {
                                "type": "object",
                                "additionalProperties": {"type": "integer", "enum": [0, 1]},
                            },
                        },
                    },
                },
            },
        }
        super().__init__(config=config, tool_schema=tool_schema or default_schema)
        self._init_registry(env_registry)

    def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[str, float, dict[str, Any]]:
        """Execute ``run_experiment`` on the environment for ``instance_id``."""
        return self._step_tool(instance_id, parameters, kwargs)


class SubmitHypothesisTool(BaseTool, _BoolLabToolMixin):  # type: ignore[misc]
    """``verl`` tool wrapping BoolLab ``submit_hypothesis``."""

    tool_name = "submit_hypothesis"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        tool_schema: dict[str, Any] | None = None,
        env_registry: dict[str, BoolLabEnv] | None = None,
    ) -> None:
        default_schema = {
            "type": "function",
            "function": {
                "name": "submit_hypothesis",
                "description": (
                    "Submit the discovered Boolean expression over x0..x{n_vars-1} "
                    "using &, |, ^, ~, and parentheses to finish the episode."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Candidate Boolean law expression.",
                        }
                    },
                    "required": ["expression"],
                },
            },
        }
        super().__init__(config=config, tool_schema=tool_schema or default_schema)
        self._init_registry(env_registry)

    def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[str, float, dict[str, Any]]:
        """Execute ``submit_hypothesis`` on the environment for ``instance_id``."""
        return self._step_tool(instance_id, parameters, kwargs)


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: dict[str, Any],
    extra_info: dict[str, Any] | None = None,
) -> float:
    """Compute the BoolLab episode reward for ``verl`` rollouts.

    ``solution_str`` may be either a raw Boolean expression or an assistant turn
    containing ``<tool_call>{"name": "submit_hypothesis", ...}</tool_call>``.
    """
    del data_source
    n_vars = int(ground_truth["n_vars"])
    budget = int(ground_truth["budget"])
    noise_rate = float(ground_truth.get("noise_rate", 0.0))
    gt_bits = hex_to_bits(str(ground_truth["gt_bits_hex"]), n_vars)

    info = extra_info or {}
    queries_used = int(info.get("queries_used", 0))
    queried_indices = set(int(i) for i in info.get("queried_indices", ()))
    duplicate_queries = int(info.get("duplicate_queries", 0))
    malformed_calls = int(info.get("malformed_calls", 0))
    alpha_eff = float(info.get("alpha_eff", 0.25))
    enable_partial_credit = bool(info.get("enable_partial_credit", False))

    no_submission = False
    expr = ""
    if "<tool_call>" in solution_str:
        try:
            call = parse_tool_call(solution_str)
        except ProtocolError:
            no_submission = True
        else:
            if call.name != "submit_hypothesis":
                no_submission = True
            else:
                raw_expr = call.arguments.get("expression", "")
                if isinstance(raw_expr, str):
                    expr = raw_expr
                else:
                    no_submission = True
    else:
        expr = solution_str.strip()
        if not expr:
            no_submission = True

    verifier = BoolLabVerifier()
    result = verifier.verify(
        expr=expr,
        gt_bits=gt_bits,
        n_vars=n_vars,
        queries_used=queries_used,
        budget=budget,
        queried_indices=queried_indices,
        duplicate_queries=duplicate_queries,
        malformed_calls=malformed_calls,
        noise_rate=noise_rate,
        alpha_eff=alpha_eff,
        enable_partial_credit=enable_partial_credit,
        no_submission=no_submission,
    )
    return float(result.reward)


def build_observation_loss_mask(
    segments: Sequence[tuple[str, Sequence[int]]],
) -> tuple[list[int], list[int]]:
    """Concatenate token segments and mask out non-assistant observation tokens.

    ``loss_mask`` is ``1`` strictly for ``"assistant"`` tokens and ``0`` for
    ``"system"``, ``"user"``, ``"tool_response"``, and ``"tool"`` tokens.
    """
    input_ids: list[int] = []
    loss_mask: list[int] = []

    for role, token_ids in segments:
        if role not in _VALID_SEGMENT_ROLES:
            raise ValueError(
                f"Unsupported segment role {role!r}; expected one of {sorted(_VALID_SEGMENT_ROLES)}."
            )
        mask_val = 1 if role == "assistant" else 0
        for tok_id in token_ids:
            input_ids.append(int(tok_id))
            loss_mask.append(mask_val)

    return input_ids, loss_mask


def mask_trajectory_messages(
    messages: Sequence[Mapping[str, str]],
    tokenizer_fn: Callable[[str], list[int]],
) -> tuple[list[int], list[int]]:
    """Tokenize multi-turn chat ``messages`` and build an observation-masked loss mask."""
    segments: list[tuple[str, list[int]]] = []
    for msg in messages:
        role = str(msg["role"])
        content = str(msg["content"])
        if role == "user" and "<tool_response>" in content:
            effective_role = "tool_response"
        elif role in _VALID_SEGMENT_ROLES:
            effective_role = role
        else:
            raise ValueError(f"Unsupported message role {role!r} in trajectory.")
        segments.append((effective_role, tokenizer_fn(content)))
    return build_observation_loss_mask(segments)


def format_mask_overlay(tokens: Sequence[str], loss_mask: Sequence[int]) -> str:
    """Format a human-readable ``[1:tok]`` / ``[0:tok]`` overlay for trajectory spot-checks."""
    if len(tokens) != len(loss_mask):
        raise ValueError(
            f"tokens length ({len(tokens)}) must match loss_mask length ({len(loss_mask)})."
        )
    parts: list[str] = []
    for tok, mask in zip(tokens, loss_mask, strict=True):
        if mask not in (0, 1):
            raise ValueError(f"loss_mask values must be 0 or 1, got {mask!r}")
        parts.append(f"[{int(mask)}:{tok}]")
    return " ".join(parts)
