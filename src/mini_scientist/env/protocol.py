"""Prompt templates, ``<tool_call>`` parsing, and ``<tool_response>`` formatting."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", flags=re.DOTALL)


class ProtocolError(ValueError):
    """Raised when an assistant tool call violates the BoolLab JSON/XML protocol."""


@dataclass(frozen=True)
class ParsedToolCall:
    """Structured representation of a parsed ``<tool_call>`` block."""

    name: str
    arguments: dict[str, Any]
    raw_json: str


def build_system_prompt(
    n_vars: int,
    budget: int,
    noise_rate: float = 0.0,
    max_batch: int = 1,
) -> str:
    """Build the multi-turn system prompt describing variables, budget, and tools."""
    if n_vars < 1:
        raise ValueError(f"n_vars must be >= 1, got {n_vars}")
    if budget < 1:
        raise ValueError(f"budget must be >= 1, got {budget}")
    if max_batch < 1:
        raise ValueError(f"max_batch must be >= 1, got {max_batch}")

    var_list = ", ".join(f"x{i}" for i in range(n_vars))
    example_inputs = json.dumps({f"x{i}": 0 for i in range(n_vars)})
    lines = [
        f"You are a scientist discovering a hidden Boolean law f({var_list}) -> {{0, 1}}.",
        f"Valid variables are x0..x{n_vars - 1} (each must be 0 or 1).",
        f"You have a budget of {budget} experiments. Noise rate: {noise_rate}.",
        "Allowed operators: & (AND), | (OR), ^ (XOR), ~ (NOT), parentheses.",
        (
            'Use <tool_call>{"name": "run_experiment", '
            '"arguments": {"inputs": {...}}}</tool_call>'
        ),
    ]
    if max_batch > 1:
        lines.append(
            f"You may batch up to {max_batch} experiments per turn using "
            '{"name": "run_experiment", "arguments": {"inputs_list": [{...}, ...]}} '
            "(each input vector consumes 1 query from your budget)."
        )
    lines.extend(
        [
            (
                'and finish with <tool_call>{"name": "submit_hypothesis", '
                '"arguments": {"expression": "..."}}</tool_call>.'
            ),
            (
                "Keep reasoning brief (1-3 sentences inside <think>...</think>), then output "
                "exactly ONE <tool_call>...</tool_call> JSON block and stop immediately. "
                "Do not fabricate <tool_response> blocks."
            ),
            (
                'Example: <tool_call>{"name": "run_experiment", '
                f'"arguments": {{"inputs": {example_inputs}}}}}</tool_call>'
            ),
        ]
    )
    return "\n".join(lines)


def build_initial_user_message(budget: int) -> str:
    """Build the opening user message stating the remaining query budget."""
    return f"Begin your investigation. You have {budget} queries remaining."


def parse_tool_call(assistant_text: str) -> ParsedToolCall:
    """Extract and validate the ``<tool_call>`` JSON payload from an assistant turn.

    Any ``<think>...</think>`` reasoning blocks are stripped before searching for
    ``<tool_call>...</tool_call>`` so illustrative examples inside thoughts are ignored.
    """
    if not isinstance(assistant_text, str):
        raise ProtocolError("Assistant output must be a string.")

    cleaned = assistant_text
    if "</think>" in cleaned:
        cleaned = _THINK_BLOCK_RE.sub("", cleaned)
        if "</think>" in cleaned:
            cleaned = cleaned.rsplit("</think>", maxsplit=1)[-1]

    matches = _TOOL_CALL_RE.findall(cleaned)
    if not matches:
        raise ProtocolError("Missing <tool_call>...</tool_call> block in assistant turn.")

    raw_json = matches[-1].strip()
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"Malformed JSON in <tool_call>: {exc.msg}") from exc

    if not isinstance(payload, dict):
        raise ProtocolError("Tool call JSON must decode to an object.")

    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ProtocolError("Tool call JSON must include a non-empty string 'name'.")

    arguments = payload.get("arguments")
    if not isinstance(arguments, dict):
        raise ProtocolError("Tool call JSON must include an object 'arguments'.")

    return ParsedToolCall(name=name.strip(), arguments=arguments, raw_json=raw_json)


def format_tool_response(payload: dict[str, Any]) -> str:
    """Serialize an environment observation dictionary into ``<tool_response>`` XML."""
    return f"<tool_response>\n{json.dumps(payload)}\n</tool_response>"


def validate_experiment_inputs(inputs: Any, n_vars: int) -> dict[str, int]:
    """Validate that ``inputs`` maps every ``x0..x{n_vars-1}`` strictly to ``0`` or ``1``."""
    if not isinstance(inputs, Mapping):
        raise ProtocolError("'inputs' must be a JSON object mapping variable names to 0 or 1.")

    expected_keys = [f"x{i}" for i in range(n_vars)]
    expected_set = set(expected_keys)

    missing = [key for key in expected_keys if key not in inputs]
    if missing:
        raise ProtocolError(
            f"Missing required variables: {missing}. "
            f"Provide binary values (0 or 1) for all x0..x{n_vars - 1}."
        )

    extra = sorted(str(key) for key in inputs if key not in expected_set)
    if extra:
        raise ProtocolError(
            f"Unknown variable(s): {extra}. Valid variables are x0..x{n_vars - 1}."
        )

    validated: dict[str, int] = {}
    for key in expected_keys:
        val = inputs[key]
        if not isinstance(val, int) or isinstance(val, bool) or val not in (0, 1):
            raise ProtocolError(
                f"Invalid value for {key!r}: {val!r}. Expected integer 0 or 1."
            )
        validated[key] = val

    return validated
