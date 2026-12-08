"""Tests for BoolLab protocol, multi-turn environment, adapters, and loss masking."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mini_scientist.core.truth_table import bits_to_hex, eval_expr_bits
from mini_scientist.env.adapters.verifiers_adapter import BoolLabVerifiersEnv, load_environment
from mini_scientist.env.adapters.verl_adapter import (
    RunExperimentTool,
    SubmitHypothesisTool,
    build_observation_loss_mask,
    compute_score,
    format_mask_overlay,
    mask_trajectory_messages,
)
from mini_scientist.env.bool_lab_env import BoolLabEnv, EpisodeConfig
from mini_scientist.env.protocol import ProtocolError, build_system_prompt, parse_tool_call
from mini_scientist.eval.baselines import (
    MultiTurnLLMPolicy,
    RandomQueryLLMPolicy,
    _OpenAIChatClient,
)


def _xor_episode_config(budget: int = 8, noise_rate: float = 0.0) -> EpisodeConfig:
    gt_expr = "x1 ^ x3"
    bits_hex = bits_to_hex(eval_expr_bits(gt_expr, n_vars=4))
    return EpisodeConfig(
        instance_id="easy-xor-0",
        n_vars=4,
        k_active=2,
        budget=budget,
        noise_rate=noise_rate,
        gt_expr=gt_expr,
        gt_bits_hex=bits_hex,
    )


def _extract_tool_response(env_msg: dict[str, str] | None) -> dict[str, object]:
    assert env_msg is not None
    assert env_msg["role"] == "user"
    content = env_msg["content"]
    assert content.startswith("<tool_response>\n")
    assert content.endswith("\n</tool_response>")
    inner = content.removeprefix("<tool_response>\n").removesuffix("\n</tool_response>")
    return json.loads(inner)


def test_example_trajectory_solve() -> None:
    """Replay the exact 7-turn XOR trajectory from PLAN.md and verify reward = 1.0625."""
    env = BoolLabEnv(max_batch=1, alpha_eff=0.25)
    cfg = _xor_episode_config(budget=8, noise_rate=0.0)
    init_msgs = env.reset(cfg, seed=0)

    assert len(init_msgs) == 2
    assert init_msgs[0]["role"] == "system"
    assert "x0, x1, x2, x3" in init_msgs[0]["content"]
    assert "budget of 8 experiments" in init_msgs[0]["content"]
    assert init_msgs[1] == {
        "role": "user",
        "content": "Begin your investigation. You have 8 queries remaining.",
    }

    turns_and_expected_outputs = [
        (
            "<think>\n"
            "First, establish a baseline at all zeros so I can perform single-variable (OFAT) "
            "perturbations to identify active variables.\n"
            "</think>\n"
            '<tool_call>{"name": "run_experiment", "arguments": {"inputs": '
            '{"x0": 0, "x1": 0, "x2": 0, "x3": 0}}}</tool_call>',
            0,
        ),
        (
            "<think>\n"
            "f(0,0,0,0) = 0. Let's test x1=1 alone.\n"
            "</think>\n"
            '<tool_call>{"name": "run_experiment", "arguments": {"inputs": '
            '{"x0": 0, "x1": 1, "x2": 0, "x3": 0}}}</tool_call>',
            1,
        ),
        (
            "<think>\n"
            "Flipping x1 changed output 0 -> 1, so x1 is definitely active! Now test x3=1 alone.\n"
            "</think>\n"
            '<tool_call>{"name": "run_experiment", "arguments": {"inputs": '
            '{"x0": 0, "x1": 0, "x2": 0, "x3": 1}}}</tool_call>',
            1,
        ),
        (
            "<think>\n"
            "Both x1 and x3 are active. Setting x1=1, x3=1 distinguishes OR (1) from XOR (0).\n"
            "</think>\n"
            '<tool_call>{"name": "run_experiment", "arguments": {"inputs": '
            '{"x0": 0, "x1": 1, "x2": 0, "x3": 1}}}</tool_call>',
            0,
        ),
        (
            "<think>\n"
            "Output is 0, confirming XOR on (x1, x3). Check (1,0,1,0) for distractors.\n"
            "</think>\n"
            '<tool_call>{"name": "run_experiment", "arguments": {"inputs": '
            '{"x0": 1, "x1": 0, "x2": 1, "x3": 0}}}</tool_call>',
            0,
        ),
        (
            "<think>\n"
            "To guard against x0 ^ x2 cancelling out at (1,0,1,0), check (1,0,0,0).\n"
            "</think>\n"
            '<tool_call>{"name": "run_experiment", "arguments": {"inputs": '
            '{"x0": 1, "x1": 0, "x2": 0, "x3": 0}}}</tool_call>',
            0,
        ),
    ]

    for idx, (assistant_msg, expected_y) in enumerate(turns_and_expected_outputs, start=1):
        env_msg, reward, done, info = env.step(assistant_msg)
        assert done is False
        assert reward == 0.0
        payload = _extract_tool_response(env_msg)
        assert payload["experiment_id"] == idx
        assert payload["output"] == expected_y
        assert payload["queries_used"] == idx
        assert payload["queries_remaining"] == 8 - idx
        assert info["queries_used"] == idx

    final_turn = (
        "<think>\n"
        "Consistent with x0 and x2 being inactive and f = x1 ^ x3. Submitting hypothesis.\n"
        "</think>\n"
        '<tool_call>{"name": "submit_hypothesis", "arguments": {"expression": "x1 ^ x3"}}'
        "</tool_call>"
    )
    env_msg, reward, done, info = env.step(final_turn)
    assert env_msg is None
    assert done is True
    assert info["exact_match"] is True
    assert info["valid_syntax"] is True
    assert info["queries_used"] == 6
    assert info["duplicate_queries"] == 0
    assert info["malformed_calls"] == 0
    assert len(info["history"]) == 6
    assert reward == pytest.approx(1.0 + 0.25 * (2 / 8))
    assert reward == pytest.approx(1.0625)

    with pytest.raises(RuntimeError):
        env.step(final_turn)


def test_budget_enforcement() -> None:
    """Exhausting budget rejects query B+1 without leaking GT, then allows clean submission."""
    budget = 4
    env = BoolLabEnv(max_batch=1, alpha_eff=0.25)
    cfg = _xor_episode_config(budget=budget, noise_rate=0.0)
    env.reset(cfg, seed=7)

    for i in range(budget):
        x0 = (i >> 0) & 1
        x1 = (i >> 1) & 1
        msg = (
            "<tool_call>"
            + json.dumps(
                {
                    "name": "run_experiment",
                    "arguments": {"inputs": {"x0": x0, "x1": x1, "x2": 0, "x3": 0}},
                }
            )
            + "</tool_call>"
        )
        env_msg, reward, done, _ = env.step(msg)
        assert done is False
        assert reward == 0.0
        payload = _extract_tool_response(env_msg)
        assert payload["queries_used"] == i + 1

    # Query B+1 must fail without leaking ground truth or incrementing queries_used.
    over_budget_msg = (
        '<tool_call>{"name": "run_experiment", "arguments": {"inputs": '
        '{"x0": 0, "x1": 0, "x2": 0, "x3": 1}}}</tool_call>'
    )
    env_msg, reward, done, info = env.step(over_budget_msg)
    assert done is False
    assert reward == 0.0
    assert env.queries_used == budget
    assert info["queries_used"] == budget

    err_payload = _extract_tool_response(env_msg)
    assert "error" in err_payload
    assert "output" not in err_payload
    assert cfg.gt_expr not in json.dumps(err_payload)
    assert "submit_hypothesis" in str(err_payload["error"])
    assert err_payload["queries_used"] == budget
    assert err_payload["queries_remaining"] == 0

    # Submitting hypothesis on next turn still works cleanly (turns = 6 == B + 2).
    submit_msg = (
        '<tool_call>{"name": "submit_hypothesis", "arguments": {"expression": "x1 ^ x3"}}'
        "</tool_call>"
    )
    env_msg, reward, done, info = env.step(submit_msg)
    assert env_msg is None
    assert done is True
    assert info["exact_match"] is True
    assert info["queries_used"] == budget
    assert reward == pytest.approx(1.0)


def test_noise_mode() -> None:
    """Noisy mode produces flipped outputs and does not penalize duplicate queries."""
    env = BoolLabEnv(max_batch=1, alpha_eff=0.25)
    cfg = _xor_episode_config(budget=16, noise_rate=0.5)
    env.reset(cfg, seed=123)

    query = (
        '<tool_call>{"name": "run_experiment", "arguments": {"inputs": '
        '{"x0": 0, "x1": 1, "x2": 0, "x3": 0}}}</tool_call>'
    )
    outputs: set[int] = set()
    for _ in range(12):
        env_msg, reward, done, _ = env.step(query)
        assert done is False
        assert reward == 0.0
        payload = _extract_tool_response(env_msg)
        outputs.add(int(payload["output"]))

    assert outputs == {0, 1}
    assert env.duplicate_queries == 11

    submit_msg = (
        '<tool_call>{"name": "submit_hypothesis", "arguments": {"expression": "x1 ^ x3"}}'
        "</tool_call>"
    )
    env_msg, reward, done, info = env.step(submit_msg)
    assert env_msg is None
    assert done is True
    assert info["exact_match"] is True
    assert info["duplicate_queries"] == 11
    expected_reward = 1.0 + 0.25 * (16 - 12) / 16
    assert reward == pytest.approx(expected_reward)


def test_malformed_and_timeout() -> None:
    """Malformed tool calls accumulate penalties and T_max = B + 2 forces timeout."""
    budget = 3  # max_turns = 5
    env = BoolLabEnv(max_batch=1, alpha_eff=0.25)
    cfg = _xor_episode_config(budget=budget, noise_rate=0.0)
    env.reset(cfg, seed=0)

    bad_turns = [
        "<tool_call>{not valid json</tool_call>",
        '<tool_call>{"name": "run_experiment", "arguments": {"inputs": {"x0": 0, "x1": 1}}}</tool_call>',
        '<tool_call>{"name": "run_experiment", "arguments": {"inputs": {"x0": 0, "x1": 2, "x2": 0, "x3": 0}}}</tool_call>',
        '<tool_call>{"name": "unknown_tool", "arguments": {}}</tool_call>',
    ]
    for i, bad in enumerate(bad_turns, start=1):
        env_msg, reward, done, info = env.step(bad)
        assert done is False
        assert reward == 0.0
        assert info["malformed_calls"] == i
        payload = _extract_tool_response(env_msg)
        assert "error" in payload

    # Turn 5 == B + 2 reaches T_max; another malformed call triggers timeout.
    env_msg, reward, done, info = env.step("No tool call at all")
    assert env_msg is None
    assert done is True
    assert info["timeout"] is True
    assert info["exact_match"] is False
    assert info["malformed_calls"] == 5
    # Penalty: -0.20 (no submission) - min(0.10, 5 * 0.02) = -0.30
    assert reward == pytest.approx(-0.30)


def test_think_block_and_batching() -> None:
    """Ignore example <tool_call> inside <think> and support batched inputs_list."""
    # Example <tool_call> inside <think> must be ignored.
    parsed = parse_tool_call(
        "<think>Remember syntax <tool_call>{\"name\": \"bad\", \"arguments\": {}}</tool_call></think>\n"
        '<tool_call>{"name": "submit_hypothesis", "arguments": {"expression": "x1 ^ x3"}}</tool_call>'
    )
    assert parsed.name == "submit_hypothesis"
    assert parsed.arguments == {"expression": "x1 ^ x3"}

    with pytest.raises(ProtocolError):
        parse_tool_call('<tool_call>{"name": "run_experiment", "arguments": "not_dict"}</tool_call>')

    # Batched execution
    cfg = EpisodeConfig.from_row(
        {
            "instance_id": "batch-test",
            "n_vars": 4,
            "k_active": 2,
            "budget": 8,
            "noise_rate": 0.0,
            "gt_expr": "x1 ^ x3",
            "gt_bits_hex": bits_to_hex(eval_expr_bits("x1 ^ x3", 4)),
        }
    )
    env = BoolLabEnv(max_batch=3)
    env.reset(cfg, seed=0)

    batch_call = (
        '<tool_call>{"name": "run_experiment", "arguments": {"inputs_list": ['
        '{"x0": 0, "x1": 0, "x2": 0, "x3": 0}, '
        '{"x0": 0, "x1": 1, "x2": 0, "x3": 0}, '
        '{"x0": 0, "x1": 1, "x2": 0, "x3": 1}'
        "]}}</tool_call>"
    )
    env_msg, reward, done, info = env.step(batch_call)
    assert done is False
    assert reward == 0.0
    assert info["queries_used"] == 3
    payload = _extract_tool_response(env_msg)
    exps = payload["experiments"]
    assert isinstance(exps, list)
    assert [e["output"] for e in exps] == [0, 1, 0]


def test_env_throughput() -> None:
    """Benchmark BoolLabEnv over >= 2,000 steps and assert > 10,000 steps/sec."""
    env = BoolLabEnv(max_batch=1, alpha_eff=0.25)
    cfg = _xor_episode_config(budget=8, noise_rate=0.0)
    queries = [
        '<tool_call>{"name": "run_experiment", "arguments": {"inputs": {"x0": 0, "x1": 0, "x2": 0, "x3": 0}}}</tool_call>',
        '<tool_call>{"name": "run_experiment", "arguments": {"inputs": {"x0": 0, "x1": 1, "x2": 0, "x3": 0}}}</tool_call>',
        '<tool_call>{"name": "run_experiment", "arguments": {"inputs": {"x0": 0, "x1": 0, "x2": 0, "x3": 1}}}</tool_call>',
        '<tool_call>{"name": "submit_hypothesis", "arguments": {"expression": "x1 ^ x3"}}</tool_call>',
    ]

    # Warmup
    for _ in range(10):
        env.reset(cfg, seed=0)
        for q in queries:
            env.step(q)

    episodes = 600  # 600 * 4 = 2,400 steps >= 2,000
    total_steps = episodes * len(queries)
    start = time.perf_counter()
    for ep in range(episodes):
        env.reset(cfg, seed=ep)
        for q in queries:
            env.step(q)
    elapsed = time.perf_counter() - start
    steps_per_sec = total_steps / elapsed
    print(f"\nBoolLabEnv throughput: {steps_per_sec:,.0f} steps/sec ({total_steps} steps in {elapsed:.4f}s)")
    assert steps_per_sec > 10_000.0


def test_verifiers_and_verl_adapters(tmp_path: Path) -> None:
    """Exercise BoolLabVerifiersEnv and verl_adapter tools + compute_score."""
    cfg = _xor_episode_config(budget=8, noise_rate=0.0)

    # 1. verifiers adapter
    vf_env = BoolLabVerifiersEnv(max_batch=1, alpha_eff=0.25)
    messages, state = vf_env.build_initial_messages(cfg, seed=0)
    assert vf_env.is_completed(messages, state) is False

    messages.append(
        {
            "role": "assistant",
            "content": (
                '<tool_call>{"name": "run_experiment", "arguments": {"inputs": '
                '{"x0": 0, "x1": 1, "x2": 0, "x3": 0}}}</tool_call>'
            ),
        }
    )
    obs_msgs, state = vf_env.env_response(messages, state)
    assert len(obs_msgs) == 1
    assert _extract_tool_response(obs_msgs[0])["output"] == 1
    assert vf_env.is_completed(messages, state) is False

    messages.extend(obs_msgs)
    messages.append(
        {
            "role": "assistant",
            "content": (
                '<tool_call>{"name": "submit_hypothesis", "arguments": {"expression": "x1 ^ x3"}}'
                "</tool_call>"
            ),
        }
    )
    obs_msgs, state = vf_env.env_response(messages, state)
    assert obs_msgs == []
    assert vf_env.is_completed(messages, state) is True
    assert state["exact_match"] is True
    assert vf_env.score_rollout(state) == pytest.approx(1.0 + 0.25 * (7 / 8))

    # Test load_environment with a Parquet file
    pq_path = tmp_path / "easy_val.parquet"
    table = pa.table(
        {
            "instance_id": [cfg.instance_id],
            "split": ["val"],
            "tier": ["easy"],
            "domain": ["bool_lab"],
            "n_vars": pa.array([cfg.n_vars], type=pa.int32()),
            "k_active": pa.array([cfg.k_active], type=pa.int32()),
            "budget": pa.array([cfg.budget], type=pa.int32()),
            "noise_rate": [cfg.noise_rate],
            "modulus": pa.array([0], type=pa.int32()),
            "gt_expr": [cfg.gt_expr],
            "gt_bits_hex": [cfg.gt_bits_hex],
            "canonical_hash": ["abc"],
            "p_equiv_hash": ["def"],
            "active_vars": pa.array([[1, 3]], type=pa.list_(pa.int32())),
            "balance": [0.5],
            "seed": pa.array([0], type=pa.int64()),
        }
    )
    pq.write_table(table, pq_path)
    loaded = load_environment(data_path=str(pq_path), tier="easy")
    assert loaded.dataset is not None
    assert len(loaded.dataset) == 1
    assert loaded.dataset[0]["answer"] == "x1 ^ x3"

    # 2. verl adapter tools + compute_score
    shared_envs: dict[str, BoolLabEnv] = {}
    run_tool = RunExperimentTool(env_registry=shared_envs)
    submit_tool = SubmitHypothesisTool(env_registry=shared_envs)
    assert run_tool.get_openai_tool_schema()["function"]["name"] == "run_experiment"
    assert submit_tool.get_openai_tool_schema()["function"]["name"] == "submit_hypothesis"

    run_tool.create("rollout-1", cfg, seed=0)
    obs_text, rew, meta = run_tool.execute(
        "rollout-1", {"inputs": {"x0": 0, "x1": 1, "x2": 0, "x3": 1}}
    )
    assert "<tool_response>" in obs_text
    assert rew == 0.0
    assert meta["done"] is False

    obs_text, rew, meta = submit_tool.execute("rollout-1", {"expression": "x1 ^ x3"})
    assert obs_text == ""
    assert meta["done"] is True
    assert meta["exact_match"] is True
    assert rew == pytest.approx(1.0 + 0.25 * (7 / 8))

    score = compute_score(
        data_source="bool_lab",
        solution_str='<think>done</think><tool_call>{"name": "submit_hypothesis", "arguments": {"expression": "x1 ^ x3"}}</tool_call>',
        ground_truth={
            "gt_bits_hex": cfg.gt_bits_hex,
            "n_vars": cfg.n_vars,
            "budget": cfg.budget,
            "noise_rate": cfg.noise_rate,
        },
        extra_info={"queries_used": 6, "queried_indices": [0, 2, 8, 10, 5, 1]},
    )
    assert score == pytest.approx(1.0625)


def test_observation_loss_masking() -> None:
    """Loss mask is 1 strictly on assistant tokens and 0 on system/user/tool_response."""
    segments = [
        ("system", [10, 11, 12]),
        ("user", [20, 21]),
        ("assistant", [30, 31, 32, 33]),
        ("tool_response", [40, 41, 42]),
        ("assistant", [50, 51]),
    ]
    input_ids, loss_mask = build_observation_loss_mask(segments)
    assert input_ids == [10, 11, 12, 20, 21, 30, 31, 32, 33, 40, 41, 42, 50, 51]
    assert loss_mask == [0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1]
    assert sum(loss_mask) == 6

    # Trajectory message helper
    vocab: dict[str, int] = {}

    def whitespace_tok(text: str) -> list[int]:
        ids: list[int] = []
        for tok in text.split():
            if tok not in vocab:
                vocab[tok] = len(vocab) + 1
            ids.append(vocab[tok])
        return ids

    messages = [
        {"role": "system", "content": "sys prompt"},
        {"role": "user", "content": "begin"},
        {"role": "assistant", "content": "<think> plan </think> <tool_call> run </tool_call>"},
        {"role": "user", "content": "<tool_response> 0 </tool_response>"},
        {"role": "assistant", "content": "<think> ans </think> <tool_call> submit </tool_call>"},
    ]
    traj_ids, traj_mask = mask_trajectory_messages(messages, whitespace_tok)
    assert len(traj_ids) == len(traj_mask)
    # 2 sys + 1 user + 6 assistant + 3 tool_response + 6 assistant = 18 tokens
    assert traj_mask == [0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1]

    inv_vocab = {idx: tok for tok, idx in vocab.items()}
    tokens = [inv_vocab[idx] for idx in traj_ids]
    overlay = format_mask_overlay(tokens, traj_mask)
    assert "[0:sys] [0:prompt] [0:begin]" in overlay
    assert "[1:<think>] [1:plan] [1:</think>]" in overlay
    assert "[0:<tool_response>] [0:0] [0:</tool_response>]" in overlay
    assert "[1:submit] [1:</tool_call>]" in overlay


def test_build_system_prompt_brevity_and_oneshot() -> None:
    """System prompt includes brevity rule, 1-shot example for x0..x{n-1}, and core clauses."""
    prompt = build_system_prompt(n_vars=4, budget=8, noise_rate=0.0, max_batch=1)
    assert "f(x0, x1, x2, x3) -> {0, 1}" in prompt
    assert "Valid variables are x0..x3 (each must be 0 or 1)." in prompt
    assert "You have a budget of 8 experiments. Noise rate: 0.0." in prompt
    assert "Allowed operators: & (AND), | (OR), ^ (XOR), ~ (NOT), parentheses." in prompt
    assert "run_experiment" in prompt
    assert "submit_hypothesis" in prompt
    assert "inputs_list" not in prompt
    assert (
        "Keep reasoning brief (1-3 sentences inside <think>...</think>), then output "
        "exactly ONE <tool_call>...</tool_call> JSON block and stop immediately. "
        "Do not fabricate <tool_response> blocks."
    ) in prompt
    expected_example = (
        '<tool_call>{"name": "run_experiment", "arguments": {"inputs": '
        '{"x0": 0, "x1": 0, "x2": 0, "x3": 0}}}</tool_call>'
    )
    assert expected_example in prompt

    batched_prompt = build_system_prompt(n_vars=6, budget=12, noise_rate=0.1, max_batch=3)
    assert "f(x0, x1, x2, x3, x4, x5) -> {0, 1}" in batched_prompt
    assert "Valid variables are x0..x5 (each must be 0 or 1)." in batched_prompt
    assert "You have a budget of 12 experiments. Noise rate: 0.1." in batched_prompt
    assert "inputs_list" in batched_prompt
    assert (
        '{"x0": 0, "x1": 0, "x2": 0, "x3": 0, "x4": 0, "x5": 0}'
    ) in batched_prompt


def test_openai_chat_client_stop_and_thinking_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    """_OpenAIChatClient sends stop/chat_template_kwargs and repairs stripped </tool_call>."""
    captured_requests: list[dict[str, object]] = []
    mock_response_body: dict[str, object] = {}

    class _DummyResponse:
        def __init__(self, body: dict[str, object]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _DummyResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req: object, timeout: float = 0.0) -> _DummyResponse:
        del timeout
        data = json.loads(req.data.decode("utf-8"))  # type: ignore[attr-defined]
        captured_requests.append(data)
        return _DummyResponse(mock_response_body)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    # 1. With stop=("</tool_call>",) and disable_thinking=True, stripped </tool_call> is restored.
    mock_response_body.clear()
    mock_response_body.update(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": (
                            "<think>Probe origin first.</think>\n"
                            '<tool_call>{"name": "run_experiment", '
                            '"arguments": {"inputs": {"x0": 0, "x1": 0}}}'
                        )
                    },
                }
            ]
        }
    )
    client = _OpenAIChatClient(
        api_base="http://127.0.0.1:8000/v1",
        model="test-model",
        stop=("</tool_call>",),
        disable_thinking=True,
    )
    reply = client.chat([{"role": "user", "content": "hi"}])
    assert captured_requests[-1]["stop"] == ["</tool_call>"]
    assert captured_requests[-1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert reply.endswith("</tool_call>")
    parsed = parse_tool_call(reply)
    assert parsed.name == "run_experiment"
    assert parsed.arguments == {"inputs": {"x0": 0, "x1": 0}}

    # 2. If </tool_call> is already present, do not duplicate it.
    mock_response_body["choices"][0]["message"]["content"] = (  # type: ignore[index]
        '<tool_call>{"name": "submit_hypothesis", "arguments": {"expression": "x0"}}</tool_call>'
    )
    reply_complete = client.chat([{"role": "user", "content": "submit"}])
    assert reply_complete.count("</tool_call>") == 1

    # 3. Default client omits stop and chat_template_kwargs.
    plain_client = _OpenAIChatClient(api_base="http://127.0.0.1:8000/v1", model="test-model")
    plain_client.chat([{"role": "user", "content": "hi"}])
    assert "stop" not in captured_requests[-1]
    assert "chat_template_kwargs" not in captured_requests[-1]

    # 4. Policy wiring defaults and overrides.
    multi_default = MultiTurnLLMPolicy(api_base="http://127.0.0.1:8000/v1", model="test-model")
    assert multi_default.client.stop == ("</tool_call>",)
    assert multi_default.client.disable_thinking is False

    multi_custom = MultiTurnLLMPolicy(
        api_base="http://127.0.0.1:8000/v1",
        model="test-model",
        stop=None,
        disable_thinking=True,
    )
    assert multi_custom.client.stop is None
    assert multi_custom.client.disable_thinking is True

    rand_custom = RandomQueryLLMPolicy(
        api_base="http://127.0.0.1:8000/v1",
        model="test-model",
        disable_thinking=True,
    )
    assert rand_custom.client.disable_thinking is True
