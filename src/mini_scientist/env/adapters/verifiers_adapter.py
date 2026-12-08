"""Prime Intellect ``verifiers`` MultiTurnEnv adapter for BoolLab."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from mini_scientist.core.verifier import BoolLabVerifier
from mini_scientist.env.bool_lab_env import BoolLabEnv, EpisodeConfig
from mini_scientist.env.protocol import build_initial_user_message, build_system_prompt

try:
    import verifiers as vf  # type: ignore[import-not-found]

    HAS_VERIFIERS = True
except ImportError:
    vf = None
    HAS_VERIFIERS = False


class BaseMultiTurnEnv:
    """Fallback MultiTurnEnv base class when ``verifiers`` is not installed."""

    def __init__(
        self,
        dataset: Any = None,
        eval_dataset: Any = None,
        rubric: Any = None,
        max_turns: int = 32,
        **kwargs: Any,
    ) -> None:
        self.dataset = dataset
        self.eval_dataset = eval_dataset
        self.rubric = rubric
        self.max_turns = max_turns
        self.extra_kwargs = kwargs

    def is_completed(
        self, messages: Sequence[dict[str, str]], state: dict[str, Any], **kwargs: Any
    ) -> bool:
        """Return whether the rollout has reached a terminal state."""
        raise NotImplementedError

    def env_response(
        self, messages: Sequence[dict[str, str]], state: dict[str, Any], **kwargs: Any
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """Produce environment response messages and updated state."""
        raise NotImplementedError


_MultiTurnBase = vf.MultiTurnEnv if HAS_VERIFIERS and hasattr(vf, "MultiTurnEnv") else BaseMultiTurnEnv


class BoolLabVerifiersEnv(_MultiTurnBase):  # type: ignore[misc]
    """``verifiers``-compatible multi-turn environment wrapping :class:`BoolLabEnv`."""

    def __init__(
        self,
        dataset: Any = None,
        eval_dataset: Any = None,
        max_batch: int = 1,
        alpha_eff: float = 0.25,
        enable_partial_credit: bool = False,
        max_turns: int = 32,
        verifier: BoolLabVerifier | None = None,
        **kwargs: Any,
    ) -> None:
        self.max_batch = max_batch
        self.alpha_eff = alpha_eff
        self.enable_partial_credit = enable_partial_credit
        self.verifier = verifier if verifier is not None else BoolLabVerifier()
        super().__init__(
            dataset=dataset,
            eval_dataset=eval_dataset,
            max_turns=max_turns,
            **kwargs,
        )

    def _extract_episode_config(self, state: Mapping[str, Any]) -> EpisodeConfig:
        if "episode_config" in state:
            cfg = state["episode_config"]
            return cfg if isinstance(cfg, EpisodeConfig) else EpisodeConfig.from_row(cfg)
        if "config" in state:
            cfg = state["config"]
            return cfg if isinstance(cfg, EpisodeConfig) else EpisodeConfig.from_row(cfg)
        if "info" in state and isinstance(state["info"], Mapping) and "gt_bits_hex" in state["info"]:
            return EpisodeConfig.from_row(state["info"])
        if "gt_bits_hex" in state:
            return EpisodeConfig.from_row(state)
        raise KeyError(
            "Rollout state must provide 'episode_config', 'info', or EpisodeConfig fields."
        )

    def _ensure_env(self, state: dict[str, Any]) -> BoolLabEnv:
        existing = state.get("env")
        if isinstance(existing, BoolLabEnv):
            return existing

        config = self._extract_episode_config(state)
        seed = int(state.get("seed", 0))
        env = BoolLabEnv(
            max_batch=self.max_batch,
            alpha_eff=self.alpha_eff,
            enable_partial_credit=self.enable_partial_credit,
            verifier=self.verifier,
        )
        env.reset(config, seed=seed)
        state["env"] = env
        state.setdefault("done", False)
        state.setdefault("final_reward", 0.0)
        state.setdefault("exact_match", False)
        return env

    def build_initial_messages(
        self, config: EpisodeConfig | Mapping[str, Any], seed: int = 0
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """Create initial ``[system, user]`` messages and initialized rollout ``state``."""
        ep_cfg = config if isinstance(config, EpisodeConfig) else EpisodeConfig.from_row(config)
        env = BoolLabEnv(
            max_batch=self.max_batch,
            alpha_eff=self.alpha_eff,
            enable_partial_credit=self.enable_partial_credit,
            verifier=self.verifier,
        )
        messages = env.reset(ep_cfg, seed=seed)
        state: dict[str, Any] = {
            "env": env,
            "episode_config": ep_cfg,
            "seed": seed,
            "done": False,
            "final_reward": 0.0,
            "exact_match": False,
        }
        return messages, state

    def is_completed(
        self,
        messages: Sequence[dict[str, str]],
        state: dict[str, Any],
        **kwargs: Any,
    ) -> bool:
        """Return ``True`` once the episode has submitted or timed out."""
        if bool(state.get("done", False)):
            return True
        env = state.get("env")
        if isinstance(env, BoolLabEnv):
            return env.done
        return False

    def env_response(
        self,
        messages: Sequence[dict[str, str]],
        state: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """Step the episode using the latest assistant message and return observation(s)."""
        env = self._ensure_env(state)
        if env.done:
            state["done"] = True
            return [], state

        assistant_text = ""
        for msg in reversed(messages):
            if msg.get("role") == "assistant":
                assistant_text = str(msg.get("content", ""))
                break

        env_msg, reward, done, info = env.step(assistant_text)
        state["done"] = done
        state["turns"] = env.turns
        state["queries_used"] = env.queries_used
        state["step_info"] = info

        if done:
            state["final_reward"] = float(reward)
            state["exact_match"] = bool(info.get("exact_match", False))
            state["verify_result"] = info.get("verify_result")
            return [], state

        return ([env_msg] if env_msg is not None else []), state

    def score_rollout(self, state: dict[str, Any], **kwargs: Any) -> float:
        """Return the scalar episode reward stored in ``state``."""
        if "final_reward" in state:
            return float(state["final_reward"])
        verify_result = state.get("verify_result")
        if verify_result is not None and hasattr(verify_result, "reward"):
            return float(verify_result.reward)
        return 0.0


def _row_to_verifiers_record(row: Mapping[str, Any], max_batch: int) -> dict[str, Any]:
    cfg = EpisodeConfig.from_row(row)
    prompt = [
        {
            "role": "system",
            "content": build_system_prompt(
                n_vars=cfg.n_vars,
                budget=cfg.budget,
                noise_rate=cfg.noise_rate,
                max_batch=max_batch,
            ),
        },
        {
            "role": "user",
            "content": build_initial_user_message(cfg.budget),
        },
    ]
    return {
        "prompt": prompt,
        "answer": cfg.gt_expr,
        "info": dict(row),
    }


def load_environment(
    data_path: str | None = None,
    tier: str | None = None,
    max_batch: int = 1,
    alpha_eff: float = 0.25,
) -> BoolLabVerifiersEnv:
    """Load a :class:`BoolLabVerifiersEnv`, optionally backed by a Parquet dataset."""
    records: list[dict[str, Any]] | None = None
    max_turns = 32

    if data_path is not None:
        table = pq.read_table(Path(data_path))
        rows = table.to_pylist()
        if tier is not None:
            rows = [row for row in rows if row.get("tier") == tier]
        records = [_row_to_verifiers_record(row, max_batch=max_batch) for row in rows]
        if rows:
            max_turns = max(int(row["budget"]) + 2 for row in rows)

    return BoolLabVerifiersEnv(
        dataset=records,
        eval_dataset=records,
        max_batch=max_batch,
        alpha_eff=alpha_eff,
        max_turns=max_turns,
    )
