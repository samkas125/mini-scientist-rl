# Mini-Scientist RL (`BoolLab`)

> **Closed-loop active scientific law discovery under tight query budgets with deterministic, sub-millisecond verification.**

`Mini-Scientist RL (BoolLab)` is a compact, verifiable multi-turn reinforcement learning environment where an LLM agent acts as an experimental scientist. Instead of passively predicting from pre-collected tables, the agent operates inside a Partially Observable Markov Decision Process (POMDP): it iteratively chooses experimental inputs (`run_experiment`), observes binary or modular outcomes (optionally corrupted by flip noise), updates its beliefs, and submits a symbolic scientific law (`submit_hypothesis`) before exhausting its strict query budget $B$.

---

## Why Active Experimentation & Deterministic Verification?

- **Active vs. Passive Discovery**: Under a tight budget ($B \ll 2^n$), passive or naive queries leave the true law unidentifiable. Optimal discovery requires **active information gain**—isolating active variables (e.g., One-Factor-At-a-Time / OFAT interventions), designing maximally splitting queries ($p \approx 0.5$, yielding $\approx 1.0\text{ bit/query}$), and replicating ambiguous queries when observations are noisy.
- **Zero-LLM-Judge Deterministic Verification**: Every hypothesis is parsed with a strict Python `ast` whitelist (never `eval()`/`exec()`), compiled to bit-packed `uint64` truth tables (or $\mathbb{Z}_p$ polynomial tables for `ModLaw`), and checked for **exact functional equivalence** across the entire $2^n$ (or $p^n$) domain in **~0.013 ms per call**—eliminating LLM-judge latency, cost, and reward hacking.
- **Zero-Leakage Curriculum & OOD Suite**: Train, validation, and test splits are strictly disjoint under both **canonical truth-table hashes** and **permutation-invariant P-equivalence hashes** (`k_active <= 6`), paired with three zero-shot out-of-distribution (OOD) test tiers (`ood_scale`, `ood_noisy`, and `ood_mod_law`).

---

## Architecture & Repository Layout

```mermaid
flowchart LR
    Agent["LLM Policy / Agent"] -->|"XML tool_call: run_experiment or submit_hypothesis"| Env["BoolLabEnv / ModLawEnv (POMDP)"]
    Env -->|"XML tool_response: output, queries_used, queries_remaining"| Agent
    Env -->|"run_experiment"| Oracle["Truth Table / ModLaw Table (+ optional flip noise)"]
    Env -->|"submit_hypothesis"| Verifier["BoolLabVerifier / ModLawVerifier (AST whitelist + uint64 evaluator)"]
    Verifier -->|"Exact match, gated efficiency bonus, penalties"| Reward["Scalar Episode Reward"]
    Env -->|"Trajectory (query_indices, outputs)"| VS["VersionSpace & Behavior Metrics (OFAT, active focus, IG)"]
    Env <-->|"Multi-turn rollouts"| Adapters["verl / verifiers Adapters"]
    Adapters -->|"M_{i,t} = 1 strictly on assistant tokens"| LossMask["Observation-Token Loss Masking (Dr. GRPO)"]
```

Every turn wraps tool calls in `<tool_call>...</tool_call>` (stripping any `<think>...</think>` reasoning blocks before parsing) and returns environment observations inside `<tool_response>...</tool_response>`.

### Repository Layout

```text
mini-scientist-rl/
├── configs/
│   ├── curriculum.yaml            # 6-tier specs (3 ID + 3 OOD) and 3-stage curriculum schedule
│   ├── eval_suite.yaml            # Evaluation suite defaults
│   └── grpo_qwen3b_a100.yaml      # 1x A100 (80GB) Dr. GRPO + LoRA + vLLM sleep-mode config
├── data/
│   ├── default/                   # Default unique_capped Parquet splits + manifest.json
│   └── smoke/                     # Fast smoke-test Parquet splits + manifest.json
├── outputs/
│   ├── local_eval.json            # Measured local baseline evaluation results
│   └── plots/                     # 5 portfolio PNG figures rendered by scripts/plot_results.py
├── scripts/
│   ├── run_eval.py                # CLI evaluator for random, ofat, oracle, llm, random_llm
│   ├── plot_results.py            # Generates the 5 portfolio PNG plots
│   └── train_grpo.sh              # 1x A100 launcher for verl / prime-rl (--mode, --dry-run)
├── src/mini_scientist/
│   ├── core/
│   │   ├── parser.py              # Whitelisted Boolean AST parser (max 256 chars, 64 nodes, depth 12)
│   │   ├── truth_table.py         # Bit-packed uint64 evaluator, influence, P-equivalence, subtable_to_expr
│   │   ├── verifier.py            # BoolLabVerifier exact equivalence + anti-hacking rewards
│   │   ├── generator.py           # Procedural non-degenerate circuit generator (TIER_CONFIGS)
│   │   └── mod_law.py             # OOD ModLaw domain: AST parser, Z_p evaluator, verifier, ModLawEnv
│   ├── data/
│   │   └── build_datasets.py      # Deterministic zero-leakage Parquet builder (bool-lab-build-data)
│   ├── env/
│   │   ├── protocol.py            # System prompt, <tool_call>/<tool_response> XML/JSON protocol
│   │   ├── bool_lab_env.py        # Fast multi-turn BoolLabEnv (supports optional batching)
│   │   └── adapters/
│   │       ├── verl_adapter.py    # verl BaseTool wrappers, compute_score, observation loss masking
│   │       └── verifiers_adapter.py # Prime Intellect verifiers MultiTurnEnv (load_environment)
│   ├── oracle/
│   │   └── version_space.py       # Exact/sampled Bayesian VersionSpace & GreedyInfoGainOracle
│   └── eval/
│       ├── baselines.py           # RandomQuerySolverPolicy, OFATHeuristicPolicy, GreedyOraclePolicy, LLM & SFT export
│       └── behavior_metrics.py    # ofat_rate, duplicate_query_rate, active_variable_focus, IG curves
└── tests/                         # 91 unit, protocol, leakage, latency, throughput, and masking tests
```

---

## Quickstart

### 1. Installation (`uv` + `.venv`)

```bash
uv venv
uv pip install -e ".[dev]"
```

Optional RL / GPU backend extras (install on your Linux/CUDA training host):

```bash
uv pip install -e ".[verifiers]"   # Prime Intellect verifiers / prime-rl adapter
uv pip install -e ".[verl]"        # verl multi-turn PPO/GRPO trainer
uv pip install -e ".[rl]"          # torch, transformers, peft, accelerate
```

### 2. Run Tests & Linter

```bash
.venv/bin/pytest -v
.venv/bin/ruff check src tests scripts
```

All **91 tests** (safety parsing, P-equivalence, zero-leakage assertions, protocol/budget/noise/timeout enforcement, throughput, `verl`/`verifiers` adapters, observation loss masking, ModLaw, and VersionSpace oracle) and `ruff` checks (`E, F, I, UP, B`, line length 100) pass cleanly.

### 3. Build Zero-Leakage Datasets

Build the default `unique_capped` dataset (or use the `bool-lab-build-data` console entrypoint):

```bash
.venv/bin/python -m mini_scientist.data.build_datasets \
  --output-dir data/default \
  --preset unique_capped
```

**Presets (`PRESET_COUNTS`):**
- `smoke`: `40 / 80 / 80` train (`easy / medium / hard`) and `9 / 20 / 20 / 20 / 20 / 20` val/test (`109` val, `109` test).
- `unique_capped`: deduplicates by `canonical_hash` so every training/eval circuit is functionally unique (`42 / 3,447 / 6,000` train = `9,489` total; `9 / 250 / 250 / 250 / 250 / 250` val/test = `1,259` each in `data/default/manifest.json`).
- `full`: fills target training counts (`4,000 / 6,000 / 6,000` train; `250` per tier val/test) by allowing distinct equivalent expressions when unique truth tables saturate (e.g., `easy` has exactly `60` non-degenerate `n=4, k=2` functions, partitioned `42 / 9 / 9`).

**Zero-Leakage Partitioning (`verify_zero_leakage`):**
- `easy`: exact universe of `60` non-degenerate functions partitioned `42 / 9 / 9` by `canonical_hash`.
- `medium` & `ood_noisy`: partitioned `80% / 10% / 10%` by `canonical_hash` (`ood_noisy` val/test buckets `8`/`9` are strictly disjoint from `medium` train buckets `0..7`).
- `hard` & `ood_scale`: partitioned by **P-equivalence hash** (`p_equivalence_hash`, invariant to variable permutations of the `k_active` subtable) so isomorphic circuits never leak across splits.
- `ood_mod_law`: partitioned `50% / 50%` between val and test by `mod_canonical_hash`.

### 4. Run Baseline Evaluations

Evaluate `random`, `ofat`, and `oracle` across all 6 tiers on `data/default` (`test` split):

```bash
.venv/bin/python scripts/run_eval.py \
  --data-dir data/default \
  --split test \
  --policies random ofat oracle \
  --max-episodes 50 \
  --sample-size 2048 \
  --seed 42 \
  --output outputs/local_eval.json
```

To evaluate an OpenAI-compatible LLM endpoint (`--policies llm random_llm`):

```bash
.venv/bin/python scripts/run_eval.py \
  --data-dir data/default \
  --split test \
  --policies llm random_llm \
  --api-base http://localhost:8000/v1 \
  --model Qwen/Qwen2.5-3B-Instruct \
  --api-key-env OPENAI_API_KEY \
  --output outputs/llm_eval.json
```

### 5. Generate the 5 Portfolio Plots

```bash
.venv/bin/python scripts/plot_results.py \
  --eval-json outputs/local_eval.json \
  --output-dir outputs/plots
```

Pass `--train-log <path.json|jsonl>` to overlay real RL training curves. This renders 5 figures in `outputs/plots/`:
1. `01_learning_curves.png` — Curriculum Pass@1 & mean queries used across training steps (or target reference vs. baselines).
2. `02_active_vs_passive_discovery.png` — Grouped Pass@1 comparison across all in-distribution and OOD tiers.
3. `03_info_gain_entropy_curves.png` — Remaining version-space entropy $\log_2 |\mathcal{V}_t|$ vs. query turn against the theoretical $1.0\text{ bit/query}$ bound.
4. `04_emergent_scientific_behaviors.png` — OFAT rate, active-variable focus, duplicate query rate, and mean bits/query.
5. `05_ood_transfer_robustness.png` — Zero-shot OOD Pass@1 and query efficiency on `ood_scale`, `ood_noisy`, and `ood_mod_law`.

---

## Difficulty Curriculum & OOD Domains

Defined in [`configs/curriculum.yaml`](configs/curriculum.yaml) and [`src/mini_scientist/core/generator.py`](src/mini_scientist/core/generator.py):

| Tier | Domain | $n_{\text{vars}}$ | $k_{\text{active}}$ | Max Depth / Degree | Noise Rate | Budget $B$ | Max Turns $T_{\max}$ | Train / Val / Test Target |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy` | `bool_lab` | 4 | 2 | depth 2 | `0.00` | 8 | 10 | 4,000 / 250 / 250 *(42 / 9 / 9 unique)* |
| `medium` | `bool_lab` | 6 | 3 | depth 3 | `0.00` | 14 | 16 | 6,000 / 250 / 250 *(3,447 / 250 / 250 unique)* |
| `hard` | `bool_lab` | 8 | 4 | depth 4 | `0.00` | 22 | 24 | 6,000 / 250 / 250 |
| `ood_scale` | `bool_lab` | 10 | 4 | depth 4 | `0.00` | 28 | 30 | 0 / 250 / 250 |
| `ood_noisy` | `bool_lab` | 6 | 3 | depth 3 | `0.10` | 24 | 26 | 0 / 250 / 250 |
| `ood_mod_law` | `mod_law` ($\mathbb{Z}_5$) | 4 | 2–3 | degree 2 | `0.00` | 16 | 18 | 0 / 250 / 250 |

- **Boolean non-degeneracy constraints**: Every generated Boolean circuit satisfies `balance_min = 0.125` to `balance_max = 0.875`, strictly positive Boolean influence on all `k_active` variables (`active_variables`), and gate weights `and: 0.40, or: 0.35, xor: 0.25`.
- **3-Stage Curriculum Schedule** (`curriculum_schedule` in `configs/curriculum.yaml`):
  - **Stage 1 (`warmup_easy`, steps `0–80`)**: `easy: 1.00`
  - **Stage 2 (`core_easy_medium`, steps `80–220`)**: `easy: 0.30`, `medium: 0.70`
  - **Stage 3 (`hard_mastery`, steps `220–400`)**: `medium: 0.20`, `hard: 0.80`

---

## Anti-Reward-Hacking & Verifier Design

1. **Binary Exact Equivalence (`BoolLabVerifier` & `ModLawVerifier`)**:
   - Full-domain verification checks bit-packed `np.array_equal(pred_bits, gt_bits)` across all $2^n$ inputs (or `pred_table == gt_table` over $\mathbb{Z}_p^n$).
   - `enable_partial_credit` is `false` by default (`R_exact = 1.0` if exact match else `0.0`), preventing agents from hacking unqueried accuracy or constant predictions.
2. **Gated Efficiency Bonus**:
   - $R_{\text{eff}} = \alpha_{\text{eff}} \cdot \frac{\max(0, B - q)}{B}$ with default $\alpha_{\text{eff}} = 0.25$, awarded **only when `exact_match=True`**. Submitting early with a wrong guess yields `0.0` efficiency bonus.
3. **Noise-Aware Duplicate & Protocol Penalties**:
   - `malformed_pen = min(0.10, 0.02 * malformed_calls)` (`-0.02` per malformed call, capped at `-0.10`).
   - `dup_pen = min(0.10, 0.02 * duplicate_queries)` when `noise_rate == 0.0` (`-0.02` per repeat query, capped at `-0.10`), and **automatically `0.0` when `noise_rate > 0.0`** so agents can replicate noisy measurements without penalty.
   - Missing or unparseable final submission incurs an additional `-0.20` penalty.
4. **AST Whitelist & Complexity Limits (`parser.py` & `mod_law.py`)**:
   - Never uses `eval()` or `exec()`. Expressions are parsed with `ast.parse(..., mode="eval")` and validated node-by-node against a strict AST whitelist (`&`, `|`, `^`, `~`, `x0..x{n-1}`, constants `0`/`1` for `BoolLab`; `+`, `-`, `*`, `**` with integer exponent `0..4`, unary `+`/`-`, integer constants, `x0..x{n-1}` for `ModLaw`).
   - Hard caps: `max_chars=256`, `max_nodes=64`, `max_depth=12`.
5. **Observation-Token Loss Masking (`verl_adapter.py`)**:
   - `build_observation_loss_mask` and `mask_trajectory_messages` enforce $M_{i,t} = 1$ **strictly on `"assistant"` tokens** and $M_{i,t} = 0$ on `"system"`, `"user"`, `"tool_response"`, and `"tool"` tokens, preventing RL policy gradients from training on environment-injected `<tool_response>` observations.

---

## Measured Local Benchmarks

### Engine & Verifier Throughput

- **Verifier speed**: `13.35 ms` for 1,000 `n=10` verifications (**`0.0133 ms/call`**).
- **Environment throughput**: **`141,920 steps/sec`** on `BoolLabEnv` (CPU, pure Python + NumPy bit-packed `uint64`).

### Baseline Evaluation Results (`outputs/local_eval.json`)

Evaluated on `data/default` (`split=test`, `seed=42`, `max_episodes=50`, `sample_size=2048`; `easy` has all `N=9` unique test instances, all other tiers have `N=50`):

| Tier | Policy | $N$ | Pass@1 | Mean Queries | Mean Reward | Bits / Query | OFAT Rate | Active Focus | Dup Rate | Split Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy` | `random` | 9 | 77.8% | 8.00 | 0.778 | 0.697 | 0.190 | 0.575 | 0.000 | 0.298 |
| `easy` | `ofat` | 9 | 88.9% | 6.78 | 0.927 | 0.865 | 0.256 | 0.563 | 0.000 | 0.310 |
| `easy` | `oracle` | 9 | **100.0%** | **6.00** | **1.062** | **0.997** | 0.226 | 0.527 | 0.000 | **0.460** |
| `medium` | `random` | 50 | 38.0% | 14.00 | 0.380 | 0.727 | 0.094 | 0.492 | 0.000 | 0.305 |
| `medium` | `ofat` | 50 | 22.0% | 13.96 | 0.221 | 0.626 | 0.123 | 0.517 | 0.000 | 0.232 |
| `medium` | `oracle` | 50 | **100.0%** | **12.22** | **1.032** | **0.991** | 0.122 | 0.534 | 0.000 | **0.477** |
| `hard` | `random` | 50 | 0.0% | 22.00 | 0.000 | 0.533 | 0.029 | 0.501 | 0.000 | 0.213 |
| `hard` | `ofat` | 50 | 0.0% | 16.42 | 0.000 | 0.697 | 0.097 | 0.536 | 0.000 | 0.208 |
| `hard` | `oracle` | 50 | 0.0% | 11.30 | 0.000 | 0.892 | 0.099 | 0.526 | 0.000 | 0.370 |
| `ood_scale` | `random` | 50 | 0.0% | 28.00 | 0.000 | 0.426 | 0.012 | 0.410 | 0.000 | 0.168 |
| `ood_scale` | `ofat` | 50 | 0.0% | 18.60 | 0.000 | 0.639 | 0.075 | 0.424 | 0.000 | 0.174 |
| `ood_scale` | `oracle` | 50 | 0.0% | 11.10 | 0.000 | 0.887 | 0.066 | 0.429 | 0.000 | 0.381 |
| `ood_noisy` | `random` | 50 | 42.0% | 24.00 | 0.420 | 0.375 | 0.103 | 0.496 | 0.000 | 0.282 |
| `ood_noisy` | `ofat` | 50 | 38.0% | 24.00 | 0.380 | 0.376 | 0.107 | 0.505 | 0.000 | 0.251 |
| `ood_noisy` | `oracle` | 50 | **68.0%** | 24.00 | **0.680** | **0.442** | 0.106 | 0.496 | 0.073 | **0.379** |
| `ood_mod_law` | `random` | 50 | 98.0% | 16.00 | 0.976 | — | 0.031 | 0.596 | 0.000 | — |
| `ood_mod_law` | `ofat` | 50 | 18.0% | 9.00 | 0.200 | — | 0.625 | 0.600 | 0.000 | — |
| `ood_mod_law` | `oracle` | 50 | **100.0%** | 15.00 | **1.016** | — | 0.357 | 0.602 | 0.000 | — |

> **Why Sampled Version-Space Collapse Motivates RL**: On `easy` and `medium` (`n_vars <= 6, k_active <= 3`), `VersionSpace` enumerates the exact hypothesis space and `oracle` hits **100.0% Pass@1** at ~`0.99` bits/query. On `hard` (`n=8, k=4`, $\binom{8}{4}\cdot 2^{16} = 4{,}587{,}520$ functions) and `ood_scale` (`n=10, k=4`, $\binom{10}{4}\cdot 2^{16} = 13{,}762{,}560$ functions), sampling `sample_size=2048` hypotheses almost never contains the true function, causing `oracle` (and `random`/`ofat` solvers built on sampled `VersionSpace`) to collapse to **0.0% Pass@1**. Unlike finite-table enumeration, a **multi-turn RL policy** learns compositional variable screening, algebraic/Boolean synthesis, and active querying strategies that scale to high-dimensional spaces. On `ood_noisy`, `oracle` achieves **68.0% Pass@1** by selectively replicating uncertain points (`duplicate_rate = 0.073`). On `ood_mod_law`, `ofat` drops to `18.0%` because single-bit steps around one base point miss cross-variable quadratic terms ($x_i x_j$), whereas `oracle` recovers **100.0%** via rank-maximizing queries.

---

## 1× A100 (80GB) Multi-Turn GRPO Training

Use [`scripts/train_grpo.sh`](scripts/train_grpo.sh) with [`configs/grpo_qwen3b_a100.yaml`](configs/grpo_qwen3b_a100.yaml) to launch **Dr. GRPO** (`variant: dr_grpo`, `loss_aggregation: token_mean`, `observation_loss_masking: true`, `group_size: 8`, `prompts_per_step: 16`, `total_steps: 400`, `alpha_eff: 0.25`):

```bash
# Dry-run pre-flight check (verifies datasets, GPU/CUDA, RL backend, and prints resolved command)
./scripts/train_grpo.sh --mode smoke --dry-run

# 1. Smoke run (Qwen2.5-1.5B-Instruct, easy tier, 50 steps)
./scripts/train_grpo.sh --mode smoke --backend verl

# 2. Flagship 1x A100 80GB Dr. GRPO run (Qwen2.5-3B-Instruct, 400-step 3-stage curriculum)
./scripts/train_grpo.sh --mode flagship --backend verl

# 3. Ablation: no efficiency bonus (alpha_eff=0.0)
./scripts/train_grpo.sh --mode ablation_no_eff --backend verl

# 4. Ablation: SFT baseline on oracle trajectories (outputs/grpo_qwen3b_a100_sft/sft_trajectories.jsonl)
./scripts/train_grpo.sh --mode ablation_sft --backend verl

# Alternative Prime Intellect verifiers / prime-rl backend (vf-rl / prime-rl)
./scripts/train_grpo.sh --mode flagship --backend prime-rl
```

### Model & 1× A100 (80GB) Memory Notes

- **`Qwen/Qwen2.5-3B-Instruct` / `Qwen/Qwen3-4B`**: Fits comfortably on a single A100 80GB with **LoRA (`r=32`, `alpha=64`, `all-linear`, BF16)** or **Full BF16 + CPU reference offload**, using colocated vLLM sleep mode (`colocated_sleep_mode: true`, `gpu_memory_utilization: 0.45`) and `max_context_length` up to `4096` (`easy`/`medium`) and `6144` (`hard`).
- **`Qwen/Qwen2.5-Coder-7B-Instruct` / `Qwen/Qwen3-8B`**: Fits on **1× A100 80GB** with **LoRA `r=32` (`BF16`) + colocated vLLM sleep mode** (pass a custom `--config <PATH>` overriding `model.name` and, if desired, tightening `gpu_memory_utilization`).
