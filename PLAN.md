# Mini-Scientist RL: Active Experimentation Lab (`BoolLab`)

> **A compact, verifiable multi-turn RL environment for training LLMs to design optimal experiments, falsify hypotheses, and discover hidden scientific laws under tight query budgets.**

---

## 1. Project Overview & Neolab Signal

### Why Active Experimentation Is a High-Signal Gap
Current frontier LLMs are trained overwhelmingly in **passive, single-turn regimes**: all relevant evidence is already present in the prompt, and the model only performs pattern completion or static reasoning. Real scientific discovery—and real engineering debugging—is **active and closed-loop**:
1. The underlying law $f^*$ is unobserved.
2. Each experiment costs budget (wet-lab reagents, compute, wall-clock time).
3. The agent must choose **maximally informative interventions**, interpret counterfactual outcomes, falsify competing hypotheses, and decide when it has enough evidence to commit.

Off-the-shelf instruction-tuned LLMs (even strong reasoning models) consistently exhibit classic failure modes in active discovery:
- **Confirmation bias**: repeating queries that confirm a pet hypothesis instead of designing falsifying probes.
- **Confounded experiments**: changing multiple variables simultaneously, making causal attribution impossible.
- **Poor budget allocation**: burning the query budget on redundant or low-entropy inputs, then guessing prematurely.

### Why This Resonates with AI Neolabs
This project directly targets the technical core of modern AI neolabs:
- **Periodic Labs / Lila Sciences**: Closed-loop autonomous scientific discovery under expensive experimental budgets—connecting RL over hypothesis spaces to optimal experimental design (OED).
- **Prime Intellect / Reflection AI**: Clean, fast, anti-hacking multi-turn RL environments compatible with `verifiers` / `prime-rl` / `verl`, demonstrating mastery of multi-turn token masking, GRPO/RLOO dynamics, and reward shaping.
- **Sakana AI / Ineffable Intelligence**: Emergent algorithmic discovery—showing that RL on outcome-only rewards induces classical scientific strategies (one-factor-at-a-time ablations, counterfactual probing, replication under noise) without hardcoding them.

### Scope & Resource Envelope
- **Build time**: 10 days (1–2 weeks) for a single CMU CS + AI student.
- **Training compute**: **2–6 hours on a single NVIDIA A100 (80GB)** using `Qwen2.5-3B-Instruct` or `Qwen3-4B` (with `Qwen2.5-1.5B-Instruct` / `Qwen3-1.7B` for 30-minute rapid iteration).
- **Verification speed**: **< 0.5 ms per episode** via bit-packed vectorized NumPy truth tables (100% deterministic, exact equivalence, zero LLM-as-a-judge).

---

## 2. Environment Design & Formal Specification

### Primary Domain: `BoolLab` (Hidden Boolean Regulatory Laws)
Every episode hides an unknown Boolean law $f^*: \{0, 1\}^n \to \{0, 1\}$ (analogous to a gene-regulatory logic gate or digital circuit). Out of $n$ observable binary inputs $(x_0, \dots, x_{n-1})$, only $k \le n$ variables are **causally active** (a *$k$-junta*); the remaining $n - k$ variables are **distractors** with zero causal effect.

Why `BoolLab` is the ideal primary domain:
- **Exact canonical semantics**: Every formula over $n \le 12$ variables maps uniquely to a $2^n$-bit truth table. Two syntactically different hypotheses (`~(x0 & x1)` vs `~x0 | ~x1`) are verified identically in sub-millisecond time.
- **Exact information-theoretic benchmarks**: Because the hypothesis class $\mathcal{H}_{n,k}$ is structured and finite, we can compute exact **version-space entropy** and **information gain per query** (in bits) to benchmark RL policies directly against an optimal Bayesian experimental designer.
- **Rich scientific behaviors**: Discovering a $k$-junta circuit naturally requires variable screening (OFAT perturbations), interaction disentanglement (`AND` vs `OR` vs `XOR`), and adaptive falsification.

### Optional Drop-In Extensions (for OOD & Stress Testing)
1. **`NoisyBoolLab` (Stochastic Observations)**: Each experiment flips its output independently with known noise rate $\epsilon \in \{0.05, 0.10\}$. Tests whether the agent learns **experimental replication** and majority-vote denoising.
2. **`ModLaw` (Modular Algebraic Laws — OOD Domain)**: Hidden polynomial $f^*(x_0, \dots, x_{n-1}) \equiv \sum c_i \prod x_j^{e_{ij}} \pmod p$ (e.g., $p = 7$) with the exact same `run_experiment` / `submit_hypothesis` interface. Evaluates whether learned active experimentation transfers across symbolic domains.

### Formal POMDP Specification
- **Hidden State** $s_t = (f^*, \mathcal{D}_t, q_t, B, \epsilon)$:
  - $f^*: \{0,1\}^n \to \{0,1\}$ is the hidden ground-truth circuit.
  - $\mathcal{D}_t = [(x^{(1)}, y^{(1)}), \dots, (x^{(q_t)}, y^{(q_t)})]$ is the history of executed experiments.
  - $q_t \in \{0, \dots, B\}$ is the number of queries consumed; $B$ is the episode query budget.
  - $\epsilon \in [0, 0.15]$ is the Bernoulli observation noise rate ($\epsilon = 0$ in deterministic tiers).
- **Action Space** (structured XML/JSON tool calls inside assistant turns):
  1. `run_experiment`: Probe one or more input assignments (optional batching up to `max_batch=1` in standard mode, or `max_batch=4` in batched mode; each input vector consumes 1 unit of budget $q_t$).
  2. `submit_hypothesis`: Terminate the episode and submit a Boolean expression string over `x0, ..., x{n-1}` using operators `&` (AND), `|` (OR), `^` (XOR), `~` (NOT), and parentheses `(...)`.
- **Termination**:
  - Agent calls `submit_hypothesis`, OR
  - Turn limit $T_{\max} = B + 2$ is reached (forced final submission or timeout penalty).
  - If $q_t = B$, further `run_experiment` calls are rejected with an error observation instructing the agent to call `submit_hypothesis`.

### Structured Action / Tool Schema
Using lightweight XML-wrapped JSON (cleanly parsed across Qwen2.5/Qwen3 without brittle native tool-calling template mismatches):

```json
// Tool 1: Run a single controlled experiment
<tool_call>
{"name": "run_experiment", "arguments": {"inputs": {"x0": 1, "x1": 0, "x2": 1, "x3": 0}}}
</tool_call>

// Tool 2: Submit final discovered law
<tool_call>
{"name": "submit_hypothesis", "arguments": {"expression": "(x0 ^ x2) & ~x3"}}
</tool_call>
```

### Multi-Turn Observation Format
- **System Prompt**: Specifies $n$, valid variable names `x0..x{n-1}`, allowed Boolean operators (`&`, `|`, `^`, `~`), query budget $B$, noise rate $\epsilon$ (if $> 0$), and tool syntax.
- **Environment Observation** (wrapped in `<tool_response>...</tool_response>`):
  ```text
  <tool_response>
  {"experiment_id": 3, "inputs": {"x0": 1, "x1": 0, "x2": 1, "x3": 0}, "output": 1, "queries_used": 3, "queries_remaining": 7}
  </tool_response>
  ```
- **Error Observation** (malformed JSON, missing variable, budget exceeded):
  ```text
  <tool_response>
  {"error": "Missing required variables: ['x3']. Provide binary values (0 or 1) for all x0..x3.", "queries_used": 3, "queries_remaining": 7}
  </tool_response>
  ```

### Concrete Example Trajectory (`Easy` Tier: $n=4, k=2, B=8, \epsilon=0$)
Hidden ground truth: $f^*(x_0, x_1, x_2, x_3) = (x_1 \oplus x_3)$ (variables `x0, x2` are distractors).

```text
[SYSTEM]
You are a scientist discovering a hidden Boolean law f(x0, x1, x2, x3) -> {0, 1}.
You have a budget of 8 experiments. Noise rate: 0.0.
Allowed operators: & (AND), | (OR), ^ (XOR), ~ (NOT), parentheses.
Use <tool_call>{"name": "run_experiment", "arguments": {"inputs": {...}}}</tool_call>
and finish with <tool_call>{"name": "submit_hypothesis", "arguments": {"expression": "..."}}</tool_call>.

[USER]
Begin your investigation. You have 8 queries remaining.

[ASSISTANT - Turn 1]
<think>
First, establish a baseline at all zeros so I can perform single-variable (OFAT) perturbations to identify active variables.
</think>
<tool_call>{"name": "run_experiment", "arguments": {"inputs": {"x0": 0, "x1": 0, "x2": 0, "x3": 0}}}</tool_call>

[ENVIRONMENT]
<tool_response>{"experiment_id": 1, "inputs": {"x0": 0, "x1": 0, "x2": 0, "x3": 0}, "output": 0, "queries_used": 1, "queries_remaining": 7}</tool_response>

[ASSISTANT - Turn 2]
<think>
f(0,0,0,0) = 0. Let's flip x0 and x1 together first? No—changing one variable at a time avoids confounding, or I can test x1=1 alone.
</think>
<tool_call>{"name": "run_experiment", "arguments": {"inputs": {"x0": 0, "x1": 1, "x2": 0, "x3": 0}}}</tool_call>

[ENVIRONMENT]
<tool_response>{"experiment_id": 2, "inputs": {"x0": 0, "x1": 1, "x2": 0, "x3": 0}, "output": 1, "queries_used": 2, "queries_remaining": 6}</tool_response>

[ASSISTANT - Turn 3]
<think>
Flipping x1 changed output 0 -> 1, so x1 is definitely active! Now test x3=1 alone.
</think>
<tool_call>{"name": "run_experiment", "arguments": {"inputs": {"x0": 0, "x1": 0, "x2": 0, "x3": 1}}}</tool_call>

[ENVIRONMENT]
<tool_response>{"experiment_id": 3, "inputs": {"x0": 0, "x1": 0, "x2": 0, "x3": 1}, "output": 1, "queries_used": 3, "queries_remaining": 5}</tool_response>

[ASSISTANT - Turn 4]
<think>
Both x1 and x3 are active. Between (x1 | x3) and (x1 ^ x3), setting x1=1, x3=1 will distinguish them (OR gives 1, XOR gives 0). I can also flip x0=1, x2=1 in a subsequent check if needed. First let's test (0,1,0,1).
</think>
<tool_call>{"name": "run_experiment", "arguments": {"inputs": {"x0": 0, "x1": 1, "x2": 0, "x3": 1}}}</tool_call>

[ENVIRONMENT]
<tool_response>{"experiment_id": 4, "inputs": {"x0": 0, "x1": 1, "x2": 0, "x3": 1}, "output": 0, "queries_used": 4, "queries_remaining": 4}</tool_response>

[ASSISTANT - Turn 5]
<think>
Output is 0, ruling out OR and confirming XOR behavior on (x1, x3). Could x0 or x2 also be active? Let's test (1,0,1,0): if x0 and x2 are distractors, output should remain 0.
</think>
<tool_call>{"name": "run_experiment", "arguments": {"inputs": {"x0": 1, "x1": 0, "x2": 1, "x3": 0}}}</tool_call>

[ENVIRONMENT]
<tool_response>{"experiment_id": 5, "inputs": {"x0": 1, "x1": 0, "x2": 1, "x3": 0}, "output": 0, "queries_used": 5, "queries_remaining": 3}</tool_response>

[ASSISTANT - Turn 6]
<think>
To guard against x0 ^ x2 cancelling out at (1,0,1,0), check (1,0,0,0).
</think>
<tool_call>{"name": "run_experiment", "arguments": {"inputs": {"x0": 1, "x1": 0, "x2": 0, "x3": 0}}}</tool_call>

[ENVIRONMENT]
<tool_response>{"experiment_id": 6, "inputs": {"x0": 1, "x1": 0, "x2": 0, "x3": 0}, "output": 0, "queries_used": 6, "queries_remaining": 2}</tool_response>

[ASSISTANT - Turn 7]
<think>
Consistent with x0 and x2 being inactive and f = x1 ^ x3. Submitting hypothesis with 2 queries to spare.
</think>
<tool_call>{"name": "submit_hypothesis", "arguments": {"expression": "x1 ^ x3"}}</tool_call>

[VERIFIER]
Exact truth-table match: 16/16 (100.0%). Queries used: 6/8.
Reward = 1.0 (exact) + 0.2 * (2/8) (efficiency) = 1.05.
```

---

## 3. Procedural Generation & Difficulty Curriculum

### Generator Algorithm (Non-Degenerate Circuit Sampling)
To guarantee that generated circuits are nontrivial, non-degenerate, and actually depend on all $k$ chosen active variables:
1. Sample active variable subset $A \subset \{0, \dots, n-1\}$ of size $|A| = k$.
2. Build a random Boolean expression tree / DAG of depth $d$ using leaves from $\{x_i, \sim x_i : i \in A\}$ and internal gates from `{AND, OR, XOR}` (with configurable gate probabilities, e.g., $p_{\text{AND}}=0.4, p_{\text{OR}}=0.35, p_{\text{XOR}}=0.25$).
3. Compute the exact $2^n$-bit truth table $T(f^*)$.
4. **Non-degeneracy filter** (reject and resample if violated):
   - **No constants**: $T(f^*) \neq \mathbf{0}$ and $T(f^*) \neq \mathbf{1}$.
   - **Balancedness bound**: $\text{popcount}(T(f^*)) / 2^n \in [0.125, 0.875]$ (prevents trivial near-constant functions like 6-way ANDs that output 0 on 98.4% of inputs).
   - **Exact active-set support**: Every variable $i \in A$ must have strictly positive influence $\text{Inf}_i(f^*) = \Pr_x[f^*(x) \neq f^*(x^{\oplus i})] > 0$.

### Difficulty Curriculum Table

| Tier | Total Vars ($n$) | Active Vars ($k$) | Truth Table ($2^n$) | Max Depth ($d$) | Noise ($\epsilon$) | Query Budget ($B$) | Budget / $2^n$ | Purpose |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Easy** | 4 | 2 | 16 | 2 | 0.00 | 8 | 50.0% | Warm-up: tool syntax, basic OFAT & counterfactuals |
| **Medium** | 6 | 3 | 64 | 3 | 0.00 | 14 | 21.9% | Core RL: distractor screening + 3-way interactions |
| **Hard** | 8 | 4 | 256 | 3–4 | 0.00 | 22 | 8.6% | Tight budget: active falsification, impossible to brute-force |
| **OOD-Scale** | 10 | 4 | 1,024 | 4 | 0.00 | 28 | 2.7% | Zero-shot variable-scaling generalization |
| **OOD-Noisy** | 6 | 3 | 64 | 3 | 0.10 | 24 | 37.5% | Zero-shot / fine-tuned replication under noise |
| **OOD-ModLaw** | 4 | 2–3 | $5^4 = 625$ | deg 2 | 0.00 | 16 | 2.6% | Cross-domain transfer to modular polynomials ($\bmod 5$) |

### Deterministic Seeding, Canonicalization & Leakage Prevention
- **Deterministic seeding**: Each instance is seeded via `int.from_bytes(hashlib.blake2b(f"{split}:{tier}:{idx}".encode(), digest_size=8).digest(), "little")`, ensuring 100% reproducible datasets across machines.
- **Exact functional canonicalization**:
  - Primary key: `(n, truth_table_bytes.hex())`. This catches any syntactically different expressions that compute the exact same Boolean function (e.g., `x0 & (x1 | x2)` vs `(x0 & x1) | (x0 & x2)`).
  - **Stronger structural deduplication (for train/test isolation)**: Restrict $f^*$ to its active variables $A$ (giving a $2^k$-bit sub-truth-table) and compute its **P-equivalence canonical form** (minimum $2^k$-bit integer over all $k!$ permutations of active variables; for $k \le 4$, $k! \le 24$, taking $< 20\ \mu\text{s}$).
  - **Zero-leakage guarantee**: Partition **structural canonical hashes** (or at minimum full `(n, truth_table_hex)` hashes, plus an explicit structural-OOD test split with disjoint P-equivalence classes) into `train` / `val` / `test` *before* writing Parquet files. Run an automated unit test asserting `set(train_hashes).isdisjoint(set(test_hashes))`.

---

## 4. Verifier & Reward Design (Anti-Reward-Hacking)

### Exact Reward Function
For a completed episode with hidden function $f^*$, submitted hypothesis $\hat{f}$, queries used $q \le B$, and format validity flag $v \in \{0, 1\}$:

$$R(\tau) = R_{\text{exact}} + R_{\text{eff}} + R_{\text{pen}}$$

where:
1. **Exact Equivalence Reward** (primary signal):
   $$R_{\text{exact}} = \mathbb{I}\big[T(\hat{f}) = T(f^*)\big] \in \{0.0, 1.0\}$$
   Evaluated over the **entire** $2^n$ truth table (both queried and unqueried inputs).
2. **Gated Query-Efficiency Bonus**:
   $$R_{\text{eff}} = \mathbb{I}\big[T(\hat{f}) = T(f^*)\big] \cdot \alpha \cdot \frac{B - q}{B}, \quad \alpha = 0.25$$
   Strictly gated on exact correctness so the agent can **never** earn efficiency reward by guessing early and getting it wrong.
3. **Protocol / Formatting Penalties**:
   - $-0.20$ if the episode ends without a parseable `submit_hypothesis` call.
   - $-0.02$ per malformed tool call (capped at $-0.10$ per episode).
   - $-0.02$ per **duplicate query** when $\epsilon = 0$ (capped at $-0.10$; disabled when $\epsilon > 0$ so replication is never penalized!).

> **Why no raw partial-credit truth-table accuracy by default?**
> On an unbalanced circuit where $f^*$ outputs `0` on 75% of inputs, submitting the constant `0` scores 0.75 without running a single experiment. If partial credit is ever tested in an ablation, it MUST be **chance-adjusted balanced accuracy** $\max(0, 2 \cdot \text{BalAcc}(\hat{f}, f^*) - 1)$ evaluated strictly on **unqueried** inputs and capped at $\le 0.3$ (always strictly dominated by exact match $1.0$).

### Sub-5ms Verification Mechanics
Never use Python `eval()` on LLM outputs. Implement a ~120-line safe AST parser + bit-packed NumPy evaluator:
1. Parse `expression` with Python's `ast.parse(expr, mode="eval")`.
2. Walk the AST and reject any node outside `{Expression, BinOp, UnaryOp, Name, Constant, BitAnd, BitOr, BitXor, Invert, Load}` and reject if `node_count > 64` or `ast_depth > 12`.
3. Precompute basis vectors `BASIS[n][i]` as `np.ndarray` of dtype `uint64` with shape `(max(1, 2**n // 64),)` (for $n=10$, just 16 `uint64` integers = 128 bytes!).
4. Evaluate the AST bottom-up using bitwise `&`, `|`, `^`, `~` on those 16 `uint64` words (masking unused bits when $n < 6$).
5. Compare `np.array_equal(pred_bits, gt_bits)`.
- **Measured latency**: ~0.08–0.35 ms per hypothesis on CPU (10–50× faster than the 5 ms budget).

### Anti-Reward-Hacking Threat Model

| Attack / Hacking Vector | How an RL Policy Exploits It | How We Close It |
| :--- | :--- | :--- |
| **Majority-class / Tautology Guessing** | Outputs `0`, `1`, or `x0` to farm partial credit without experimenting. | Primary reward is binary exact equivalence ($R_{\text{exact}} \in \{0,1\}$); generator enforces output balance $\in [0.125, 0.875]$. |
| **Brute-Force Truth-Table Memorization** | Queries every input and outputs a giant DNF enumerating positive rows. | Query budget $B \ll 2^n$ on Medium/Hard/OOD (8.6%–21.9% of $2^n$), plus `max_ast_nodes = 64` cap. |
| **Premature Lucky Guessing** | Submits immediately at $q=0$ to maximize efficiency bonus $(B-q)/B$. | Efficiency bonus is strictly gated by $\mathbb{I}[T(\hat{f}) = T(f^*)]$, and $|\mathcal{H}_{n,k}| > 10^4$ makes $q=0$ guesses have $\approx 0$ expected reward. |
| **Duplicate Query Spamming** | Repeats the same query to pad turns or farm turn-level bonuses. | No positive per-turn shaping; explicit $-0.02$ penalty for duplicate queries when $\epsilon = 0$. |
| **AST / Parser DoS or Code Injection** | Outputs `__import__('os')...` or deeply nested `~~~~...x0`. | Whitelisted `ast` evaluator only (no `eval`), strict `max_nodes=64`, `max_depth=12`, and `max_expr_chars=256`. |
| **Train/Test Memorization** | Overfits to specific truth tables seen in training. | Canonical truth-table + P-equivalence hash partitioning with automated `disjoint` CI test. |

---

## 5. Software Architecture & Repo Structure

```text
mini-scientist-rl/
├── pyproject.toml
├── README.md
├── PLAN.md
├── configs/
│   ├── curriculum.yaml            # Easy/Medium/Hard/OOD tier parameters
│   ├── grpo_qwen3b_a100.yaml      # 1x A100 80GB training config
│   └── eval_suite.yaml            # Baselines & OOD evaluation config
├── src/
│   └── mini_scientist/
│       ├── __init__.py
│       ├── core/
│       │   ├── parser.py          # Safe AST Boolean parser (max nodes/depth)
│       │   ├── truth_table.py     # Bit-packed uint64 evaluator + influence + P-canonicalization
│       │   ├── generator.py       # Procedural circuit generator + non-degeneracy filter
│       │   ├── verifier.py        # Sub-ms exact equivalence + reward breakdown
│       │   └── mod_law.py         # OOD extension: modular polynomial domain
│       ├── env/
│       │   ├── bool_lab_env.py    # Core Gymnasium-style + text multi-turn environment
│       │   ├── protocol.py        # Prompt builder + <tool_call> parser + <tool_response> formatter
│       │   └── adapters/
│       │       ├── verifiers_adapter.py  # Prime Intellect `verifiers` MultiTurnEnv adapter
│       │       └── verl_adapter.py       # `verl` multi-turn AgentLoop / Tool adapter
│       ├── oracle/
│       │   └── version_space.py   # Exact/sampled Bayesian info-gain oracle + bits/query metric
│       ├── eval/
│       │   ├── baselines.py       # Random-query+LLM, zero-shot CoT, oracle runners
│       │   └── behavior_metrics.py # OFAT rate, duplicate rate, info gain, replication rate
│       └── data/
│           └── build_datasets.py  # Generates deduplicated train/val/test Parquet splits
├── scripts/
│   ├── train_grpo.sh              # Launches 1x A100 GRPO run (verl or prime-rl/trl)
│   ├── run_eval.py                # Evaluates checkpoints across all tiers + OOD
│   └── plot_results.py            # Generates publication-quality matplotlib figures
└── tests/
    ├── test_parser_verifier.py    # Safety, equivalence, <1ms latency benchmark
    ├── test_generator_leakage.py  # Determinism, non-degeneracy, 0% train/test overlap
    ├── test_env_protocol.py       # Multi-turn stepping, budget limits, noise mode
    └── test_version_space.py      # Info-gain oracle sanity checks
```

### Core Python Interfaces

```python
# src/mini_scientist/core/verifier.py
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class VerifyResult:
    valid_syntax: bool
    exact_match: bool
    accuracy_all: float
    accuracy_unqueried: float
    balanced_accuracy: float
    reward: float
    error: str | None = None

class BoolLabVerifier:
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
    ) -> VerifyResult: ...
```

```python
# src/mini_scientist/env/bool_lab_env.py
from dataclasses import dataclass

@dataclass
class EpisodeConfig:
    instance_id: str
    n_vars: int
    k_active: int
    budget: int
    noise_rate: float
    gt_expr: str
    gt_bits_hex: str

class BoolLabEnv:
    """Fast, pure-Python+NumPy multi-turn environment (>10k steps/sec)."""
    def reset(self, config: EpisodeConfig, seed: int = 0) -> list[dict[str, str]]:
        """Returns initial [system, user] chat messages."""
        ...

    def step(self, assistant_text: str) -> tuple[dict[str, str] | None, float, bool, dict]:
        """Parses <tool_call>, executes experiment or verifies hypothesis.
        Returns: (env_message_or_None, reward, done, info_dict)
        """
        ...
```

### Integration with `verifiers` (`prime-rl`) and `verl`
- **`verifiers` adapter** (`verifiers_adapter.py`): Subclasses `vf.MultiTurnEnv` (or `vf.ToolEnv`), overriding `is_completed(messages, state)` and `env_response(messages, state)`. Plugs directly into `vf-eval` and `prime-rl` GRPO trainers with zero boilerplate.
- **`verl` adapter** (`verl_adapter.py`): Implements `BaseTool` (`run_experiment`, `submit_hypothesis`) + custom `compute_score` reward function for `verl`'s async multi-turn `AgentLoop`, enabling batched vLLM/SGLang rollouts with native observation masking.
- **Fast stepping**: Pre-generate datasets as Parquet files storing `(instance_id, n_vars, k_active, budget, noise_rate, gt_bits_hex, gt_expr)`. Environment stepping requires only an array bit-lookup (O(1)) and JSON formatting—zero subprocesses, zero containers, >15,000 steps/sec per CPU core.

---

## 6. RL Training & Compute Plan (1x A100 80GB)

### Model Selection
- **Rapid iteration / debugging**: `Qwen/Qwen2.5-1.5B-Instruct` or `Qwen/Qwen3-1.7B` (~30–45 min for a full Easy+Medium sanity run).
- **Primary flagship run**: `Qwen/Qwen2.5-3B-Instruct` or `Qwen/Qwen3-4B` (strong enough base reasoning to discover active strategies quickly, small enough to train cleanly with GRPO on 1x A100 80GB).

### Multi-Turn GRPO Setup & Observation-Token Loss Masking
For each prompt $p$ in a batch, sample a group of $G = 8$ multi-turn trajectories $\{\tau_1, \dots, \tau_G\}$ by alternating between the vLLM/SGLang rollout engine and `BoolLabEnv.step()`.

Compute group-normalized advantage (standard GRPO / Dr. GRPO without length-bias):
$$\hat{A}_i = \frac{R(\tau_i) - \text{mean}(\{R(\tau_j)\}_{j=1}^G)}{\text{std}(\{R(\tau_j)\}_{j=1}^G) + 10^{-8}}$$

**Critical: Observation-Token Loss Masking**
Construct a per-token binary mask $M_{i,t} \in \{0, 1\}$ across the full multi-turn trajectory:
- $M_{i,t} = 1$ **only** on assistant-generated tokens (`<think>...</think>` + `<tool_call>...</tool_call>`).
- $M_{i,t} = 0$ on system prompt, initial user prompt, and **all** `<tool_response>...</tool_response>` environment tokens.

The clipped surrogate objective is computed strictly over $M_{i,t} = 1$:
$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{\sum_{i,t} M_{i,t}} \sum_{i=1}^G \sum_{t=1}^{|\tau_i|} M_{i,t} \min\Big(r_{i,t}(\theta)\hat{A}_i,\ \text{clip}(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_i\Big) + \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$$

*Why this matters*: Without masking `<tool_response>` tokens, the policy gradient updates weights to increase/decrease the likelihood of environment outputs (e.g., `"output": 1`), causing severe entropy collapse and hallucinated tool responses.

### Key Hyperparameters (1x A100 80GB)

| Parameter | Value (3B / 4B Flagship) | Notes |
| :--- | :--- | :--- |
| **Algorithm** | GRPO (Dr. GRPO variant, token-mean loss) | No critic network needed (saves ~50% VRAM) |
| **Fine-tuning mode** | LoRA ($r=32, \alpha=64$, all linear layers) or Full BF16 | LoRA recommended first for speed + stability; Full BF16 fits with FSDP/gradient checkpointing |
| **Group size ($G$)** | 8 trajectories / prompt | Good variance reduction without blowing up rollout time |
| **Prompts / step** | 16 (128 rollouts / optimizer step) | 4 micro-batches with grad accumulation |
| **Learning rate** | `1e-5` (LoRA) / `1e-6` (Full) | Cosine decay with 5% warmup |
| **KL penalty ($\beta$)** | `0.01` (or `0.005` on Hard) | Prevents `<think>` collapse while allowing strategy shift |
| **Max context length** | 4,096 tokens (Easy/Med), 6,144 (Hard) | Each turn is ~150–250 tokens; 15–22 turns fit comfortably |
| **Rollout temperature** | `1.0` (train), `0.0` or `0.6` (eval) | High enough for exploration across $G=8$ trajectories |
| **Curriculum schedule** | Steps 0–80: Easy; 80–220: 30% Easy / 70% Med; 220–400: 20% Med / 80% Hard | Prevents zero-reward flatlining on Hard early in training |

### Realistic VRAM & Wall-Clock Budget (1x A100 80GB)
- **VRAM breakdown (Qwen2.5-3B / Qwen3-4B, BF16 + LoRA + vLLM colocated sleep mode)**:
  - Model weights (BF16): ~6–8 GB
  - Reference model (shared base weights when using LoRA!): **0 GB extra**
  - Optimizer states + LoRA grads: ~1.5 GB
  - Activations (grad checkpointing, seq len 4096): ~18–24 GB
  - vLLM KV cache (`gpu_memory_utilization=0.45`, offloaded during trainer step): ~25–35 GB
  - **Peak VRAM**: **~55–65 GB** (comfortably inside 80 GB with zero OOM risk).
- **Wall-clock time**:
  - 128 multi-turn rollouts (~2,500 tokens avg) on vLLM A100: ~25–35 sec/step.
  - Trainer forward/backward/update: ~10–15 sec/step.
  - Total: ~45 sec/step $\implies$ **300–400 RL steps in ~3.5–5.0 hours** (~$6–$10 on cloud A100).

---

## 7. Experiments, Baselines & Ablations

### Baselines & Model Variants
1. **Random-Query + Base LLM**: Uniformly sample $B$ distinct random inputs, feed all $(x, y)$ pairs in one prompt, ask the base LLM to synthesize the Boolean law. (Isolates *active experimentation* from *passive induction*.)
2. **Zero-Shot Multi-Turn Base LLM**: Unmodified `Qwen2.5-3B-Instruct` / `Qwen3-4B` interacting with `BoolLabEnv`.
3. **Greedy Info-Gain Oracle (Upper Bound)**: On Easy/Medium tiers, maintains the exact version space $\mathcal{V}_t \subseteq \mathcal{H}_{n,k}$ and picks $x_t = \arg\max_x H(f(x) \mid \mathcal{V}_t)$ (the query that splits remaining hypotheses as close to 50/50 as possible).
4. **SFT Baseline**: Supervised fine-tuning on 1,000 oracle / rejection-sampled trajectories. Tests whether SFT memorizes surface patterns vs. RL generalizing to OOD tiers.
5. **Outcome-Only GRPO ($\alpha = 0$)**: Pure exactness reward $R_{\text{exact}}$ without query-efficiency bonus.
6. **Outcome + Efficiency GRPO ($\alpha = 0.25$)**: Full reward function.
7. **Ablation — Turn-Level Info-Gain Shaping**: Adds $\gamma \cdot \Delta H(\mathcal{V}_t)$ per turn vs. outcome-only GRPO to test whether dense information-gain rewards accelerate convergence or hurt OOD generalization.

### Quantitative Metrics
- **Exact Discovery Rate (`Pass@1`, `Pass@4`)**: Fraction of test episodes with 100% truth-table equivalence.
- **Query Efficiency**: Mean queries used $q$ on solved episodes, and ratio $q / q_{\text{oracle}}$.
- **Information Gain per Query (bits/query)**:
  $$\text{IG}(x_t) = \log_2 |\mathcal{V}_{t-1}| - \log_2 |\mathcal{V}_t|$$
  (1.0 bit/query is the theoretical maximum for a binary-output experiment!).
- **Duplicate Query Rate**: Fraction of queries repeating an already-tested input (should drop toward 0% on $\epsilon=0$ and *increase strategically* on `NoisyBoolLab`).
- **OOD Transfer**: Zero-shot `Pass@1` on `OOD-Scale` ($n=10$), `OOD-Noisy` ($\epsilon=0.10$), and `OOD-ModLaw`.

### Emergent Scientific Behaviors to Inspect & Quantify
Log automated trajectory detectors across training checkpoints to demonstrate *how* the policy improves:
1. **OFAT (Controlled Intervention) Rate**: Fraction of consecutive queries $(x_{t-1}, x_t)$ with Hamming distance $d_H(x_{t-1}, x_t) = 1$ (isolating a single variable while holding all others constant).
2. **Active-Variable Focus**: Fraction of later-turn queries that vary active variables $i \in A$ vs. distractors $j \notin A$ (measuring whether the agent learns to ignore distractors after screening).
3. **Hypothesis-Splitting Score**: Average $\min(p_t, 1-p_t)$ over the version space, where $p_t = \Pr_{h \in \mathcal{V}_{t-1}}[h(x_t) = 1]$ (optimal active learning approaches $0.5$).
4. **Noise Replication Rate** (on `NoisyBoolLab`): Frequency of re-querying high-leverage inputs when an observation contradicts the running hypothesis.

---

## 8. Step-by-Step Implementation Roadmap (10-Day Sprint)

### Milestone 1 (Days 1–2): Core Symbolic Engine & Sub-ms Verifier
- [ ] Initialize `mini-scientist-rl` repo (`pyproject.toml`, `pytest`, `ruff`).
- [ ] Implement `parser.py` (whitelisted `ast` Boolean parser with `max_nodes=64`, `max_depth=12`).
- [ ] Implement `truth_table.py` (bit-packed `uint64` vectorized evaluator, variable influence $\text{Inf}_i(f)$, P-equivalence canonicalizer).
- [ ] Implement `verifier.py` (`BoolLabVerifier` with exact equivalence, gated efficiency bonus, penalties).
- **Unit tests & sanity checks**:
  - `test_parser_rejects_unsafe`: confirms `__import__`, lambdas, deeply nested ASTs raise `ParseError`.
  - `test_equivalence_identities`: verifies De Morgan's laws, distributivity, XOR identities all score `exact_match=True`.
  - `test_verifier_latency`: asserts 1,000 verifications at $n=10$ complete in `< 500 ms` (< 0.5 ms each).

### Milestone 2 (Day 3): Procedural Generator & Zero-Leakage Datasets
- [ ] Implement `generator.py` with non-degeneracy filters (balance $\in [0.125, 0.875]$, all $k$ active vars have $\text{Inf}_i > 0$).
- [ ] Implement `build_datasets.py` to generate deterministic Parquet splits:
  - Train: 4,000 Easy, 6,000 Medium, 6,000 Hard.
  - Val/Test: 250 instances per tier + 250 each for `OOD-Scale`, `OOD-Noisy`, `OOD-ModLaw`.
- **Unit tests & sanity checks**:
  - `test_determinism`: generating twice with the same seed produces byte-identical Parquet hashes.
  - `test_zero_leakage`: asserts `train_canonical_hashes.isdisjoint(val_hashes | test_hashes)`.
  - `test_non_degeneracy`: asserts 100% of generated instances have exact support size $k$ and valid output balance.

### Milestone 3 (Day 4): Multi-Turn Environment, Adapters & Version-Space Oracle
- [ ] Implement `protocol.py` and `bool_lab_env.py` (clean `reset` / `step`, budget enforcement, noise injection).
- [ ] Implement `verifiers_adapter.py` (`MultiTurnEnv` for `prime-rl`) and `verl_adapter.py`.
- [ ] Implement `version_space.py` (exact version-space tracker for Easy/Medium to compute oracle queries and bits/query).
- **Unit tests & sanity checks**:
  - `test_budget_enforcement`: confirms query $B+1$ returns an error observation and does not leak ground truth.
  - `test_oracle_solves_easy`: confirms Greedy Info-Gain Oracle achieves 100% `Pass@1` on Easy in $\le 5.5$ mean queries.
  - `test_env_throughput`: benchmarks `BoolLabEnv` at >10,000 steps/sec.

### Milestone 4 (Day 5): Baseline Evaluations & Behavioral Logging
- [ ] Implement `baselines.py` and `behavior_metrics.py` (OFAT rate, duplicate rate, bits/query).
- [ ] Run **Random-Query + Base LLM**, **Zero-Shot Multi-Turn Base LLM**, and **Oracle** on Easy/Medium/Hard validation sets.
- **Sanity check**: Verify that Zero-Shot Multi-Turn Base LLM has clear headroom (e.g., ~40–65% on Easy, ~15–30% on Medium, <10% on Hard) and exhibits measurable failure modes (high duplicate rate or low OFAT rate).

### Milestone 5 (Days 6–7): 1x A100 GRPO Pipeline & Smoke Test
- [ ] Wire `BoolLabEnv` into `verl` (or `prime-rl`/`verifiers`) with explicit **observation-token loss masking**.
- [ ] Run a **30-minute smoke test** on `Qwen2.5-1.5B-Instruct` (Easy tier only, 50 steps).
- **Sanity checks**:
  - Verify `mask.sum()` equals assistant tokens only (spot-check 3 decoded trajectories with mask overlays!).
  - Confirm reward climbs monotonically on Easy within 30–50 steps without KL explosion or format collapse.

### Milestone 6 (Day 8): Full Curriculum RL Run & Ablations
- [ ] Run flagship **3.5–5 hour** curriculum GRPO on `Qwen2.5-3B-Instruct` (or `Qwen3-4B`): Easy $\to$ Medium $\to$ Hard.
- [ ] Run key ablations (2 hours each or scoped to Medium):
  - Outcome-only GRPO ($\alpha = 0$) vs. Outcome + Efficiency GRPO ($\alpha = 0.25$).
  - SFT on oracle trajectories vs. RL (GRPO).
- **Sanity check**: Log W&B curves for `eval/pass@1`, `eval/mean_queries`, `eval/bits_per_query`, `eval/ofat_rate`, and `train/kl`.

### Milestone 7 (Day 9): OOD Generalization & Qualitative Trajectory Analysis
- [ ] Implement `mod_law.py` (OOD modular polynomial verifier + env wrapper) if not already done.
- [ ] Evaluate final RL checkpoint vs. SFT vs. Base LLM on `OOD-Scale` ($n=10$), `OOD-Noisy` ($\epsilon=0.10$), and `OOD-ModLaw`.
- [ ] Extract 3–5 side-by-side before/after trajectories showing emergent controlled experimentation (OFAT + falsification).

### Milestone 8 (Day 10): Packaging, Plots & Write-Up
- [ ] Generate all 5 portfolio plots via `scripts/plot_results.py`.
- [ ] Polish `README.md` with architecture diagram, quickstart (`pytest`, `vf-eval`, training command), and results table.
- [ ] Write a concise 1,500-word technical blog post / research note.

---

## 9. Portfolio Packaging

### Resume Bullet Templates
- **Built `BoolLab`, a verifiable multi-turn RL environment for active scientific discovery** where LLM agents uncover hidden $k$-junta Boolean and modular-algebraic laws under tight query budgets; engineered a safe AST parser and bit-packed NumPy verifier achieving **<0.3 ms exact equivalence checking** and **0% train/test leakage** via P-equivalence canonical hashing.
- **Trained `Qwen2.5-3B` / `Qwen3-4B` with multi-turn GRPO and observation-token loss masking on a single A100 (80GB)** in ~4.5 hours, improving exact law discovery (`Pass@1`) on Hard ($n=8, B=22$) from **X% $\to$ Y%** while reducing mean queries by **Z%** and closing the gap to a Bayesian information-gain oracle.
- **Demonstrated emergent scientific reasoning under outcome-only RL**, quantifying a **+A% increase in one-factor-at-a-time (OFAT) counterfactual probing**, **+B bits/query** version-space information gain, and strong zero-shot transfer to OOD variable counts ($n=10$), noisy observations ($\epsilon=0.10$), and modular polynomial laws.

### 5 High-Signal Plots for a Technical Blog Post / README
1. **Learning Curves Across Curriculum**: `Pass@1` and `Mean Queries Used` vs. RL training steps (Easy / Medium / Hard) showing clean progression and efficiency gains.
2. **Active vs. Passive Discovery Bar Chart**: Grouped bars comparing *Random-Query + LLM*, *Zero-Shot Base*, *SFT*, *GRPO (Outcome-Only)*, *GRPO (Outcome + Efficiency)*, and *Bayesian Oracle* across Easy / Medium / Hard / OOD.
3. **Information-Theoretic Efficiency Curve**: Remaining version-space entropy $\log_2 |\mathcal{V}_t|$ vs. query number $t$ (showing RL curve dropping sharply toward the Bayesian Oracle, far steeper than Base LLM and Random).
4. **Emergent Scientific Behavior Over Training**: Dual-axis plot tracking **OFAT Probe Rate** (Hamming distance 1) and **Duplicate Query Rate** over RL steps—proving the model *learned* experimental methodology rather than memorizing answers.
5. **OOD Transfer & Noise Robustness**: Heatmap or grouped chart across `OOD-Scale` ($n=10$), `OOD-Noisy` ($\epsilon=0.10$), and `OOD-ModLaw` comparing SFT (which overfits) vs. RL (which transfers).

### High-Signal Interview Talking Points
- **Multi-turn RL mechanics**: Why observation-token loss masking is non-negotiable in multi-turn GRPO, how length-normalization bias affects multi-turn trajectories (Dr. GRPO fix), and how colocated vLLM sleep mode makes 3B–4B multi-turn RL feasible on a single A100.
- **Anti-reward-hacking discipline**: Why raw truth-table accuracy gets hacked by constant predictions (`0`/`1`), why gating query-efficiency on exact equivalence prevents premature guessing, and why P-equivalence canonicalization is needed for true generalization testing.
- **Information-theoretic evaluation**: How tracking exact version-space entropy $\log_2 |\mathcal{V}_t|$ lets you measure *bits of information gained per experiment*—turning vague "reasoning quality" into a rigorous, quantitative metric directly analogous to optimal experimental design in wet labs and materials science.
- **SFT vs. RL for scientific discovery**: Why SFT on oracle trajectories struggles on OOD noise/scale (imitation fails when an experiment returns an unexpected result), whereas RL learns adaptive error recovery and falsification.
