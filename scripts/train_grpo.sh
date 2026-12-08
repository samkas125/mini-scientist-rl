#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python)"
else
  echo "[ERROR] No Python interpreter found on PATH or in .venv/bin/python." >&2
  exit 1
fi

BACKEND="verl"
MODE="flagship"
CONFIG_PATH="configs/grpo_qwen3b_a100.yaml"
DRY_RUN=false

usage() {
  cat <<'EOF'
Usage: scripts/train_grpo.sh [OPTIONS]

Launch BoolLab multi-turn RL (Dr. GRPO) or SFT ablation training.

Options:
  --backend <verl|prime-rl>                       RL backend (default: verl)
  --mode <smoke|flagship|ablation_no_eff|ablation_sft>
                                                  Training mode (default: flagship)
  --config <PATH>                                 YAML config path (default: configs/grpo_qwen3b_a100.yaml)
  --dry-run                                       Verify environment/datasets and print resolved command without GPU training
  -h, --help                                      Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend)
      [[ $# -ge 2 ]] || { echo "[ERROR] --backend requires an argument." >&2; exit 2; }
      BACKEND="$2"
      shift 2
      ;;
    --mode)
      [[ $# -ge 2 ]] || { echo "[ERROR] --mode requires an argument." >&2; exit 2; }
      MODE="$2"
      shift 2
      ;;
    --config)
      [[ $# -ge 2 ]] || { echo "[ERROR] --config requires an argument." >&2; exit 2; }
      CONFIG_PATH="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${BACKEND}" in
  verl|prime-rl) ;;
  *)
    echo "[ERROR] Invalid --backend '${BACKEND}'. Must be 'verl' or 'prime-rl'." >&2
    exit 2
    ;;
esac

case "${MODE}" in
  smoke|flagship|ablation_no_eff|ablation_sft) ;;
  *)
    echo "[ERROR] Invalid --mode '${MODE}'. Must be one of: smoke, flagship, ablation_no_eff, ablation_sft." >&2
    exit 2
    ;;
esac

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "[ERROR] Config file not found: ${CONFIG_PATH}" >&2
  exit 1
fi

# Parse YAML configuration via Python (yaml.safe_load) into shell-safe assignments.
PARSED_ENV="$("${PYTHON_BIN}" - "${CONFIG_PATH}" "${MODE}" <<'PY'
import shlex
import sys
import yaml

config_path, mode = sys.argv[1], sys.argv[2]
with open(config_path, "r", encoding="utf-8") as fh:
    cfg = yaml.safe_load(fh)

model = cfg.get("model", {})
lora = model.get("lora", {})
algo = cfg.get("algorithm", {})
rollout = cfg.get("rollout", {})
reward = cfg.get("reward", {})
smoke = cfg.get("smoke_override", {})

exp_name = str(cfg.get("experiment_name", "boollab-grpo"))
seed = int(cfg.get("seed", 42))
model_name = str(model.get("name", "Qwen/Qwen2.5-3B-Instruct"))
dtype = str(model.get("dtype", "bfloat16"))

lora_enabled = bool(lora.get("enabled", True))
lora_r = int(lora.get("r", 32))
lora_alpha = int(lora.get("alpha", 64))
lora_targets = str(lora.get("target_modules", "all-linear"))
lora_dropout = float(lora.get("dropout", 0.0))

variant = str(algo.get("variant", "dr_grpo"))
loss_agg = str(algo.get("loss_aggregation", "token_mean"))
obs_loss_mask = bool(algo.get("observation_loss_masking", True))
group_size = int(algo.get("group_size", 8))
prompts_per_step = int(algo.get("prompts_per_step", 16))
grad_accum = int(algo.get("grad_accum_steps", 4))
lr = float(algo.get("learning_rate", 1.0e-5))
lr_scheduler = str(algo.get("lr_scheduler", "cosine"))
warmup_ratio = float(algo.get("warmup_ratio", 0.05))
kl_coef = float(algo.get("kl_coef", 0.01))
kl_coef_hard = float(algo.get("kl_coef_hard", 0.005))
clip_eps = float(algo.get("clip_eps", 0.2))
total_steps = int(algo.get("total_steps", 400))

rollout_engine = str(rollout.get("engine", "vllm"))
sleep_mode = bool(rollout.get("colocated_sleep_mode", True))
gpu_mem_util = float(rollout.get("gpu_memory_utilization", 0.45))
temp_train = float(rollout.get("temperature_train", 1.0))
temp_eval = float(rollout.get("temperature_eval", 0.0))
max_ctx_easy_med = int(rollout.get("max_context_length_easy_med", 4096))
max_ctx_hard = int(rollout.get("max_context_length_hard", 6144))
max_batch_queries = int(rollout.get("max_batch_queries", 1))

alpha_eff = float(reward.get("alpha_eff", 0.25))
enable_partial_credit = bool(reward.get("enable_partial_credit", False))

curriculum_config = str(cfg.get("curriculum_config", "configs/curriculum.yaml"))
data_dir = str(cfg.get("data_dir", "data/full"))
output_dir = str(cfg.get("output_dir", "outputs/grpo_qwen3b_a100"))
dataset_preset = "full"
max_ctx = max_ctx_hard
tiers_csv = "easy,medium,hard"

if mode == "smoke":
    exp_name = f"{exp_name}-smoke"
    model_name = str(smoke.get("model_name", "Qwen/Qwen2.5-1.5B-Instruct"))
    total_steps = int(smoke.get("total_steps", 50))
    prompts_per_step = int(smoke.get("prompts_per_step", 8))
    group_size = int(smoke.get("group_size", 4))
    output_dir = str(smoke.get("output_dir", "outputs/grpo_smoke_1_5b"))
    data_dir = "data/smoke"
    dataset_preset = "smoke"
    max_ctx = max_ctx_easy_med
    tiers_csv = ",".join(str(t) for t in smoke.get("tiers", ["easy"]))
elif mode == "ablation_no_eff":
    exp_name = f"{exp_name}-no-eff"
    alpha_eff = 0.0
    output_dir = f"{output_dir}_no_eff"
elif mode == "ablation_sft":
    exp_name = f"{exp_name}-sft"
    output_dir = f"{output_dir}_sft"

values = {
    "EXP_NAME": exp_name,
    "SEED": str(seed),
    "MODEL_NAME": model_name,
    "DTYPE": dtype,
    "LORA_ENABLED": "true" if lora_enabled else "false",
    "LORA_R": str(lora_r),
    "LORA_ALPHA": str(lora_alpha),
    "LORA_TARGETS": lora_targets,
    "LORA_DROPOUT": str(lora_dropout),
    "VARIANT": variant,
    "LOSS_AGG": loss_agg,
    "OBS_LOSS_MASK": "true" if obs_loss_mask else "false",
    "GROUP_SIZE": str(group_size),
    "PROMPTS_PER_STEP": str(prompts_per_step),
    "ROLLOUTS_PER_STEP": str(prompts_per_step * group_size),
    "GRAD_ACCUM": str(grad_accum),
    "LR": str(lr),
    "LR_SCHEDULER": lr_scheduler,
    "WARMUP_RATIO": str(warmup_ratio),
    "KL_COEF": str(kl_coef),
    "KL_COEF_HARD": str(kl_coef_hard),
    "CLIP_EPS": str(clip_eps),
    "TOTAL_STEPS": str(total_steps),
    "ROLLOUT_ENGINE": rollout_engine,
    "SLEEP_MODE": "true" if sleep_mode else "false",
    "GPU_MEM_UTIL": str(gpu_mem_util),
    "TEMP_TRAIN": str(temp_train),
    "TEMP_EVAL": str(temp_eval),
    "MAX_CTX": str(max_ctx),
    "MAX_BATCH_QUERIES": str(max_batch_queries),
    "ALPHA_EFF": str(alpha_eff),
    "ENABLE_PARTIAL_CREDIT": "true" if enable_partial_credit else "false",
    "CURRICULUM_CONFIG": curriculum_config,
    "DATA_DIR": data_dir,
    "DATASET_PRESET": dataset_preset,
    "OUTPUT_DIR": output_dir,
    "TIERS_CSV": tiers_csv,
}
for k, v in values.items():
    print(f"{k}={shlex.quote(v)}")
PY
)"
eval "${PARSED_ENV}"

echo "=== BoolLab Training Launcher ==="
echo "Backend        : ${BACKEND}"
echo "Mode           : ${MODE}"
echo "Config         : ${CONFIG_PATH}"
echo "Experiment     : ${EXP_NAME}"
echo "Model          : ${MODEL_NAME} (${DTYPE}, lora=${LORA_ENABLED}, r=${LORA_R}, alpha=${LORA_ALPHA})"
echo "Algorithm      : ${VARIANT} (loss_agg=${LOSS_AGG}, obs_loss_mask=${OBS_LOSS_MASK}, alpha_eff=${ALPHA_EFF})"
echo "Batching       : prompts=${PROMPTS_PER_STEP} x group=${GROUP_SIZE} = ${ROLLOUTS_PER_STEP} rollouts/step, steps=${TOTAL_STEPS}"
echo "Data / Output  : data=${DATA_DIR} -> output=${OUTPUT_DIR}"
echo "Dry-run        : ${DRY_RUN}"
echo ""

# 1. Pre-flight check: dataset presence
TRAIN_PARQUET="${DATA_DIR}/train.parquet"
VAL_PARQUET="${DATA_DIR}/val.parquet"
if [[ -f "${TRAIN_PARQUET}" && -f "${VAL_PARQUET}" ]]; then
  echo "[OK] Dataset verified: ${TRAIN_PARQUET}, ${VAL_PARQUET}"
else
  BUILD_CMD=("${PYTHON_BIN}" -m mini_scientist.data.build_datasets --output-dir "${DATA_DIR}" --preset "${DATASET_PRESET}")
  if [[ "${DRY_RUN}" == "true" ]]; then
    echo "[WARN] Dataset not found at '${DATA_DIR}'. Build it before training with:"
    echo "       $(printf '%q ' "${BUILD_CMD[@]}")"
  else
    echo "[INFO] Dataset missing at '${DATA_DIR}'; building preset '${DATASET_PRESET}'..."
    "${BUILD_CMD[@]}"
    echo "[OK] Dataset built at ${DATA_DIR}"
  fi
fi

# 2. Pre-flight check: CUDA / GPU availability
HAS_CUDA=false
if command -v nvidia-smi >/dev/null 2>&1; then
  if GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"; then
    HAS_CUDA=true
    echo "[OK] CUDA GPU detected: ${GPU_INFO}"
  fi
fi

if [[ "${HAS_CUDA}" == "false" ]]; then
  if [[ "${DRY_RUN}" == "true" ]]; then
    echo "[INFO] No CUDA GPU detected (nvidia-smi unavailable); continuing in --dry-run mode."
  else
    echo "[ERROR] CUDA GPU not detected via nvidia-smi. Run with --dry-run on CPU/macOS hosts." >&2
    exit 1
  fi
fi

# 3. Pre-flight check: backend RL package availability
if [[ "${BACKEND}" == "verl" ]]; then
  PKG_NAME="verl"
  INSTALL_HINT='pip install -e ".[verl]"'
else
  PKG_NAME="verifiers"
  INSTALL_HINT='pip install -e ".[verifiers]"'
fi

if "${PYTHON_BIN}" -c "import ${PKG_NAME}" >/dev/null 2>&1; then
  echo "[OK] Python package '${PKG_NAME}' is importable."
else
  if [[ "${DRY_RUN}" == "true" ]]; then
    echo "[WARN] Python package '${PKG_NAME}' is not installed (continuing in --dry-run mode)."
    echo "       Install on your GPU node with: ${INSTALL_HINT}"
  else
    echo "[ERROR] Required package '${PKG_NAME}' is not installed. Install with: ${INSTALL_HINT}" >&2
    exit 1
  fi
fi

# 4. SFT trajectory preparation for ablation_sft
SFT_JSONL="${OUTPUT_DIR}/sft_trajectories.jsonl"
if [[ "${MODE}" == "ablation_sft" ]]; then
  SFT_PREP_CODE=$(
    cat <<PY
import pyarrow.parquet as pq
from mini_scientist.eval.baselines import generate_sft_trajectories
rows = pq.read_table("${TRAIN_PARQUET}").to_pylist()
count = generate_sft_trajectories(rows, "${SFT_JSONL}", max_samples=1000, seed=${SEED})
print(f"[OK] Wrote {count} SFT trajectories to ${SFT_JSONL}")
PY
  )
  if [[ "${DRY_RUN}" == "true" ]]; then
    echo ""
    echo "[DRY-RUN] SFT trajectory preparation step:"
    echo "  ${PYTHON_BIN} -c 'import pyarrow.parquet as pq; from mini_scientist.eval.baselines import generate_sft_trajectories; rows = pq.read_table(\"${TRAIN_PARQUET}\").to_pylist(); generate_sft_trajectories(rows, \"${SFT_JSONL}\", max_samples=1000, seed=${SEED})'"
  else
    mkdir -p "${OUTPUT_DIR}"
    echo "[INFO] Generating SFT trajectories from ${TRAIN_PARQUET}..."
    "${PYTHON_BIN}" -c "${SFT_PREP_CODE}"
  fi
fi

# 5. Construct resolved launch command
declare -a LAUNCH_CMD=()
VERL_LOSS_AGG="${LOSS_AGG//_/-}"
VERL_NORM_ADV="True"
if [[ "${VARIANT}" == "dr_grpo" ]]; then
  VERL_NORM_ADV="False"
fi

if [[ "${BACKEND}" == "verl" ]]; then
  if [[ "${MODE}" == "ablation_sft" ]]; then
    LAUNCH_CMD=(
      "${PYTHON_BIN}" -m verl.trainer.fsdp_sft_trainer
      "data.train_files=${SFT_JSONL}"
      "data.val_files=${VAL_PARQUET}"
      "data.max_length=${MAX_CTX}"
      "data.train_batch_size=${PROMPTS_PER_STEP}"
      "model.partial_pretrain=${MODEL_NAME}"
      "model.lora_rank=${LORA_R}"
      "model.lora_alpha=${LORA_ALPHA}"
      "model.target_modules=${LORA_TARGETS}"
      "optim.lr=${LR}"
      "trainer.project_name=mini-scientist-rl"
      "trainer.experiment_name=${EXP_NAME}"
      "trainer.default_local_dir=${OUTPUT_DIR}"
      "trainer.total_epochs=3"
    )
  else
    LAUNCH_CMD=(
      "${PYTHON_BIN}" -m verl.trainer.main_ppo
      "algorithm.adv_estimator=grpo"
      "algorithm.norm_adv_by_std_in_grpo=${VERL_NORM_ADV}"
      "data.train_files=${TRAIN_PARQUET}"
      "data.val_files=${VAL_PARQUET}"
      "data.train_batch_size=${PROMPTS_PER_STEP}"
      "data.max_prompt_length=1024"
      "data.max_response_length=${MAX_CTX}"
      "actor_rollout_ref.model.path=${MODEL_NAME}"
      "actor_rollout_ref.model.lora_rank=${LORA_R}"
      "actor_rollout_ref.model.lora_alpha=${LORA_ALPHA}"
      "actor_rollout_ref.model.target_modules=${LORA_TARGETS}"
      "actor_rollout_ref.model.use_remove_padding=True"
      "actor_rollout_ref.actor.optim.lr=${LR}"
      "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=${WARMUP_RATIO}"
      "actor_rollout_ref.actor.loss_agg_mode=${VERL_LOSS_AGG}"
      "actor_rollout_ref.actor.clip_ratio=${CLIP_EPS}"
      "actor_rollout_ref.actor.use_kl_loss=True"
      "actor_rollout_ref.actor.kl_loss_coef=${KL_COEF}"
      "actor_rollout_ref.rollout.name=${ROLLOUT_ENGINE}"
      "actor_rollout_ref.rollout.enable_sleep_mode=${SLEEP_MODE}"
      "actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL}"
      "actor_rollout_ref.rollout.temperature=${TEMP_TRAIN}"
      "actor_rollout_ref.rollout.val_kwargs.temperature=${TEMP_EVAL}"
      "actor_rollout_ref.rollout.n=${GROUP_SIZE}"
      "actor_rollout_ref.rollout.multi_turn.enable=True"
      "actor_rollout_ref.rollout.multi_turn.use_observation_loss_mask=${OBS_LOSS_MASK}"
      "+actor_rollout_ref.rollout.multi_turn.max_batch_queries=${MAX_BATCH_QUERIES}"
      "+actor_rollout_ref.rollout.multi_turn.tool_adapter=mini_scientist.env.adapters.verl_adapter"
      "custom_reward_function.path=${REPO_ROOT}/src/mini_scientist/env/adapters/verl_adapter.py"
      "custom_reward_function.name=compute_score"
      "+reward_model.reward_kwargs.alpha_eff=${ALPHA_EFF}"
      "+reward_model.reward_kwargs.enable_partial_credit=${ENABLE_PARTIAL_CREDIT}"
      "+curriculum.config_path=${CURRICULUM_CONFIG}"
      "+curriculum.tiers=${TIERS_CSV}"
      "trainer.project_name=mini-scientist-rl"
      "trainer.experiment_name=${EXP_NAME}"
      "trainer.default_local_dir=${OUTPUT_DIR}"
      "trainer.total_training_steps=${TOTAL_STEPS}"
      "trainer.n_gpus_per_node=1"
      "trainer.nnodes=1"
      "trainer.seed=${SEED}"
    )
  fi
else
  # prime-rl / verifiers backend
  ENV_ENTRY="mini_scientist.env.adapters.verifiers_adapter:load_environment"
  ENV_ARGS="{\"data_path\": \"${TRAIN_PARQUET}\", \"max_batch\": ${MAX_BATCH_QUERIES}, \"alpha_eff\": ${ALPHA_EFF}}"
  if [[ "${MODE}" == "ablation_sft" ]]; then
    LAUNCH_CMD=(
      "${PYTHON_BIN}" -m verifiers.scripts.sft
      --model "${MODEL_NAME}"
      --dataset "${SFT_JSONL}"
      --output-dir "${OUTPUT_DIR}"
      --learning-rate "${LR}"
      --lora-r "${LORA_R}"
      --lora-alpha "${LORA_ALPHA}"
      --seed "${SEED}"
    )
  else
    PRIME_BIN="vf-rl"
    if ! command -v "${PRIME_BIN}" >/dev/null 2>&1; then
      if command -v prime-rl >/dev/null 2>&1; then
        PRIME_BIN="prime-rl"
      fi
    fi
    LAUNCH_CMD=(
      "${PRIME_BIN}"
      --env "${ENV_ENTRY}"
      --env-args "${ENV_ARGS}"
      --model "${MODEL_NAME}"
      --output-dir "${OUTPUT_DIR}"
      --learning-rate "${LR}"
      --num-generations "${GROUP_SIZE}"
      --batch-size "${PROMPTS_PER_STEP}"
      --max-steps "${TOTAL_STEPS}"
      --temperature "${TEMP_TRAIN}"
      --kl-coef "${KL_COEF}"
      --lora-r "${LORA_R}"
      --lora-alpha "${LORA_ALPHA}"
      --seed "${SEED}"
    )
  fi
fi

echo ""
echo "Resolved launch command:"
printf '  '
printf '%q ' "${LAUNCH_CMD[@]}"
echo ""

if [[ "${DRY_RUN}" == "true" ]]; then
  echo ""
  echo "[DRY-RUN] Pre-flight checks finished. No GPU training was started."
  exit 0
fi

mkdir -p "${OUTPUT_DIR}"
exec "${LAUNCH_CMD[@]}"
