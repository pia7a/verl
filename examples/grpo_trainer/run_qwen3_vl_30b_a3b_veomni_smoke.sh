#!/usr/bin/env bash
# Smoke test: GRPO | Qwen3-VL-30B-A3B reduced model | VeOmni actor backend | vLLM rollout
set -xeuo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
cd "${REPO_ROOT}"

COMPAT_DIR="${SCRIPT_DIR}/compat"
export PYTHONPATH="${COMPAT_DIR}:${PYTHONPATH:-}"
export VERL_HIDE_OPTIONAL_EP_PACKAGES=${VERL_HIDE_OPTIONAL_EP_PACKAGES:-pplx_kernels,deep_ep,mori}

MODEL_PATH=${MODEL_PATH:-/model/Qwen3-VL-30B-A3B-Instruct-layer16}
SHAREGPT4V_ROOT=${SHAREGPT4V_ROOT:-/share/datasets/ShareGPT4V}
RUN_ROOT=${RUN_ROOT:-"${REPO_ROOT}/smoke_runs/qwen3vl_a3b_veomni_$(date +%Y%m%d_%H%M%S)"}
SMOKE_DATA_DIR=${SMOKE_DATA_DIR:-"${RUN_ROOT}/data"}
SMOKE_NUM_SAMPLES=${SMOKE_NUM_SAMPLES:-32}
SMOKE_TRAIN_SAMPLES=${SMOKE_TRAIN_SAMPLES:-24}

# Keep MoE profile outputs with VeOmni so the same plotting scripts can be
# reused by verl GRPO runs and standalone VeOmni pretraining runs.  Inputs are
# Raw monitor/timing JSONL files; outputs are written under
# profile/runs/<kind>/<run> in this verl repository, matching GPU layout.
VEOMNI_PROFILE_ROOT=${VEOMNI_PROFILE_ROOT:-"${REPO_ROOT}/profile"}
PROFILE_KIND=${PROFILE_KIND:-rl}
PROFILE_RUN_NAME=${PROFILE_RUN_NAME:-"$(basename "${RUN_ROOT}")"}
VERL_MOE_PROFILE_DIR=${VERL_MOE_PROFILE_DIR:-"${VEOMNI_PROFILE_ROOT}/runs/${PROFILE_KIND}/${PROFILE_RUN_NAME}"}
VERL_MOE_MONITOR_DIR=${VERL_MOE_MONITOR_DIR:-"${VERL_MOE_PROFILE_DIR}/moe_monitor"}
MOE_TIMING_ENABLE=${MOE_TIMING_ENABLE:-0}
if [[ "${MOE_TIMING_ENABLE}" == "1" ]]; then
    VERL_MOE_TIMING_DIR=${VERL_MOE_TIMING_DIR:-"${VERL_MOE_PROFILE_DIR}/moe_timing"}
    VERL_MOE_TIMING_NUM_LAYERS=${VERL_MOE_TIMING_NUM_LAYERS:-16}
fi
VEOMNI_FULL_PROFILE_ENABLE=${VEOMNI_FULL_PROFILE_ENABLE:-0}
VEOMNI_FULL_PROFILE_DIR=${VEOMNI_FULL_PROFILE_DIR:-"${VERL_MOE_PROFILE_DIR}/full_timing"}
VEOMNI_FULL_PROFILE_START_STEP=${VEOMNI_FULL_PROFILE_START_STEP:-2}
VEOMNI_FULL_PROFILE_EVERY_N=${VEOMNI_FULL_PROFILE_EVERY_N:-1}
VEOMNI_FULL_PROFILE_RANKS=${VEOMNI_FULL_PROFILE_RANKS:-all}
VEOMNI_FULL_PROFILE_WITH_BACKWARD=${VEOMNI_FULL_PROFILE_WITH_BACKWARD:-1}
VEOMNI_FULL_PROFILE_RUN_KIND=${VEOMNI_FULL_PROFILE_RUN_KIND:-rl}
VEOMNI_TORCH_PROFILE_ENABLE=${VEOMNI_TORCH_PROFILE_ENABLE:-0}
VEOMNI_TORCH_PROFILE_DIR=${VEOMNI_TORCH_PROFILE_DIR:-"${VERL_MOE_PROFILE_DIR}/torch_profiler"}
VEOMNI_TORCH_PROFILE_START_STEP=${VEOMNI_TORCH_PROFILE_START_STEP:-2}
VEOMNI_TORCH_PROFILE_END_STEP=${VEOMNI_TORCH_PROFILE_END_STEP:-6}
VEOMNI_TORCH_PROFILE_RANKS=${VEOMNI_TORCH_PROFILE_RANKS:-all}
VEOMNI_TORCH_PROFILE_EXPORT_RANKS=${VEOMNI_TORCH_PROFILE_EXPORT_RANKS:-0}
VEOMNI_TORCH_PROFILE_RECORD_SHAPES=${VEOMNI_TORCH_PROFILE_RECORD_SHAPES:-0}
VEOMNI_TORCH_PROFILE_PROFILE_MEMORY=${VEOMNI_TORCH_PROFILE_PROFILE_MEMORY:-0}
VEOMNI_TORCH_PROFILE_WITH_STACK=${VEOMNI_TORCH_PROFILE_WITH_STACK:-0}
VEOMNI_TORCH_PROFILE_WITH_MODULES=${VEOMNI_TORCH_PROFILE_WITH_MODULES:-0}
VEOMNI_TORCH_PROFILE_ACTIVITIES=${VEOMNI_TORCH_PROFILE_ACTIVITIES:-cpu,cuda}
VEOMNI_MOE_VALIDATOR_ENABLE=${VEOMNI_MOE_VALIDATOR_ENABLE:-0}
VEOMNI_MOE_VALIDATOR_DIR=${VEOMNI_MOE_VALIDATOR_DIR:-"${VERL_MOE_PROFILE_DIR}/moe_validator"}

mkdir -p "${RUN_ROOT}" "${SMOKE_DATA_DIR}" "${VERL_MOE_PROFILE_DIR}" "${VERL_MOE_MONITOR_DIR}"
if [[ "${MOE_TIMING_ENABLE}" == "1" ]]; then
    mkdir -p "${VERL_MOE_TIMING_DIR}"
    export VERL_MOE_TIMING_DIR VERL_MOE_TIMING_NUM_LAYERS
fi
if [[ "${VEOMNI_FULL_PROFILE_ENABLE}" == "1" || "${VEOMNI_FULL_PROFILE_ENABLE}" == "true" ]]; then
    mkdir -p "${VEOMNI_FULL_PROFILE_DIR}"
fi
if [[ "${VEOMNI_TORCH_PROFILE_ENABLE}" == "1" || "${VEOMNI_TORCH_PROFILE_ENABLE}" == "true" ]]; then
    mkdir -p "${VEOMNI_TORCH_PROFILE_DIR}"
fi
if [[ "${VEOMNI_MOE_VALIDATOR_ENABLE}" == "1" || "${VEOMNI_MOE_VALIDATOR_ENABLE}" == "true" ]]; then
    mkdir -p "${VEOMNI_MOE_VALIDATOR_DIR}"
fi
export MODEL_PATH SHAREGPT4V_ROOT RUN_ROOT SMOKE_DATA_DIR SMOKE_NUM_SAMPLES SMOKE_TRAIN_SAMPLES
export VEOMNI_PROFILE_ROOT PROFILE_KIND PROFILE_RUN_NAME VERL_MOE_PROFILE_DIR VERL_MOE_MONITOR_DIR
export VEOMNI_FULL_PROFILE_ENABLE VEOMNI_FULL_PROFILE_DIR VEOMNI_FULL_PROFILE_START_STEP
export VEOMNI_FULL_PROFILE_EVERY_N VEOMNI_FULL_PROFILE_RANKS VEOMNI_FULL_PROFILE_WITH_BACKWARD VEOMNI_FULL_PROFILE_RUN_KIND
export VEOMNI_TORCH_PROFILE_ENABLE VEOMNI_TORCH_PROFILE_DIR VEOMNI_TORCH_PROFILE_START_STEP VEOMNI_TORCH_PROFILE_END_STEP
export VEOMNI_TORCH_PROFILE_RANKS VEOMNI_TORCH_PROFILE_EXPORT_RANKS VEOMNI_TORCH_PROFILE_RECORD_SHAPES VEOMNI_TORCH_PROFILE_PROFILE_MEMORY
export VEOMNI_TORCH_PROFILE_WITH_STACK VEOMNI_TORCH_PROFILE_WITH_MODULES VEOMNI_TORCH_PROFILE_ACTIVITIES
export VEOMNI_MOE_VALIDATOR_ENABLE VEOMNI_MOE_VALIDATOR_DIR

python3 - <<'PY'
import json
import os
from pathlib import Path

from datasets import Dataset

root = Path(os.environ["SHAREGPT4V_ROOT"])
out_dir = Path(os.environ["SMOKE_DATA_DIR"])
num_samples = int(os.environ.get("SMOKE_NUM_SAMPLES", "32"))
train_samples = int(os.environ.get("SMOKE_TRAIN_SAMPLES", "24"))

json_path = root / "sharegpt4v_instruct_gpt4-vision_cap100k_coco_abs.json"
if not json_path.exists():
    json_path = root / "sharegpt4v_instruct_gpt4-vision_cap100k.json"

with json_path.open(encoding="utf-8") as f:
    raw = json.load(f)

rows = []
for item in raw:
    conv = item.get("conversations") or []
    images = item.get("images") or item.get("image") or []
    if isinstance(images, str):
        images = [images]
    if not conv or not images:
        continue

    human = next((turn.get("value", "") for turn in conv if turn.get("from") == "human"), "")
    answer = next((turn.get("value", "") for turn in conv if turn.get("from") == "gpt"), "")
    if not human:
        continue
    if "<image>" not in human:
        human = "<image>\n" + human

    fixed_images = []
    missing = False
    for image_path in images[:1]:
        image_path = str(image_path)
        if image_path.startswith("/workspace/dataset/ShareGPT4V/"):
            image_path = image_path.replace("/workspace/dataset/ShareGPT4V", str(root), 1)
        elif not image_path.startswith("/"):
            image_path = str(root / image_path)
        if not Path(image_path).exists():
            missing = True
            break
        fixed_images.append({"image": image_path})
    if missing or not fixed_images:
        continue

    idx = len(rows)
    rows.append(
        {
            "data_source": "sharegpt4v_smoke",
            "prompt": [{"role": "user", "content": human}],
            "images": fixed_images,
            "ability": "vision_caption",
            "reward_model": {"style": "rule", "ground_truth": answer},
            "extra_info": {"split": "smoke", "index": idx, "source_id": item.get("id", str(idx))},
        }
    )
    if len(rows) >= num_samples:
        break

if len(rows) < 8:
    raise RuntimeError(f"Need at least 8 usable ShareGPT4V samples, got {len(rows)} from {json_path}")

train_count = max(8, min(train_samples, len(rows)))
train_rows = rows[:train_count]
test_rows = rows[: min(8, len(rows))]

Dataset.from_list(train_rows).to_parquet(str(out_dir / "train.parquet"))
Dataset.from_list(test_rows).to_parquet(str(out_dir / "test.parquet"))

reward_path = out_dir / "sharegpt4v_smoke_reward.py"
reward_path.write_text(
    """
def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    text = solution_str or ""
    score = min(len(text.strip()) / 256.0, 1.0)
    return {"score": float(score), "length_reward": float(score)}
""".lstrip(),
    encoding="utf-8",
)

print(f"Wrote {len(train_rows)} train rows and {len(test_rows)} val rows to {out_dir}")
print(f"Wrote reward function to {reward_path}")
PY

TRAIN_FILE="${SMOKE_DATA_DIR}/train.parquet"
TEST_FILE="${SMOKE_DATA_DIR}/test.parquet"
DEFAULT_REWARD_FN="${SMOKE_DATA_DIR}/sharegpt4v_smoke_reward.py"
REWARD_FN=${SMOKE_REWARD_FN:-"${DEFAULT_REWARD_FN}"}

PROJECT_NAME=${PROJECT_NAME:-verl_grpo_sharegpt4v_smoke}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3vl_a3b_layer16_veomni_smoke}

MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-64}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-8}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}
PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}
ROLLOUT_N=${ROLLOUT_N:-2}
ROLLOUT_TP=${ROLLOUT_TP:-1}
ROLLOUT_DP=${ROLLOUT_DP:-1}
ROLLOUT_EP=${ROLLOUT_EP:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.85}
ROLLOUT_MAX_MODEL_LEN=${ROLLOUT_MAX_MODEL_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}
ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-8192}
ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-16}
FSDP_SIZE=${FSDP_SIZE:-8}
EP_SIZE=${EP_SIZE:-8}
USP_SIZE=${USP_SIZE:-1}
MOE_IMPL=${MOE_IMPL:-fused_triton}
MOE_MONITOR_INTERVAL=${MOE_MONITOR_INTERVAL:-1}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-1}

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.train_batch_size=${TRAIN_BATCH_SIZE}
    data.max_prompt_length=${MAX_PROMPT_LENGTH}
    data.max_response_length=${MAX_RESPONSE_LENGTH}
    data.filter_overlong_prompts=True
    data.shuffle=False
    data.truncation='error'
    data.image_key=images
)

MODEL=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    +actor_rollout_ref.model.override_config.max_position_embeddings=32768
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU}
    actor_rollout_ref.actor.veomni.param_offload=True
    actor_rollout_ref.actor.veomni.optimizer_offload=True
    actor_rollout_ref.actor.veomni.enable_full_shard=True
    actor_rollout_ref.actor.veomni.fsdp_size=${FSDP_SIZE}
    actor_rollout_ref.actor.veomni.ulysses_parallel_size=${USP_SIZE}
    actor_rollout_ref.actor.veomni.expert_parallel_size=${EP_SIZE}
    actor_rollout_ref.actor.veomni.attn_implementation=veomni_flash_attention_2_with_sp
    actor_rollout_ref.actor.veomni.moe_implementation=${MOE_IMPL}
    actor_rollout_ref.actor.veomni.moe_load_balance_monitor_interval=${MOE_MONITOR_INTERVAL}
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}
    actor_rollout_ref.rollout.data_parallel_size=${ROLLOUT_DP}
    actor_rollout_ref.rollout.expert_parallel_size=${ROLLOUT_EP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.enable_chunked_prefill=False
    actor_rollout_ref.rollout.enable_prefix_caching=False
    actor_rollout_ref.rollout.enforce_eager=True
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    actor_rollout_ref.rollout.max_model_len=${ROLLOUT_MAX_MODEL_LEN}
    actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_NUM_BATCHED_TOKENS}
    actor_rollout_ref.rollout.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS}
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}
    +actor_rollout_ref.rollout.engine_kwargs.vllm.max_model_len=${ROLLOUT_MAX_MODEL_LEN}
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
)

REWARD=(
    reward.num_workers=1
    reward.custom_reward_function.path="${REWARD_FN}"
    reward.custom_reward_function.name=compute_score
)

TRAINER=(
    +trainer.use_legacy_worker_impl=disable
    trainer.critic_warmup=0
    trainer.logger=console
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.n_gpus_per_node=8
    trainer.nnodes=1
    trainer.default_local_dir="${RUN_ROOT}/ckpts"
    trainer.resume_mode=disable
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
    trainer.total_epochs=1
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS}
)

EXTRA=(
    model_engine=veomni
)

python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REWARD[@]}" \
    "${TRAINER[@]}" \
    "${EXTRA[@]}" \
    "$@"
