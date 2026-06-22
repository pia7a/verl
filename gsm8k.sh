#!/usr/bin/env bash
# Single-node GSM8K wrapper for verl 0.8.0.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

export MODEL_PATH="${MODEL_PATH:-/share/models/sigir_models/qwen3-4b}"
export TRAIN_FILE="${TRAIN_FILE:-/workspace/dataset/gsm8k/train.parquet}"
export TEST_FILE="${TEST_FILE:-/workspace/dataset/gsm8k/test.parquet}"
export NNODES="${NNODES:-1}"
export NGPUS_PER_NODE="${NGPUS_PER_NODE:-8}"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    CUDA_VISIBLE_DEVICES="$(seq -s, 0 "$((NGPUS_PER_NODE - 1))")"
    export CUDA_VISIBLE_DEVICES
fi
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES:-1}"

# The dual-node recipe uses 512/256; keep the requested single-node run at half batch.
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-256}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-128}"
export PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
export LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-1024}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1024}"
export ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}"
export ROLLOUT_TP="${ROLLOUT_TP:-1}"
export ROLLOUT_N="${ROLLOUT_N:-5}"
export PROJECT_NAME="${PROJECT_NAME:-verl_grpo_gsm8k}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_4b_gsm8k_single_node_$(date +%Y%m%d_%H%M%S)}"
export SAVE_FREQ="${SAVE_FREQ:--1}"
export TEST_FREQ="${TEST_FREQ:--1}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
export LOGGER="${LOGGER:-['console']}"

TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-8}"

bash examples/grpo_trainer/run_qwen3_4b_fsdp.sh \
    actor_rollout_ref.rollout.max_model_len="${ROLLOUT_MAX_MODEL_LEN}" \
    actor_rollout_ref.rollout.max_num_batched_tokens="${ROLLOUT_MAX_MODEL_LEN}" \
    trainer.total_training_steps="${TOTAL_TRAINING_STEPS}" \
    trainer.logger="${LOGGER}" \
    "$@"
