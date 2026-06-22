#!/usr/bin/env bash
# Compare/launch Geo3K Qwen3-VL jobs for verl 0.8.0.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

FRAMEWORK_NAME="${FRAMEWORK_NAME:-verl_release_v0.8.0}"
MODEL_NAME="${MODEL_NAME:-Qwen3-VL-4B}"
MODEL_PATH="${MODEL_PATH:-/share/models/Qwen3-VL-4B-Instruct}"
TRAIN_FILE="${TRAIN_FILE:-/workspace/dataset/geo3k/train.parquet}"
TEST_FILE="${TEST_FILE:-/workspace/dataset/geo3k/test.parquet}"

BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1024}"
TRAIN_STEPS="${TRAIN_STEPS:-8}"
STALENESS_LIST="${STALENESS_LIST:-1}"
PARTITION="${PARTITION:-4-4}"

RUN_COLOCATE="${RUN_COLOCATE:-0}"
RUN_FULLY_ASYNC="${RUN_FULLY_ASYNC:-1}"
ENGINE="${ENGINE:-vllm}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/log}"
mkdir -p "${LOG_DIR}"
EXTRA_ARGS=("$@")

IFS='-' read -r N_GPUS_ROLLOUT N_GPUS_TRAINING <<< "${PARTITION}"
export N_NODES_ROLLOUT="${N_NODES_ROLLOUT:-1}"
export N_NODES_TRAINING="${N_NODES_TRAINING:-1}"
export MODEL_PATH TRAIN_FILE TEST_FILE BATCH_SIZE MAX_RESPONSE_LENGTH TRAIN_STEPS PARTITION
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export LOGGER="${LOGGER:-['console']}"
export SAVE_FREQ="${SAVE_FREQ:--1}"
export TEST_FREQ="${TEST_FREQ:--1}"

timestamp() {
    date +%Y%m%dT%H%M%S
}

run_colocate() {
    local ts exp log_file
    ts="$(timestamp)"
    exp="COLOCATE_${MODEL_NAME}_BZ${BATCH_SIZE}_Steps${TRAIN_STEPS}_RLength${MAX_RESPONSE_LENGTH}_${ts}"
    log_file="${LOG_DIR}/${FRAMEWORK_NAME}_${exp}.log"
    echo "[INFO] Starting colocate baseline: ${exp}"
    (
        export MODEL_PATH TRAIN_FILE TEST_FILE
        export TRAIN_BATCH_SIZE="${BATCH_SIZE}"
        export PPO_MINI_BATCH_SIZE="${BATCH_SIZE}"
        export MAX_RESPONSE_LENGTH
        export ROLLOUT_TP="${ROLLOUT_TP:-1}"
        export ROLLOUT_N="${ROLLOUT_N:-8}"
        export PROJECT_NAME="${PROJECT_NAME:-verl_grpo_geo3k}"
        export EXPERIMENT_NAME="${exp}"
        export SAVE_FREQ TEST_FREQ
        export TOTAL_EPOCHS=1
        export NDEVICES_PER_NODE="${NDEVICES_PER_NODE:-8}"
        bash examples/grpo_trainer/run_qwen3_vl_8b_fsdp.sh \
            trainer.total_training_steps="${TRAIN_STEPS}" \
            trainer.logger="${LOGGER}" \
            "${EXTRA_ARGS[@]}"
    ) 2>&1 | tee "${log_file}"
}

run_fully_async() {
    local stale ts exp log_file
    stale="$1"
    ts="$(timestamp)"
    exp="FULLY_ASYNC_${MODEL_NAME}_BZ${BATCH_SIZE}_Steps${TRAIN_STEPS}_S${stale}_RLength${MAX_RESPONSE_LENGTH}_P${PARTITION}_${ts}"
    log_file="${LOG_DIR}/${FRAMEWORK_NAME}_${exp}.log"
    echo "[INFO] Starting fully async run: ${exp}"
    (
        export STALENESS_THRESHOLD="${stale}"
        export EXPERIMENT_NAME="${exp}"
        export ROLLOUT_NAME="${ENGINE}"
        export N_GPUS_ROLLOUT N_GPUS_TRAINING
        bash verl/experimental/fully_async_policy/shell/geo3k_qwenvl_fsdp.sh "${EXTRA_ARGS[@]}"
    ) 2>&1 | tee "${log_file}"
}

if [ "${RUN_COLOCATE}" = "1" ]; then
    run_colocate
fi

if [ "${RUN_FULLY_ASYNC}" = "1" ]; then
    for stale in ${STALENESS_LIST}; do
        run_fully_async "${stale}"
    done
fi

echo "[INFO] Done. Logs are under ${LOG_DIR}"
