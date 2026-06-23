#!/usr/bin/env bash
# GRPO smoke/profile wrapper for Qwen3-VL-30B-A3B on four Ascend NPU nodes.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
cd "${REPO_ROOT}"

export VEOMNI_ROOT=${VEOMNI_ROOT:-/workspace/task3/VeOmni-0.1.11}
if [[ -d /vllm/vllm ]]; then
    export PYTHONPATH="/vllm:${REPO_ROOT}:${VEOMNI_ROOT}:${PYTHONPATH:-}"
else
    export PYTHONPATH="${REPO_ROOT}:${VEOMNI_ROOT}:${PYTHONPATH:-}"
fi

RUN_NAME=${RUN_NAME:-qwen3vl_a3b_grpo_npu_ep32_tp8_profile_$(date +%Y%m%d_%H%M%S)}
export MODEL_PATH=${MODEL_PATH:-/workspace/model/Qwen3-VL-30B-A3B-Instruct}
export SHAREGPT4V_ROOT=${SHAREGPT4V_ROOT:-/workspace/dataset/ShareGPT4V}
export RUN_ROOT=${RUN_ROOT:-"${REPO_ROOT}/smoke_runs/${RUN_NAME}"}
export SMOKE_REWARD_FN=${SMOKE_REWARD_FN:-"${SCRIPT_DIR}/compat/sharegpt4v_smoke_reward.py"}
export SMOKE_NUM_SAMPLES=${SMOKE_NUM_SAMPLES:-32}
export SMOKE_TRAIN_SAMPLES=${SMOKE_TRAIN_SAMPLES:-16}

# Keep RL profiling artifacts with the verl run script, matching the GPU-style
# profile/runs/<kind>/<run> layout inside the owning repository.
export VEOMNI_PROFILE_ROOT=${VEOMNI_PROFILE_ROOT:-"${REPO_ROOT}/profile"}
export PROFILE_KIND=${PROFILE_KIND:-rl}
export PROFILE_RUN_NAME=${PROFILE_RUN_NAME:-${RUN_NAME}}
export VERL_MOE_PROFILE_DIR=${VERL_MOE_PROFILE_DIR:-"${VEOMNI_PROFILE_ROOT}/runs/${PROFILE_KIND}/${PROFILE_RUN_NAME}"}
export VERL_MOE_MONITOR_DIR=${VERL_MOE_MONITOR_DIR:-"${VERL_MOE_PROFILE_DIR}/moe_monitor"}
export MOE_TIMING_ENABLE=${MOE_TIMING_ENABLE:-1}
export VERL_MOE_TIMING_DIR=${VERL_MOE_TIMING_DIR:-"${VERL_MOE_PROFILE_DIR}/moe_timing"}
export VERL_MOE_TIMING_NUM_LAYERS=${VERL_MOE_TIMING_NUM_LAYERS:-48}
export VEOMNI_FULL_PROFILE_ENABLE=${VEOMNI_FULL_PROFILE_ENABLE:-1}
export VEOMNI_FULL_PROFILE_DIR=${VEOMNI_FULL_PROFILE_DIR:-"${VERL_MOE_PROFILE_DIR}/full_timing"}
export VEOMNI_FULL_PROFILE_START_STEP=${VEOMNI_FULL_PROFILE_START_STEP:-1}
export VEOMNI_FULL_PROFILE_EVERY_N=${VEOMNI_FULL_PROFILE_EVERY_N:-1}
export VEOMNI_FULL_PROFILE_RANKS=${VEOMNI_FULL_PROFILE_RANKS:-all}
export VEOMNI_FULL_PROFILE_WITH_BACKWARD=${VEOMNI_FULL_PROFILE_WITH_BACKWARD:-1}
export VEOMNI_MOE_TIMING_SYNC_EVENTS=${VEOMNI_MOE_TIMING_SYNC_EVENTS:-0}
export VEOMNI_FULL_PROFILE_RUN_KIND=${VEOMNI_FULL_PROFILE_RUN_KIND:-rl}

# Keep heavy torch_npu profiler disabled unless explicitly requested.
export VEOMNI_TORCH_PROFILE_ENABLE=${VEOMNI_TORCH_PROFILE_ENABLE:-0}
export VEOMNI_TORCH_PROFILE_DIR=${VEOMNI_TORCH_PROFILE_DIR:-"${VERL_MOE_PROFILE_DIR}/torch_profiler"}
export VEOMNI_TORCH_PROFILE_ACTIVITIES=${VEOMNI_TORCH_PROFILE_ACTIVITIES:-cpu,npu}
export VEOMNI_MOE_VALIDATOR_ENABLE=${VEOMNI_MOE_VALIDATOR_ENABLE:-0}
export VEOMNI_MOE_VALIDATOR_DIR=${VEOMNI_MOE_VALIDATOR_DIR:-"${VERL_MOE_PROFILE_DIR}/moe_validator"}

export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-1}
export FSDP_SIZE=${FSDP_SIZE:-32}
export EP_SIZE=${EP_SIZE:-32}
export USP_SIZE=${USP_SIZE:-1}
export MOE_IMPL=${MOE_IMPL:-fused_npu}
export MOE_MONITOR_INTERVAL=${MOE_MONITOR_INTERVAL:-1}

export ROLLOUT_TP=${ROLLOUT_TP:-8}
export ROLLOUT_DP=${ROLLOUT_DP:-1}
export ROLLOUT_EP=${ROLLOUT_EP:-8}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.80}
export ROLLOUT_N=${ROLLOUT_N:-2}
export ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-8192}
export ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-16}

export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-64}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-16}
export PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
export LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}

export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-auto}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-16}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-7200}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-7200}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-enp67s0f5}
export TP_SOCKET_IFNAME=${TP_SOCKET_IFNAME:-${GLOO_SOCKET_IFNAME}}
export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-${GLOO_SOCKET_IFNAME}}
export VLLM_ASCEND_ENABLE_NZ=${VLLM_ASCEND_ENABLE_NZ:-0}
export RAY_RUNTIME_PYTHONPATH=${RAY_RUNTIME_PYTHONPATH:-${PYTHONPATH}}

exec bash "${SCRIPT_DIR}/run_qwen3_vl_30b_a3b_veomni_smoke.sh" \
    trainer.nnodes="${NNODES:-4}" \
    trainer.n_gpus_per_node="${NPROC_PER_NODE:-8}" \
    actor_rollout_ref.actor.veomni.cross_entropy_loss_implementation=npu \
    actor_rollout_ref.actor.veomni.rms_norm_implementation=npu \
    actor_rollout_ref.actor.veomni.rotary_pos_emb_implementation=npu \
    actor_rollout_ref.actor.veomni.swiglu_mlp_implementation=eager \
    actor_rollout_ref.actor.veomni.load_balancing_loss_implementation=eager \
    +ray_kwargs.ray_init.address="${RAY_INIT_ADDRESS:-auto}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH="${RAY_RUNTIME_PYTHONPATH}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_PROFILE_ROOT="${VEOMNI_PROFILE_ROOT}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.PROFILE_KIND="${PROFILE_KIND}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.PROFILE_RUN_NAME="${PROFILE_RUN_NAME}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_MOE_PROFILE_DIR="${VERL_MOE_PROFILE_DIR}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_MOE_MONITOR_DIR="${VERL_MOE_MONITOR_DIR}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.MOE_TIMING_ENABLE="'${MOE_TIMING_ENABLE}'" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_MOE_TIMING_DIR="${VERL_MOE_TIMING_DIR}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_MOE_TIMING_NUM_LAYERS="'${VERL_MOE_TIMING_NUM_LAYERS}'" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_FULL_PROFILE_ENABLE="'${VEOMNI_FULL_PROFILE_ENABLE}'" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_FULL_PROFILE_DIR="${VEOMNI_FULL_PROFILE_DIR}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_FULL_PROFILE_START_STEP="'${VEOMNI_FULL_PROFILE_START_STEP}'" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_FULL_PROFILE_EVERY_N="'${VEOMNI_FULL_PROFILE_EVERY_N}'" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_FULL_PROFILE_RANKS="${VEOMNI_FULL_PROFILE_RANKS}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_FULL_PROFILE_WITH_BACKWARD="'${VEOMNI_FULL_PROFILE_WITH_BACKWARD}'" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_MOE_TIMING_SYNC_EVENTS="'${VEOMNI_MOE_TIMING_SYNC_EVENTS}'" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_FULL_PROFILE_RUN_KIND="${VEOMNI_FULL_PROFILE_RUN_KIND}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_TORCH_PROFILE_ENABLE="'${VEOMNI_TORCH_PROFILE_ENABLE}'" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_TORCH_PROFILE_DIR="${VEOMNI_TORCH_PROFILE_DIR}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_TORCH_PROFILE_ACTIVITIES="'${VEOMNI_TORCH_PROFILE_ACTIVITIES}'" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_MOE_VALIDATOR_ENABLE="'${VEOMNI_MOE_VALIDATOR_ENABLE}'" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_MOE_VALIDATOR_DIR="${VEOMNI_MOE_VALIDATOR_DIR}" \
    "$@"
