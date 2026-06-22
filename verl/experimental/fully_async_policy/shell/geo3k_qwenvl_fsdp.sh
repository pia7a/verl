#!/usr/bin/env bash
# Fully async GRPO | Qwen3-VL | Geo3K | FSDP2 training | vLLM rollout.

set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"

detect_iface() {
    python3 - <<'PY'
import socket

preferred = ("ib", "bond", "en", "eth")
names = []
try:
    for _, name in socket.if_nameindex():
        if name == "lo":
            continue
        try:
            socket.if_nametoindex(name)
        except OSError:
            continue
        names.append(name)
except Exception:
    names = []

for prefix in preferred:
    for name in names:
        if name.startswith(prefix):
            print(name)
            raise SystemExit(0)
if names:
    print(names[0])
PY
}

if [ -z "${NCCL_SOCKET_IFNAME:-}" ]; then
    iface="$(detect_iface || true)"
    if [ -n "${iface}" ]; then
        export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${iface}}"
        export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${iface}}"
        export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-${iface}}"
    fi
fi

MODEL_PATH="${MODEL_PATH:-${HF_MODEL_PATH:-/share/models/Qwen3-VL-4B-Instruct}}"
TRAIN_FILE="${TRAIN_FILE:-/workspace/dataset/geo3k/train.parquet}"
TEST_FILE="${TEST_FILE:-/workspace/dataset/geo3k/test.parquet}"
CKPTS_DIR="${CKPTS_DIR:-${REPO_ROOT}/ckpts}"

PARTITION="${PARTITION:-4-4}"
IFS='-' read -r n_gpus_rollout n_gpus_training <<< "${PARTITION}"
n_nodes_rollout="${N_NODES_ROLLOUT:-1}"
n_nodes_train="${N_NODES_TRAINING:-1}"

rollout_mode="${ROLLOUT_MODE:-async}"
rollout_name="${ROLLOUT_NAME:-vllm}"
return_raw_chat="${RETURN_RAW_CHAT:-False}"
if [ "${rollout_mode}" = "async" ]; then
    return_raw_chat="True"
fi

max_prompt_length="${MAX_PROMPT_LENGTH:-1024}"
max_response_length="${MAX_RESPONSE_LENGTH:-1024}"
rollout_max_model_len="${ROLLOUT_MAX_MODEL_LEN:-$((max_prompt_length + max_response_length))}"
train_prompt_bsz="${TRAIN_PROMPT_BSZ:-0}"
gen_prompt_bsz="${GEN_PROMPT_BSZ:-1}"
n_resp_per_prompt="${N_RESP_PER_PROMPT:-8}"
train_prompt_mini_bsz="${BATCH_SIZE:-32}"
train_steps="${TRAIN_STEPS:-8}"
require_batches="${REQUIRE_BATCHES:-1}"
total_rollout_steps="${TOTAL_ROLLOUT_STEPS:-$((train_steps * train_prompt_mini_bsz * require_batches))}"

use_kl_loss="${USE_KL_LOSS:-False}"
kl_loss_coef="${KL_LOSS_COEF:-0.0}"
clip_ratio_low="${CLIP_RATIO_LOW:-0.2}"
clip_ratio_high="${CLIP_RATIO_HIGH:-0.28}"
use_dynamic_bsz="${USE_DYNAMIC_BSZ:-True}"
actor_ppo_max_token_len="${ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU:-8192}"
infer_ppo_max_token_len="${INFER_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-8192}"
actor_offload="${ACTOR_OFFLOAD:-False}"
loss_agg_mode="${LOSS_AGG_MODE:-token-mean}"
sp_size="${SP_SIZE:-1}"
fsdp_size="${FSDP_SIZE:-${n_gpus_training}}"

gen_tp="${GEN_TP:-1}"
gen_ep="${GEN_EP:-${gen_tp}}"
enforce_eager="${ENFORCE_EAGER:-False}"
temperature="${TEMPERATURE:-1.0}"
top_p="${TOP_P:-1.0}"
top_k="${TOP_K:--1}"
val_top_p="${VAL_TOP_P:-0.7}"

use_kl_in_reward="${USE_KL_IN_REWARD:-False}"
adv_estimator="${ADV_ESTIMATOR:-grpo}"
kl_coef="${KL_COEF:-0.0}"

logger="${LOGGER:-['console']}"
project_name="${PROJECT_NAME:-verl_grpo_geo3k_fully_async}"
experiment_name="${EXPERIMENT_NAME:-qwen3_vl_4b_fsdp2_async_${PARTITION}_stale${STALENESS_THRESHOLD:-1}_r${max_response_length}_steps${train_steps}_$(date +%Y%m%d_%H%M%S)}"
test_freq="${TEST_FREQ:--1}"
save_freq="${SAVE_FREQ:--1}"
val_before_train="${VAL_BEFORE_TRAIN:-False}"

reward_manager="${REWARD_MANAGER:-dapo}"
enable_overlong_buffer="${ENABLE_OVERLONG_BUFFER:-True}"
overlong_buffer_len="${OVERLONG_BUFFER_LEN:-1024}"
overlong_penalty_factor="${OVERLONG_PENALTY_FACTOR:-1.0}"

staleness_threshold="${STALENESS_THRESHOLD:-1}"
trigger_parameter_sync_step="${TRIGGER_PARAMETER_SYNC_STEP:-1}"
partial_rollout="${PARTIAL_ROLLOUT:-True}"

DATA=(
    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.prompt_key=prompt
    data.image_key=images
    data.truncation=left
    data.max_prompt_length="${max_prompt_length}"
    data.max_response_length="${max_response_length}"
    data.train_batch_size="${train_prompt_bsz}"
    data.gen_batch_size="${gen_prompt_bsz}"
    data.val_batch_size=512
    data.return_raw_chat="${return_raw_chat}"
)

ACTOR=(
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.use_kl_loss="${use_kl_loss}"
    actor_rollout_ref.actor.kl_loss_coef="${kl_loss_coef}"
    actor_rollout_ref.actor.clip_ratio_low="${clip_ratio_low}"
    actor_rollout_ref.actor.clip_ratio_high="${clip_ratio_high}"
    actor_rollout_ref.actor.clip_ratio_c=10.0
    actor_rollout_ref.actor.use_dynamic_bsz="${use_dynamic_bsz}"
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${actor_ppo_max_token_len}"
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.lr_warmup_steps=10
    actor_rollout_ref.actor.optim.weight_decay=0.1
    actor_rollout_ref.actor.ppo_mini_batch_size="${train_prompt_mini_bsz}"
    actor_rollout_ref.actor.fsdp_config.param_offload="${actor_offload}"
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="${actor_offload}"
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.grad_clip=1.0
    actor_rollout_ref.actor.loss_agg_mode="${loss_agg_mode}"
    actor_rollout_ref.actor.ulysses_sequence_parallel_size="${sp_size}"
    actor_rollout_ref.actor.fsdp_config.fsdp_size="${fsdp_size}"
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
    critic.strategy=fsdp2
    actor_rollout_ref.nccl_timeout=7200
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.hybrid_engine=False
    actor_rollout_ref.model.path="${MODEL_PATH}"
)

REF=(
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.ref.ulysses_sequence_parallel_size="${sp_size}"
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz="${use_dynamic_bsz}"
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${infer_ppo_max_token_len}"
    actor_rollout_ref.ref.use_torch_compile=False
    actor_rollout_ref.ref.fsdp_config.use_torch_compile=False
)

ROLLOUT=(
    actor_rollout_ref.rollout.n="${n_resp_per_prompt}"
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL:-0.80}"
    actor_rollout_ref.rollout.tensor_model_parallel_size="${gen_tp}"
    actor_rollout_ref.rollout.expert_parallel_size="${gen_ep}"
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.max_model_len="${rollout_max_model_len}"
    actor_rollout_ref.rollout.max_num_batched_tokens="$((max_prompt_length + max_response_length))"
    actor_rollout_ref.rollout.enforce_eager="${enforce_eager}"
    +actor_rollout_ref.rollout.enable_sleep_mode=False
    actor_rollout_ref.rollout.temperature="${temperature}"
    actor_rollout_ref.rollout.top_p="${top_p}"
    actor_rollout_ref.rollout.top_k="${top_k}"
    actor_rollout_ref.rollout.val_kwargs.temperature="${temperature}"
    actor_rollout_ref.rollout.val_kwargs.top_p="${val_top_p}"
    actor_rollout_ref.rollout.val_kwargs.top_k="${top_k}"
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.n=1
    actor_rollout_ref.rollout.name="${rollout_name}"
    actor_rollout_ref.rollout.mode="${rollout_mode}"
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz="${use_dynamic_bsz}"
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${infer_ppo_max_token_len}"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
)

ALGORITHM=(
    algorithm.adv_estimator="${adv_estimator}"
    algorithm.use_kl_in_reward="${use_kl_in_reward}"
    algorithm.kl_ctrl.kl_coef="${kl_coef}"
    algorithm.rollout_correction.bypass_mode=False
)

TRAINER=(
    trainer.logger="${logger}"
    trainer.project_name="${project_name}"
    trainer.experiment_name="${experiment_name}"
    trainer.val_before_train="${val_before_train}"
    trainer.test_freq="${test_freq}"
    trainer.default_local_dir="${CKPTS_DIR}"
    trainer.resume_mode=disable
    trainer.nnodes="${n_nodes_train}"
    trainer.n_gpus_per_node="${n_gpus_training}"
    trainer.save_freq="${save_freq}"
    trainer.total_epochs=1
    trainer.total_training_steps="${train_steps}"
    rollout.nnodes="${n_nodes_rollout}"
    rollout.n_gpus_per_node="${n_gpus_rollout}"
    rollout.total_rollout_steps="${total_rollout_steps}"
)

REWARD=(
    reward_model.reward_manager="${reward_manager}"
    +reward_model.reward_kwargs.overlong_buffer_cfg.enable="${enable_overlong_buffer}"
    +reward_model.reward_kwargs.overlong_buffer_cfg.len="${overlong_buffer_len}"
    +reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor="${overlong_penalty_factor}"
    +reward_model.reward_kwargs.overlong_buffer_cfg.log=False
    +reward_model.reward_kwargs.max_resp_len="${max_response_length}"
)

ASYNC=(
    async_training.staleness_threshold="${staleness_threshold}"
    async_training.trigger_parameter_sync_step="${trigger_parameter_sync_step}"
    async_training.require_batches="${require_batches}"
    async_training.partial_rollout="${partial_rollout}"
    async_training.use_trainer_do_validate=False
)

python3 -m verl.experimental.fully_async_policy.fully_async_main \
    --config-path=config \
    --config-name=fully_async_ppo_trainer.yaml \
    "${DATA[@]}" \
    "${ACTOR[@]}" \
    "${REF[@]}" \
    "${ROLLOUT[@]}" \
    "${ALGORITHM[@]}" \
    "${TRAINER[@]}" \
    "${REWARD[@]}" \
    "${ASYNC[@]}" \
    "$@"
