#!/usr/bin/env bash
# Fully async GRPO | Qwen3-30B-A3B mini MoE | VeOmni training EP | vLLM rollout EP.

set -xeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"

MODEL_PATH="${MODEL_PATH:-/workspace/model/qwen3_30b_a3b_mini}"
TRAIN_FILE="${TRAIN_FILE:-/workspace/dataset/gsm8k/train.parquet}"
TEST_FILE="${TEST_FILE:-/workspace/dataset/gsm8k/test.parquet}"
CKPTS_DIR="${CKPTS_DIR:-${REPO_ROOT}/ckpts}"

PARTITION="${PARTITION:-4-4}"
IFS='-' read -r n_gpus_rollout n_gpus_training <<< "${PARTITION}"
n_nodes_rollout="${N_NODES_ROLLOUT:-1}"
n_nodes_train="${N_NODES_TRAINING:-1}"
total_visible_gpus="$((n_gpus_rollout + n_gpus_training))"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    CUDA_VISIBLE_DEVICES="$(seq -s, 0 "$((total_visible_gpus - 1))")"
    export CUDA_VISIBLE_DEVICES
fi
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES:-1}"

max_prompt_length="${MAX_PROMPT_LENGTH:-1024}"
max_response_length="${MAX_RESPONSE_LENGTH:-1024}"
rollout_max_model_len="${ROLLOUT_MAX_MODEL_LEN:-$((max_prompt_length + max_response_length))}"
train_prompt_bsz="${TRAIN_PROMPT_BSZ:-0}"
gen_prompt_bsz="${GEN_PROMPT_BSZ:-1}"
n_resp_per_prompt="${N_RESP_PER_PROMPT:-4}"
train_prompt_mini_bsz="${BATCH_SIZE:-8}"
train_steps="${TRAIN_STEPS:-2}"
require_batches="${REQUIRE_BATCHES:-1}"
total_rollout_steps="${TOTAL_ROLLOUT_STEPS:-$((train_steps * train_prompt_mini_bsz * require_batches))}"

dp_size="${DP_SIZE:-${n_gpus_training}}"
usp_size="${USP_SIZE:-1}"
ep_size="${EP_SIZE:-2}"
rollout_tp="${ROLLOUT_TP:-1}"
rollout_dp="${ROLLOUT_DP:-1}"
rollout_ep="${ROLLOUT_EP:-$((rollout_tp * rollout_dp))}"
moe_implementation="${MOE_IMPLEMENTATION:-triton}"
checkpoint_backend="${CHECKPOINT_ENGINE_BACKEND:-nccl}"

actor_ppo_max_token_len="${ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU:-8192}"
infer_ppo_max_token_len="${INFER_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-8192}"
logger="${LOGGER:-['console']}"
project_name="${PROJECT_NAME:-verl_qwen3_moe_veomni_async}"
experiment_name="${EXPERIMENT_NAME:-qwen3_30b_a3b_mini_veomni_ep${ep_size}_async_${PARTITION}_$(date +%Y%m%d_%H%M%S)}"
staleness_threshold="${STALENESS_THRESHOLD:-1}"
trigger_parameter_sync_step="${TRIGGER_PARAMETER_SYNC_STEP:-1}"
partial_rollout="${PARTIAL_ROLLOUT:-True}"

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.train_batch_size="${train_prompt_bsz}"
    data.gen_batch_size="${gen_prompt_bsz}"
    data.max_prompt_length="${max_prompt_length}"
    data.max_response_length="${max_response_length}"
    data.filter_overlong_prompts=True
    data.truncation=error
    data.return_raw_chat=True
)

MODEL=(
    actor_rollout_ref.hybrid_engine=False
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    model_engine=veomni
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant
    actor_rollout_ref.actor.veomni.param_offload=True
    actor_rollout_ref.actor.veomni.optimizer_offload=True
    actor_rollout_ref.actor.veomni.enable_full_shard=True
    actor_rollout_ref.actor.veomni.fsdp_size="${dp_size}"
    actor_rollout_ref.actor.veomni.ulysses_parallel_size="${usp_size}"
    actor_rollout_ref.actor.veomni.expert_parallel_size="${ep_size}"
    actor_rollout_ref.actor.veomni.attn_implementation=flash_attention_2
    actor_rollout_ref.actor.veomni.moe_implementation="${moe_implementation}"
    actor_rollout_ref.actor.ppo_mini_batch_size="${train_prompt_mini_bsz}"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${actor_ppo_max_token_len}"
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.use_torch_compile=False
)

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.veomni.param_offload=True
    actor_rollout_ref.ref.veomni.optimizer_offload=True
    actor_rollout_ref.ref.veomni.fsdp_size="${dp_size}"
    actor_rollout_ref.ref.veomni.ulysses_parallel_size="${usp_size}"
    actor_rollout_ref.ref.veomni.expert_parallel_size="${ep_size}"
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${infer_ppo_max_token_len}"
    actor_rollout_ref.ref.use_torch_compile=False
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.n="${n_resp_per_prompt}"
    actor_rollout_ref.rollout.tensor_model_parallel_size="${rollout_tp}"
    actor_rollout_ref.rollout.data_parallel_size="${rollout_dp}"
    actor_rollout_ref.rollout.expert_parallel_size="${rollout_ep}"
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL:-0.55}"
    actor_rollout_ref.rollout.enable_chunked_prefill=False
    actor_rollout_ref.rollout.enable_prefix_caching=False
    actor_rollout_ref.rollout.enforce_eager=True
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${infer_ppo_max_token_len}"
    actor_rollout_ref.rollout.checkpoint_engine.backend="${checkpoint_backend}"
    actor_rollout_ref.rollout.max_model_len="${rollout_max_model_len}"
    actor_rollout_ref.rollout.max_num_batched_tokens="$((max_prompt_length + max_response_length))"
)

TRAINER=(
    trainer.critic_warmup=0
    trainer.logger="${logger}"
    trainer.project_name="${project_name}"
    trainer.experiment_name="${experiment_name}"
    trainer.n_gpus_per_node="${n_gpus_training}"
    trainer.nnodes="${n_nodes_train}"
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
    trainer.total_epochs=1
    trainer.total_training_steps="${train_steps}"
    trainer.default_local_dir="${CKPTS_DIR}"
    rollout.nnodes="${n_nodes_rollout}"
    rollout.n_gpus_per_node="${n_gpus_rollout}"
    rollout.total_rollout_steps="${total_rollout_steps}"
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
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${REF[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "${ASYNC[@]}" \
    "$@"
