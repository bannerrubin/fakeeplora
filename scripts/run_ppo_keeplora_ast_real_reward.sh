#!/usr/bin/env bash
# PPO + KeepLoRA 训练 (Defects4J 真奖励 + AST 表示)
# 与 run_ppo_ast_real_reward.sh 完全平行，区别仅在：
#   - 训练数据走 AST 形式 (data/raw/dpo_defects4j_full_train_ast.jsonl)
#   - 奖励模块用 trainer/reward_ast_defects4j.py
#   - 微调时启用 KeepLoRA：用前 8 个 prompt 的真实任务梯度 SVD 初始化 A，冻结 A、只训 B
set -euo pipefail
cd /mnt/diskone/dpo/train_llm
source ${PROJECT_ROOT:-/path/to/fakeeplora}/d4j_env.sh

export PPO_Q7B_DATA=/mnt/diskone/dpo/train_llm/data/raw/dpo_defects4j_full_train_ast.jsonl
export PPO_Q7B_OUT=/mnt/diskone/dpo/train_llm/out/ppo_qwen7b_keeplora_ast_real_reward
export PPO_Q7B_N_PROMPTS=200                # 200 行 (~45 min 含首次 checkout)
export PPO_Q7B_REWARD_MODULE=trainer/reward_ast_defects4j.py
export PPO_Q7B_LR=1e-5
export PPO_Q7B_BETA_KL=0.001
export PPO_Q7B_BETA_A=10.0
# v7 PPO-native mode: no supervised forward-backward; A random orthogonal in W_p^⊥;
# gradient projection enforces W_p^⊥ constraint during PPO backward.
# Set PPO_Q7B_KEEPLORA_MODE=supervised to recover v5/v6 behaviour.
export PPO_Q7B_KEEPLORA_MODE=${PPO_Q7B_KEEPLORA_MODE:-online}
export PPO_Q7B_BATCH=1
export PPO_Q7B_K=1
export PPO_Q7B_EPOCHS=1
export PPO_Q7B_LORA_R=32
export PPO_Q7B_LORA_ALPHA=16
export PPO_Q7B_SEQ_LEN=384
export PPO_Q7B_MAX_NEW=384
export PPO_Q7B_TEMP=0.8
export PPO_Q7B_TOP_P=0.95
export PPO_Q7B_KEEPLORA_N_GRAD=16           # 多少 prompt 用于 KeepLoRA 输入特征累积
export PPO_Q7B_SEED=42
export CUDA_VISIBLE_DEVICES=0   # same as run_ppo_ast_real_reward.sh (L20 is GPU0 in this env)
export TRANSFORMERS_OFFLINE=1    # use cached Qwen weights, skip HF Hub network

mkdir -p $PPO_Q7B_OUT
LOG=$PPO_Q7B_OUT/ppo_keeplora_ast_real_$(date +%Y%m%d_%H%M).log
echo "[run] launching PPO+KeepLoRA (AST); log -> $LOG"
PY=${PROJECT_ROOT:-/path/to/fakeeplora}/anaconda3/envs/OpenRLHF/bin/python
[ -x "$PY" ] || PY=python
"$PY" -u -m trainer.ppo_keeplora_qwen7b 2>&1 | tee "$LOG"