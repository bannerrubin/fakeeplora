#!/usr/bin/env bash
# PPO 训练 (Defects4J 真奖励 + AST 表示)
# 用 d4j_env.sh 激活 D4J CLI 和 JDK。
# 与 run_ppo_full_real_reward.sh 完全平行，区别仅在：
#   - 训练数据走 AST 形式 (data/raw/dpo_defects4j_full_train_ast.jsonl)
#   - 奖励模块用 trainer/reward_ast_defects4j.py（先 AST→Java 再走 D4J）
set -euo pipefail
cd /mnt/diskone/dpo/train_llm
source ${PROJECT_ROOT:-/path/to/fakeeplora}/d4j_env.sh

export PPO_Q7B_DATA=/mnt/diskone/dpo/train_llm/data/raw/dpo_defects4j_full_train_ast.jsonl
export PPO_Q7B_OUT=/mnt/diskone/dpo/train_llm/out/ppo_qwen7b_ast_real_reward
export PPO_Q7B_N_PROMPTS=200                # 200 行 (~75 min 含首次 checkout)
export PPO_Q7B_REWARD_MODULE=trainer/reward_ast_defects4j.py
export PPO_Q7B_LR=1e-6
export PPO_Q7B_BETA_KL=0.01
export PPO_Q7B_BATCH=1
export PPO_Q7B_K=1
export PPO_Q7B_EPOCHS=1
export PPO_Q7B_LORA_R=32
export PPO_Q7B_LORA_ALPHA=64
export PPO_Q7B_SEQ_LEN=384
export PPO_Q7B_MAX_NEW=384
export PPO_Q7B_TEMP=0.8
export PPO_Q7B_TOP_P=0.95
export PPO_Q7B_SEED=42
export CUDA_VISIBLE_DEVICES=0

mkdir -p $PPO_Q7B_OUT
LOG=$PPO_Q7B_OUT/ppo_ast_real_$(date +%Y%m%d_%H%M).log
echo "[run] launching PPO (AST); log -> $LOG"
python -u -m trainer.ppo_qwen7b 2>&1 | tee "$LOG"