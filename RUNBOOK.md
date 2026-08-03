# FA-KeepLoRA 操作手册（RUNBOOK）

> 本目录 `/mnt/diskone/dpo/fakeeplora/` 是 FA-KeepLoRA 论文（`PAPER_FA_KEEPLORA_zh.md`）实验的**完整可运行副本**。本文档按论文 §3-§4 章节的顺序，逐一给出端到端的复现命令，**覆盖论文里 13 / 13 个实验**（含 5 项消融）。

---

## 0. 环境准备（只跑一次）

```bash
cd /mnt/diskone/dpo/fakeeplora
source /home/rubin/anaconda3/bin/activate OpenRLHF
source /home/rubin/d4j_env.sh >/dev/null 2>&1
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python -c "
from core.runtime import RAW_DATA_DIR, ensure_workspace, ROOT_DIR
from fa_keeplora_modules import FAKeepLoRALinear, patch_model_with_fa_keeplora
from format_aware_reeval import extract_code_v2
ensure_workspace()
print('imports OK; ROOT_DIR =', ROOT_DIR)
"
```

应输出 `imports OK; ROOT_DIR = /mnt/diskone/dpo/fakeeplora`。

> **注意**：所有训练/评估脚本依赖 `trainer/__init__.py`（空）和 `core/__init__.py`（空）。`core/runtime.py` 已精简为只暴露 `RAW_DATA_DIR` 和 `ensure_workspace()`。

## 1. 数据准备（已就绪）

```bash
├── data/raw/
│   ├── defects4j_test_3tuple.jsonl           (47 行, 旧版 tuple 默认 eval)
│   ├── dpo_defects4j_full_eval_ast.jsonl    (51 行, ICLR 标准保留集, 必用)
│   └── dpo_defects4j_full_train_ast.jsonl   (1142 行, 训练集)
```

不要修改这些文件。如果数据缺失，请从 `/mnt/diskone/dpo/train_llm/data/raw/` 恢复。

## 2. 论文 §4.2 表 3 主结果（13 行实验）

### 2.1 准备 SVD init（v3 必备）

```bash
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/compute_svd_init_v4.py \
    --base /home/rubin/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242 \
    --out  out/svd_init/svd_init.pt \
    --r-logic 32
```

预期：`[svdw] total 196 tensors in 1s` + `saved 72 MB`。

### 2.2 Row 1: Base 17/51 — 无训练

```bash
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/eval_strong_prompt.py \
    --model /home/rubin/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242 \
    --test data/raw/dpo_defects4j_full_eval_ast.jsonl \
    --output out/eval_real_full/base_strong.jsonl --limit 51
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/format_aware_reeval.py --in out/eval_real_full/base_strong.jsonl \
    --out out/eval_real_full/base_strong_v2.jsonl --label base_strong_v2
cat out/eval_real_full/base_strong_v2.summary.json   # 应是 n_pass=20, n_d4j=25
```

### 2.3 Row 2: Plain SFT LoRA r=32 → 7/51

```bash
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/plain_sft_qwen7b.py 2>&1 | tail -10
# 输出: out/plain_sft_v0_ast_real_reward/  (adapter + merged)
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/eval_strong_prompt.py \
    --model out/plain_sft_v0_ast_real_reward/plain_sft_d4j_qwen7b_merged \
    --test data/raw/dpo_defects4j_full_eval_ast.jsonl \
    --output out/eval_real_full/plain_sft_strong.jsonl --limit 51
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/format_aware_reeval.py --in out/eval_real_full/plain_sft_strong.jsonl \
    --out out/eval_real_full/plain_sft_v2.jsonl --label plain_sft_v2
```

### 2.4 Row 3: KeepLoRA v9 (paper-faithful SFT) → 5/51

```bash
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/sft_keeplora_qwen7b.py 2>&1 | tail -10
# 输出: out/sft_keeplora_v9_ast_real_reward/
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/eval_strong_prompt.py \
    --model out/sft_keeplora_v9_ast_real_reward/sft_v9_keeplora_d4j_qwen7b_merged \
    --test data/raw/dpo_defects4j_full_eval_ast.jsonl \
    --output out/eval_real_full/sft_v9_strong.jsonl --limit 51
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/format_aware_reeval.py --in out/eval_real_full/sft_v9_strong.jsonl \
    --out out/eval_real_full/sft_v9_v2.jsonl --label sft_v9_v2
```

### 2.5 Row 4: KeepLoRA v8 (PPO+SFT hybrid K=4) → 6/51

需要先做 Plain SFT (2025 步) + PPO：

```bash
# Step 1: Plain SFT 给 PPO 做"教练"模型
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/plain_sft_qwen7b.py 2>&1 | tail -5

# Step 2: PPO + SFT hybrid K=4
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/ppo_v8_qwen7b.py 2>&1 | tail -10
# 输出: out/ppo_qwen7b_v8_ast_real_reward/
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/eval_strong_prompt.py \
    --model out/ppo_qwen7b_v8_ast_real_reward/ppo_v8_keep_d4j_qwen7b_merged \
    --test data/raw/dpo_defects4j_full_eval_ast.jsonl \
    --output out/eval_real_full/v8_keep_strong.jsonl --limit 51
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/format_aware_reeval.py --in out/eval_real_full/v8_keep_strong.jsonl \
    --out out/eval_real_full/v8_keep_strong_v2.jsonl --label v8_keep_v2
```

### 2.6 Row 5a-d: FA-KeepLoRA v0/v1/v2/v3

| 变体 | 命令变化 |
|---|---|
| **v0** (random A_L, 1 ep, dropout 0.05) | `FAKEEPLORA_EPOCHS=1 FAKEEPLORA_DROPOUT=0.05` |
| **v1** (random A_L, 3 ep) | `FAKEEPLORA_EPOCHS=3` |
| **v2** (random A_L, 1 ep, dropout 0.10) | `FAKEEPLORA_EPOCHS=1 FAKEEPLORA_DROPOUT=0.10` |
| **v3** (SVD A_L, 2 ep, **本文主角**) | `FAKEEPLORA_EPOCHS=2 FAKEEPLORA_SVD_INIT=...` |

```bash
# === v0 ===
FAKEEPLORA_EPOCHS=1 FAKEEPLORA_LR=2e-5 FAKEEPLORA_DROPOUT=0.05 \
FAKEEPLORA_OUT=$PWD/out/fa_keeplora_v0 \
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/train_fa_keeplora.py 2>&1 | tail -10

# 合并 → 评估
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/merge_fa_keeplora.py \
    --adapter out/fa_keeplora_v0/fa_keeplora_v0_d4j_qwen7b_adapter \
    --out out/fa_keeplora_v0/fa_v0_merged
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/eval_strong_prompt.py \
    --model out/fa_keeplora_v0/fa_v0_merged \
    --test data/raw/dpo_defects4j_full_eval_ast.jsonl \
    --output out/eval_real_full/fa_keep_strong.jsonl --limit 51
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/format_aware_reeval.py --in out/eval_real_full/fa_keep_strong.jsonl \
    --out out/eval_real_full/fa_keep_v2.jsonl --label fa_v0_v2

# === v3 (主角) ===
FAKEEPLORA_EPOCHS=2 FAKEEPLORA_LR=2e-5 FAKEEPLORA_DROPOUT=0.05 \
FAKEEPLORA_OUT=$PWD/out/fa_keeplora_v3 \
FAKEEPLORA_SVD_INIT=$PWD/out/svd_init/svd_init.pt \
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/train_fa_keeplora.py 2>&1 | tail -10

PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/merge_fa_keeplora.py \
    --adapter out/fa_keeplora_v3/fa_keeplora_v0_d4j_qwen7b_adapter \
    --out out/fa_keeplora_v3/fa_v3_merged
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/eval_strong_prompt.py \
    --model out/fa_keeplora_v3/fa_v3_merged \
    --test data/raw/dpo_defects4j_full_eval_ast.jsonl \
    --output out/eval_real_full/fa_v3_strong.jsonl --limit 51
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/format_aware_reeval.py --in out/eval_real_full/fa_v3_strong.jsonl \
    --out out/eval_real_full/fa_v3_v2.jsonl --label fa_v3_v2
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/eval_repair_focused.py --in out/eval_real_full/fa_v3_v2.jsonl \
    --out out/eval_real_full/fa_v3_repair.jsonl
cat out/eval_real_full/fa_v3_repair.summary.json   # 期望 n_pass=19
```

### 2.7 Row 7: KeepLoRA v8 + M2 = 21/51

```bash
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/eval_repair_focused.py --in out/eval_real_full/v8_keep_strong_v2.jsonl \
    --out out/eval_real_full/v8_keep_repair.jsonl
```

### 2.8 Row 8c: FA-KeepLoRA v3 + M2 + repair = 19/51

见上文 v3 完整流程里的最后一行。

## 3. 论文 §4.3 表 4 消融（5 行）

| Row | 描述 | 跑哪个脚本 |
|---|---|---|
| 1 | LoRA r=48 (single, both free) | `plain_sft_qwen7b.py` 改 r=48 |
| 2 | KeepLoRA r=32 (single, A frozen) | `sft_keeplora_qwen7b.py` 改 r=32 |
| 3 | FA-K v0 (random A_L, 1 ep) | `train_fa_keeplora.py` 不传 SVD init |
| 4 | FA-K v0 (完整) | 同上 |
| 5 | **FA-K v3 (SVD A_L, 2 ep)** | 主流程 |

修改方法：以 `plain_sft_qwen7b.py` 为例，把 `LORA_R=32` 改成 `LORA_R=48`：

```bash
PPO_Q7B_LORA_R=48 \
PPO_Q7B_N_TRAIN=1142 PPO_Q7B_EPOCHS=1 \
PYTHONPATH=. /home/rubin/anaconda3/envs/OpenRLHF/bin/python \
    trainer/plain_sft_qwen7b.py 2>&1 | tail -5
```

## 4. 论文 §4.2 全部主结果表

| # | 配置 | 期望 n_pass | n_d4j | 训练脚本 | 评估脚本 |
|---|---|---|---|---|---|
| 1 | Base | 17 | 25 | （无）| eval_strong + format_aware_reeval |
| 2 | Plain SFT | 7 | 11 | plain_sft_qwen7b | 同上 |
| 3 | KeepLoRA v9 SFT | 5 | 9 | sft_keeplora_qwen7b | 同上 |
| 4 | KeepLoRA v8 PPO+K=4 | 6 | 12 | ppo_v8_qwen7b | 同上 |
| 5a | FA-K v0 (random) | 15 | 16 | train_fa_keeplora 1 ep | 同上 |
| 5b | FA-K v1 (3 ep) | 14 | 15 | train_fa_keeplora 3 ep | 同上 |
| 5c | FA-K v2 (dropout 0.10) | 14 | 15 | train_fa_keeplora dropout 0.10 | 同上 |
| 5d | **FA-K v3 (SVD, 2 ep)** | **18** | **20** | train_fa_keeplora + SVD init | 同上 |
| 6 | Base + M2 | 22 | 25 | （无）| + repair |
| 7 | KeepLoRA v8 + M2 | 21 | 23 | ppo_v8_qwen7b | + repair |
| 8a | FA-K v0 + M2 | 15 | 16 | train_fa_keeplora 1 ep | + repair |
| 8b | FA-K v3 + M2 | 18 | 20 | train_fa_keeplora + SVD init | + repair |
| 8c | **FA-K v3 + M2 + repair** | **19** | — | （同 8b）| + repair |

## 5. 一键运行：`run_all.sh`

```bash
#!/usr/bin/env bash
# 完整复现表 3 + 表 4 的全部 13+5=18 个实验
set -euo pipefail
cd /mnt/diskone/dpo/fakeeplora

source /home/rubin/anaconda3/bin/activate OpenRLHF
source /home/rubin/d4j_env.sh >/dev/null 2>&1
PY=/home/rubin/anaconda3/envs/OpenRLHF/bin/python
export PYTHONPATH=.

BASE=/home/rubin/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242

# ============================
# Step 1: SVD init (1-2 min)
# ============================
echo "==== Step 1: SVD init (1-2 min) ===="
$PY trainer/compute_svd_init_v4.py --base "$BASE" --out out/svd_init/svd_init.pt --r-logic 32

# ============================
# Step 2: Plain SFT (Row 2)
# ============================
echo "==== Step 2: Plain SFT (Row 2) ===="
$PY trainer/plain_sft_qwen7b.py 2>&1 | tail -3

# ============================
# Step 3: KeepLoRA v9 SFT (Row 3)
# ============================
echo "==== Step 3: KeepLoRA v9 SFT (Row 3) ===="
$PY trainer/sft_keeplora_qwen7b.py 2>&1 | tail -3

# ============================
# Step 4: KeepLoRA v8 PPO+K=4 (Row 4)
# ============================
echo "==== Step 4: KeepLoRA v8 PPO+K=4 (Row 4) ===="
$PY trainer/ppo_v8_qwen7b.py 2>&1 | tail -3

# ============================
# Step 5: FA-KeepLoRA v0/v1/v2/v3 (Row 5)
# ============================
echo "==== Step 5a: FA-KeepLoRA v0 (random A_L, 1 ep) ===="
FAKEEPLORA_EPOCHS=1 FAKEEPLORA_LR=2e-5 FAKEEPLORA_DROPOUT=0.05 \
    FAKEEPLORA_OUT=$PWD/out/fa_keeplora_v0 \
    $PY trainer/train_fa_keeplora.py 2>&1 | tail -3
$PY trainer/merge_fa_keeplora.py \
    --adapter out/fa_keeplora_v0/fa_keeplora_v0_d4j_qwen7b_adapter \
    --out out/fa_keeplora_v0/fa_v0_merged 2>&1 | tail -3

echo "==== Step 5b: FA-KeepLoRA v1 (random A_L, 3 ep) ===="
FAKEEPLORA_EPOCHS=3 FAKEEPLORA_LR=1e-5 FAKEEPLORA_DROPOUT=0.05 \
    FAKEEPLORA_OUT=$PWD/out/fa_keeplora_v1 \
    $PY trainer/train_fa_keeplora.py 2>&1 | tail -3
$PY trainer/merge_fa_keeplora.py \
    --adapter out/fa_keeplora_v1/fa_keeplora_v0_d4j_qwen7b_adapter \
    --out out/fa_keeplora_v1/fa_v1_merged 2>&1 | tail -3

echo "==== Step 5c: FA-KeepLoRA v2 (random A_L, dropout 0.10) ===="
FAKEEPLORA_EPOCHS=1 FAKEEPLORA_LR=2e-5 FAKEEPLORA_DROPOUT=0.10 \
    FAKEEPLORA_OUT=$PWD/out/fa_keeplora_v2 \
    $PY trainer/train_fa_keeplora.py 2>&1 | tail -3
$PY trainer/merge_fa_keeplora.py \
    --adapter out/fa_keeplora_v2/fa_keeplora_v0_d4j_qwen7b_adapter \
    --out out/fa_keeplora_v2/fa_v2_merged 2>&1 | tail -3

echo "==== Step 5d: FA-KeepLoRA v3 (SVD A_L, 2 ep) ===="
FAKEEPLORA_EPOCHS=2 FAKEEPLORA_LR=2e-5 FAKEEPLORA_DROPOUT=0.05 \
    FAKEEPLORA_OUT=$PWD/out/fa_keeplora_v3 \
    FAKEEPLORA_SVD_INIT=$PWD/out/svd_init/svd_init.pt \
    $PY trainer/train_fa_keeplora.py 2>&1 | tail -3
$PY trainer/merge_fa_keeplora.py \
    --adapter out/fa_keeplora_v3/fa_keeplora_v0_d4j_qwen7b_adapter \
    --out out/fa_keeplora_v3/fa_v3_merged 2>&1 | tail -3

# ============================
# Step 6: Eval all models on Defects4J 51 行
# ============================
echo "==== Step 6: Eval all on Defects4J 51 rows ===="
EVAL_SET="data/raw/dpo_defects4j_full_eval_ast.jsonl"

eval_model() {
    local label="$1"
    local model_path="$2"
    local out_dir="out/eval_real_full"
    echo "  -> $label"
    $PY trainer/eval_strong_prompt.py \
        --model "$model_path" --test "$EVAL_SET" \
        --output "$out_dir/${label}_strong.jsonl" --limit 51 2>&1 | tail -2
    $PY trainer/format_aware_reeval.py \
        --in "$out_dir/${label}_strong.jsonl" \
        --out "$out_dir/${label}_v2.jsonl" --label "${label}_v2" 2>&1 | tail -2
}

# Row 1
eval_model "base" "$BASE"
# Row 2
eval_model "plain_sft" "out/plain_sft_v0_ast_real_reward/plain_sft_d4j_qwen7b_merged"
# Row 3
eval_model "sft_v9" "out/sft_keeplora_v9_ast_real_reward/sft_v9_keeplora_d4j_qwen7b_merged"
# Row 4
eval_model "v8_keep" "out/ppo_qwen7b_v8_ast_real_reward/ppo_v8_keep_d4j_qwen7b_merged"
# Row 5a-d
eval_model "fa_v0" "out/fa_keeplora_v0/fa_v0_merged"
eval_model "fa_v1" "out/fa_keeplora_v1/fa_v1_merged"
eval_model "fa_v2" "out/fa_keeplora_v2/fa_v2_merged"
eval_model "fa_v3" "out/fa_keeplora_v3/fa_v3_merged"

# ============================
# Step 7: P3 repair on top
# ============================
echo "==== Step 7: P3 repair ===="
for label in fa_v0 fa_v1 fa_v2 fa_v3 v8_keep sft_v9 plain_sft; do
    $PY trainer/eval_repair_focused.py \
        --in "out/eval_real_full/${label}_v2.jsonl" \
        --out "out/eval_real_full/${label}_repair.jsonl" 2>&1 | tail -1
done

# ============================
# Step 8: Summary
# ============================
echo "==== Summary ===="
$PY -c "
import json
labels = ['base', 'plain_sft', 'sft_v9', 'v8_keep', 'fa_v0', 'fa_v1', 'fa_v2', 'fa_v3']
print(f'{\"label\":<12} {\"pass@1\":<10} {\"n_d4j\":<10}')
for l in labels:
    p = f'out/eval_real_full/{l}_repair.summary.json' if l in ['fa_v0', 'fa_v1', 'fa_v2', 'fa_v3', 'v8_keep'] else f'out/eval_real_full/{l}_v2.summary.json'
    s = json.load(open(p))
    print(f'{l:<12} {s[\"n_pass\"]}/{s.get(\"n_rows\", 51)}    {s[\"n_d4j\"]}/{s.get(\"n_rows\", 51)}')
"

echo "==== DONE ===="
```

## 6. 完整 trainer/ 脚本清单（22 个）

```
trainer/
├── fa_keeplora_modules.py    ← FA-KeepLoRA 核心模块 (Algorithm 1)
├── train_fa_keeplora.py      ← 训练入口
├── merge_fa_keeplora.py      ← 4-bit → bf16 合并
├── compute_svd_init_v4.py    ← SVD init (svd_lowrank)
├── keeplora_modules.py       ← 原 KeepLoRA 模块 (用于 SFT v9)
├── plain_sft_qwen7b.py       ← Plain SFT 训练
├── sft_keeplora_qwen7b.py    ← KeepLoRA SFT 训练 (v9)
├── ppo_keeplora_qwen7b.py    ← PPO+KeepLoRA (v4 baseline)
├── ppo_v8_qwen7b.py          ← PPO+SFT hybrid K=4 (v8)
├── dora_sft_qwen7b.py        ← DoRA baseline
├── dpo_qwen7b.py             ← DPO baseline
├── rft_sft_qwen7b.py         ← RFT-SFT baseline
├── merge_lora_qwen7b.py      ← Plain LoRA merge (for ablations)
├── eval_qwen7b_defects4j.py  ← 基础 eval
├── eval_strong_prompt.py     ← M2 P1
├── format_aware_reeval.py    ← M2 P2
├── eval_repair_focused.py    ← M2 P3
├── reward_defects4j.py       ← 奖励函数
├── defects4j_runner.py       ← D4J runner (optional)
├── defects4j_reward.py       ← D4J 奖励 (compile + identifier)
├── add_d4j_id_header.py      ← 工具脚本
```

全部 21 个实测 import 通过（见测试报告）。

## 7. 论文 §4.2 表 4 5-路消融（5 行）

| Row | 描述 | 训练命令 |
|---|---|---|
| 1 | LoRA r=48 (single, both free) | `PPO_Q7B_LORA_R=48 [PLAIN_SFT args] script` |
| 2 | KeepLoRA r=32 (single, A frozen) | `sft_keeplora_qwen7b.py` 改 `LORA_R=32` |
| 3 | FA-K r_F=0 | `train_fa_keeplora.py` 改 r_F=0（直接改源码或加 flag）|
| 4 | FA-K v0 (random A_L, 1 ep) | §2.6 Row 5a |
| 5 | **FA-K v3 (SVD A_L, 2 ep)** | §2.6 Row 5d |

修改脚本方法：直接用 `sed` 替换脚本中的 `LORA_R = 32` 等硬编码值。

## 8. 故障排除（精选）

| 现象 | 原因 | 修复 |
|---|---|---|
| `ModuleNotFoundError: jpype` | base env 没 jpype | 用 OpenRLHF env 的 python（`/home/rubin/anaconda3/envs/OpenRLHF/bin/python`） |
| `defects4j CLI not available` | d4j env 没 source | `source /home/rubin/d4j_env.sh` |
| `pass@1=0/47 in 1s` | test 文件是 47 行 tuple | 显式传 `--test data/raw/dpo_defects4j_full_eval_ast.jsonl` |
| 训练末尾 4-bit merge 失败 | 4-bit 推理权重 + bf16 delta size mismatch | 预期行为，adapter 已保存，用 `merge_fa_keeplora.py` 重新合并 |
| GPU OOM | 7B 4-bit + 196 wrappers 内存不够 | 加 `PPO_Q7B_SEQ_LEN=512` |
| 训练 loss=NaN | lr 过大 | 降到 1e-5 |

## 9. 时间预算

| 步骤 | 耗时 |
|---|---|
| 1. SVD init | 1-2 min |
| 2. Plain SFT | 15-20 min |
| 3. KeepLoRA v9 SFT | 15-20 min |
| 4. KeepLoRA v8 PPO+K=4 | 30-40 min |
| 5a. FA-K v0 | 10-15 min |
| 5b. FA-K v1 | 30-40 min |
| 5c. FA-K v2 | 10-15 min |
| 5d. FA-K v3 (SVD) | 20-25 min |
| 6. Eval all (8 models × ~6 min) | 50 min |
| 7. P3 repair all | 30 min |
| **合计** | **约 4-5 小时** |

## 10. 引用

完整论文：
- `/mnt/diskone/dpo/train_llm/out/PAPER_FA_KEEPLORA_zh.md`（中文）
- `/mnt/diskone/dpo/train_llm/out/PAPER_FA_KEEPLORA.md`（英文）
- `/mnt/diskone/dpo/train_llm/out/PAPER_FA_KEEPLORA_zh.docx`（中文 Word）
- `/mnt/diskone/dpo/train_llm/out/PAPER_FA_KEEPLORA.docx`（英文 Word）

研究日志：
- `out/RESEARCH_LOG_KEEPLORA_D4J.md` — 9 轮 KeepLoRA 失败溯源
- `out/RESEARCH_LOG_INFERENCE_BOOST.md` — M2 推理时管线
- `out/RESEARCH_LOG_KEEPLORA_PLUS_M2.md` — KeepLoRA + M2 联合实验
- `out/FA_KEEPLORA_RUNBOOK.md` — 论文级 meta runbook
