#!/usr/bin/env bash
# FA-KeepLoRA v3 + M2 — end-to-end reproduction script.
#
# Reproduces the paper's headline 19/51 result on the 51-row Defects4J
# held-out test set, starting from a vanilla Qwen2.5-Coder-7B-Instruct.
#
# Time on a single L20 (46 GB): ~1 hour.
#   Step 1 (SVD init):         ~1 min
#   Step 2 (train FA-K v3):    ~45 min
#   Step 3 (merge to bf16):    ~1 min
#   Step 4 (M2 P1+P2+P3):     ~15 min
#
# Usage:
#   cd /mnt/diskone/dpo/fakeeplora
#   bash run_all.sh
#
# Side effects:
#   - writes the trained adapter to  out/fa_keeplora_v3/...
#   - writes the merged bf16 model to out/fa_keeplora_v3/fa_v3_merged/ (~15 GB)
#   - writes eval jsonls to        out/eval_real_full/fa_v3_*.jsonl
#   - final result: out/eval_real_full/fa_v3_repair.summary.json  → n_pass=19

set -euo pipefail

# ---------------------------------------------------------------------------
# 0. Environment
# ---------------------------------------------------------------------------
# Adapt these to your own setup if you do not use the same paths.
cd "$(dirname "$0")"

source ${PROJECT_ROOT:-/path/to/fakeeplora}/anaconda3/bin/activate OpenRLHF
source ${PROJECT_ROOT:-/path/to/fakeeplora}/d4j_env.sh >/dev/null 2>&1

PYTHONPATH="$(pwd)"
PY=${PROJECT_ROOT:-/path/to/fakeeplora}/anaconda3/envs/OpenRLHF/bin/python
export PYTHONPATH

BASE=${HF_HOME:-~/.cache/huggingface}/hub/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242
EVAL_TEST=data/raw/dpo_defects4j_full_eval_ast.jsonl
TRAIN_DATA=data/raw/dpo_defects4j_full_train_ast.jsonl

mkdir -p out/eval_real_full

PY="$PY"  # alias for python

# ---------------------------------------------------------------------------
# 1. SVD initialisation of A_L from the base weight matrix
# ---------------------------------------------------------------------------
echo "==== Step 1: SVD init of A_L (paper §3.2, Eq. 5) ===="
$PY trainer/compute_svd_init_v4.py \
    --base    "$BASE" \
    --out      out/fa_keeplora_v3/svd_init.pt \
    --r-logic  32

# ---------------------------------------------------------------------------
# 2. Train FA-KeepLoRA v3 (2 epochs, lr=2e-5, SVD init)
# ---------------------------------------------------------------------------
echo "==== Step 2: Train FA-KeepLoRA v3 (paper §3.2, §4.2) ===="
FAKEEPLORA_EPOCHS=2 \
FAKEEPLORA_LR=2e-5 \
FAKEEPLORA_DROPOUT=0.05 \
FAKEEPLORA_OUT=out/fa_keeplora_v3 \
FAKEEPLORA_SVD_INIT=out/fa_keeplora_v3/svd_init.pt \
$PY trainer/train_fa_keeplora.py \
    --data "$TRAIN_DATA" \
    --out  out/fa_keeplora_v3 2>&1 | tail -10
# Note: the in-process merge step is expected to fail for 4-bit bases.
# The adapter is saved to out/fa_keeplora_v3/fa_keeplora_v0_d4j_qwen7b_adapter/
# before the merge attempt — that is the corrected name; the contents are v3.

# ---------------------------------------------------------------------------
# 3. Bake the adapter into a fresh bf16 base (zero inference overhead)
# ---------------------------------------------------------------------------
echo "==== Step 3: Bake adapter into bf16 base (paper §3.2, Eq. 5) ===="
$PY trainer/merge_fa_keeplora.py \
    --adapter out/fa_keeplora_v3/fa_keeplora_v0_d4j_qwen7b_adapter \
    --base    "$BASE" \
    --out     out/fa_keeplora_v3/fa_v3_merged 2>&1 | tail -10

# ---------------------------------------------------------------------------
# 4. M2 inference-time boost pipeline (P1 → P2 → P3)
# ---------------------------------------------------------------------------
echo "==== Step 4a: P1 strong prompt ===="
$PY trainer/eval_strong_prompt.py \
    --model  out/fa_keeplora_v3/fa_v3_merged \
    --test   "$EVAL_TEST" \
    --output out/eval_real_full/fa_v3_strong.jsonl --limit 51 2>&1 | tail -3

echo "==== Step 4b: P2 v2 extraction + D4J scoring ===="
$PY trainer/format_aware_reeval.py \
    --in    out/eval_real_full/fa_v3_strong.jsonl \
    --out   out/eval_real_full/fa_v3_v2.jsonl \
    --label fa_v3_v2 2>&1 | tail -3

echo "==== Step 4c: P3 targeted re-prompt ===="
$PY trainer/eval_repair_focused.py \
    --in    out/eval_real_full/fa_v3_v2.jsonl \
    --out   out/eval_real_full/fa_v3_repair.jsonl 2>&1 | tail -3

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo "==== Final result ===="
cat out/eval_real_full/fa_v3_repair.summary.json

echo
echo "==== DONE ===="
echo "Paper headline number: 19/51 (FA-KeepLoRA v3 + M2 + repair)"
echo "See README.md § TL;DR and § Quick Start for context."
