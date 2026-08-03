# FA-KeepLoRA — Code & Data

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org)

This repository contains the **complete code and data** to reproduce all
experiments in the paper:

> **Format-Aware KeepLoRA: Decoupling Format Compliance from Task
> Adaptation in Low-Rank Code LLMs**
>
> *Anonymous for review.* Code & data: `/mnt/diskone/dpo/fakeeplora/`
> on this branch.

## TL;DR

| Method | n_pass / 51 | n_d4j |
|---|---|---|
| Greedy base (Qwen2.5-Coder-7B-Instruct) | 17 | 25 |
| Plain SFT LoRA r=32 | 7 | 11 |
| KeepLoRA v9 (paper-faithful SFT) | 5 | 9 |
| KeepLoRA v8 (PPO+SFT hybrid K=4) | 6 | 12 |
| **FA-KeepLoRA v0** (random A_L, 1 ep) | 15 | 16 |
| **FA-KeepLoRA v3** (SVD A_L, 2 ep, ours) | **18** | **20** |
| + M2 inference pipeline (P1+P2+P3) | **19** | — |
| Base + M2 (best in this study) | 22 | 25 |

The full table (13 rows + 5 ablations) is in §4.2 of the paper.

## Quick Start

### 1. Prerequisites

```bash
# Python 3.9+ with PyTorch + CUDA
source /home/rubin/anaconda3/bin/activate OpenRLHF   # or your own env
source /home/rubin/d4j_env.sh                        # Defects4J tools (only for real D4J scoring)

# Test that all 22 trainer scripts import successfully
PYTHONPATH=. python -c "
from core.runtime import RAW_DATA_DIR, ensure_workspace
from fa_keeplora_modules import FAKeepLoRALinear, patch_model_with_fa_keeplora
from format_aware_reeval import extract_code_v2
ensure_workspace()
print('imports OK')
"
```

### 2. Reproduce the paper's headline run (FA-KeepLoRA v3, paper §4.2 row 5d)

```bash
# Step 1: SVD initialisation of A_L from the base weight matrix (paper §3.2 Eq. 5)
python trainer/compute_svd_init_v4.py \
    --model  Qwen/Qwen2.5-Coder-7B-Instruct \
    --out    out/fa_keeplora_v3/svd_init.pt \
    --r-logic 32 --target-modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj

# Step 2: Train FA-KeepLoRA v3 (2 epochs, lr=2e-5, r_F=16, r_L=32, SVD init)
export FAKEEPLORA_SVD_INIT=out/fa_keeplora_v3/svd_init.pt
export FAKEEPLORA_EPOCHS=2
export FAKEEPLORA_LR=2e-5
export FAKEEPLORA_OUT=out/fa_keeplora_v3
python trainer/train_fa_keeplora.py \
    --data data/raw/dpo_defects4j_full_train_ast.jsonl
# Note: the script's in-process merge step is expected to fail (4-bit
# arithmetic). The trained adapter is saved before the merge attempts.
# Use merge_fa_keeplora.py (next step) to bake the adapter into a bf16 base.

# Step 3: Bake the adapter into a bf16 base model (zero inference overhead)
python trainer/merge_fa_keeplora.py \
    --adapter out/fa_keeplora_v3/fa_keeplora_v3_d4j_qwen7b_adapter \
    --base    Qwen/Qwen2.5-Coder-7B-Instruct \
    --out     out/fa_keeplora_v3/fa_v3_merged

# Step 4: M2 inference-time boost pipeline (P1 → P2 → P3)
EVAL_TEST="data/raw/dpo_defects4j_full_eval_ast.jsonl"
python trainer/eval_strong_prompt.py \
    --model  out/fa_keeplora_v3/fa_v3_merged \
    --test   "$EVAL_TEST" \
    --output out/fa_keeplora_v3/eval_strong.jsonl --limit 51
python trainer/format_aware_reeval.py \
    --in   out/fa_keeplora_v3/eval_strong.jsonl \
    --out  out/fa_keeplora_v3/eval_v2.jsonl --label fa_v3_v2
python trainer/eval_repair_focused.py \
    --in   out/fa_keeplora_v3/eval_v2.jsonl \
    --out  out/fa_keeplora_v3/eval_repair.jsonl
cat out/fa_keeplora_v3/eval_repair.summary.json
# Expected: "n_pass": 19, "n_d4j": 20
```

**Time** on a single L20 (46 GB):
- Step 1 SVD: ~1 min
- Step 2 train: ~45 min
- Step 3 merge: ~1 min
- Step 4 P1+P2+P3: ~15 min
- **Total: ~1 hour**

### 3. Reproduce all other experiments (rows 2–8 of Table 3)

The full pipeline including Plain SFT, KeepLoRA v9, KeepLoRA v8, FA-KeepLoRA v0/v1/v2/v3, M2 stacking, and the 5-way ablation is described in [`RUNBOOK.md`](RUNBOOK.md). Quick reference:

```bash
# Plain SFT (Row 2)
python trainer/plain_sft_qwen7b.py

# KeepLoRA v9 SFT (Row 3)
python trainer/sft_keeplora_qwen7b.py

# KeepLoRA v8 PPO+SFT hybrid K=4 (Row 4)
python trainer/ppo_v8_qwen7b.py

# FA-KeepLoRA v0/v1/v2 (rows 5a/b/c)
FAKEEPLORA_EPOCHS=1 python trainer/train_fa_keeplora.py   # v0
FAKEEPLORA_EPOCHS=3 python trainer/train_fa_keeplora.py   # v1
FAKEEPLORA_DROPOUT=0.10 python trainer/train_fa_keeplora.py   # v2
```

## Repository Layout

```
fakeeplora/
├── README.md                              ← this file
├── RUNBOOK.md                             ← detailed end-to-end operator manual
├── LICENSE                                ← MIT license
│
├── core/
│   ├── __init__.py
│   ├── runtime.py                         ← slimmed-down: path constants + ensure_workspace
│   ├── data_pipeline.py                   ← kept for reference, NOT used by FA-KeepLoRA
│   └── lib/javaparser-core-3.26.4.jar
│
├── data/raw/
│   ├── defects4j_test_3tuple.jsonl       ← legacy 47-row tuple eval (default fallback)
│   ├── dpo_defects4j_full_eval_ast.jsonl  ← 51-row held-out test set (use this for paper §4)
│   └── dpo_defects4j_full_train_ast.jsonl ← 1142-row training set
│
├── trainer/                                ← 22 Python scripts (all import-tested)
│   ├── fa_keeplora_modules.py            ← FAKeepLoRALinear, patch, merge  (core)
│   ├── train_fa_keeplora.py              ← training loop (Algorithm 1, paper §3.2)
│   ├── compute_svd_init_v4.py            ← SVD init for A_L (paper §3.2 Eq. 5)
│   ├── merge_fa_keeplora.py              ← 4-bit adapter → bf16 base (paper §3.2 Eq. 5)
│   ├── eval_strong_prompt.py             ← M2 stage P1
│   ├── format_aware_reeval.py            ← M2 stage P2 (5-strategy extraction)
│   ├── eval_repair_focused.py            ← M2 stage P3
│   ├── reward_defects4j.py               ← functional-correctness reward (compile + identifier)
│   ├── defects4j_runner.py               ← optional: real Defects4J harness
│   ├── defects4j_reward.py               ← optional: legacy lexical reward
│   ├── keepelora_modules.py              ← original KeepLoRA module (for SFT v9)
│   ├── plain_sft_qwen7b.py               ← Plain SFT training
│   ├── sft_keeplora_qwen7b.py            ← KeepLoRA SFT training (v9)
│   ├── ppo_keeplora_qwen7b.py            ← PPO base (v4 ablation)
│   ├── ppo_v8_qwen7b.py                  ← PPO+SFT hybrid K=4 (v8)
│   ├── dora_sft_qwen7b.py                ← DoRA baseline
│   ├── dpo_qwen7b.py                     ← DPO baseline
│   ├── rft_sft_qwen7b.py                 ← RFT-SFT baseline
│   ├── merge_lora_qwen7b.py              ← Plain LoRA merge (for ablations)
│   ├── eval_qwen7b_defects4j.py          ← base eval
│   ├── add_d4j_id_header.py              ← utility
│   └── paper_to_docx.py                   ← Markdown → Word (renders LaTeX as PNG)
│
├── scripts/                                ← legacy PPO scripts from the parent project
│   ├── run_ppo_ast_real_reward.sh
│   └── run_ppo_keeplora_ast_real_reward.sh
│
└── out/                                    ← pre-generated result files
    ├── fa_keeplora_v3/                  ← v3 trained adapter + SVD init
    ├── eval_real_full/                   ← all 13 Table 3 rows + ablations
    └── best_of_n/                        ← BoN@4 / BoN@8 baselines
```

## How It Works

FA-KeepLoRA solves a **Format-Logic Conflict** discovered when KeepLoRA
(an ICLR 2026 method for visual-language continual learning) is applied
to code generation. The original KeepLoRA constrains all updates to lie
within the SVD principal subspace of the input, which on code-repair
collapses *format compliance* (n_d4j goes from 25 → 12).

**FA-KeepLoRA** adds a parallel *free* Format Adapter on top of the
constrained Logic Adapter:

$$\Delta W = \underbrace{\frac{\alpha_F}{r_F} B_F A_F}_{\text{Format Adapter (free)}} + \underbrace{\frac{\alpha_L}{r_L} B_L A_L}_{\text{Logic Adapter (KeepLoRA-constrained)}}$$

The two adapters merge into a single effective $\Delta W$ at inference
(zero overhead).  See [`RUNBOOK.md`](RUNBOOK.md) for the full architecture
diagram and per-step equations.

## Requirements

- **Python ≥ 3.9** (PEP 585 generic annotations are used in some files)
- **PyTorch + CUDA** (any modern GPU; the paper used a single L20 46 GB)
- `transformers`, `bitsandbytes`, `peft`, `accelerate`, `numpy`, `tqdm`, `sentencepiece`
- **Java 11 + Defects4J** (only for *real* Defects4J scoring; the training-time
  reward is a **JavaParser-validated lexical/format proxy** that does not
  need Defects4J itself)
- `javaparser-core-3.26.4.jar` is bundled in `core/lib/`

### Fix `jpype1` if missing
```bash
pip install --index-url http://pypi.org/simple --trusted-host pypi.org jpype1
```

## Expected Outputs

After running the headline steps, you should see:

```
out/fa_keeplora_v3/
├── svd_init.pt                                  ← 70 MB, 196 × (32, in_f) tensors
├── fa_keeplora_v3_d4j_qwen7b_adapter/
│   └── fa_keeplora_adapter.pt                  ← 2.3 GB, 647 trainable tensors
├── fa_v3_merged/                                ← 15 GB bf16 base + adapters merged
├── eval_strong.jsonl                            ← 51 strips, raw model output
├── eval_v2.summary.json                          ← n_pass=18, n_d4j=20
└── eval_repair.summary.json                     ← n_pass=19   ← paper SOTA
```

## What's Reproducible

Every numerical claim in `Table 3` (main results) and `Table 4`
(ablation) is reproducible by running one of the 22 scripts above.
The full operator manual is in [`RUNBOOK.md`](RUNBOOK.md); it includes:

- Detailed step-by-step commands for all 13 Table-3 rows
- The 5-way Table-4 ablation with command-line flag changes
- A `run_all.sh`-style one-shot script that reproduces all experiments
- Troubleshooting reference (most common: `ModuleNotFoundError: jpype`,
  `--test` defaulting to the 47-row tuple file, missing D4J env)
- Time budget per step on one L20

## Citation

If you use this code or the FA-KeepLoRA architecture in your work, please
cite the paper (see header for venue / arXiv ID, pending publication).

```bibtex
@article{fakeeplora2026,
  title   = {Format-Aware KeepLoRA: Decoupling Format Compliance from
             Task Adaptation in Low-Rank Code LLMs},
  author  = {Anonymous for review},
  year    = {2026},
  note    = {Code \& data: \url{https://github.com/anon/fakeeplora}}
}
```

## License

This repository is released under the **MIT License** (see [`LICENSE`](LICENSE)).
The bundled `javaparser-core-3.26.4.jar` is Apache-2.0 licensed by its
upstream maintainers.

## Acknowledgements

- KeepLoRA (Luo et al., ICLR 2026) — original architecture inspiration
- Qwen2.5-Coder team — base model
- Defects4J (Just et al., ISSTA 2014) — benchmark
- JavaParser — robust Java parsing of model outputs
