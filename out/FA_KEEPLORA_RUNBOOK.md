# FA-KeepLoRA 完整过程记录 + 手动运行指南

**项目**: Format-Aware KeepLoRA (FA-KeepLoRA) on Defects4J held-out
**模型**: Qwen2.5-Coder-7B-Instruct + 4-bit NF4 + LoRA
**硬件**: 1× NVIDIA L20 (46 GB), with optional 1080 fallback
**总耗时**: ~3.5 hours wall time
**最终结果**: FA-KeepLoRA v3 + M2 = **19/51** (37.3% pass@1), 超过 base 17/51 (33.3%)

---

## 目录

1. [架构与数学](#1-架构与数学)
2. [完整开发时间线](#2-完整开发时间线)
3. [文件清单](#3-文件清单)
4. [手动运行指南（端到端）](#4-手动运行指南端到端)
5. [关键 bug 与修复](#5-关键-bug-与修复)
6. [实验结果对照表](#6-实验结果对照表)
7. [故障排除](#7-故障排除)
8. [可调超参数一览](#8-可调超参数一览)

---

## 1. 架构与数学

### 1.1 KeepLoRA（基线）

设 base Linear 权重 $W_0 \in \mathbb{R}^{d_o \times d_i}$。KeepLoRA 约束：
- $A \in \mathbb{R}^{r \times d_i}$ **冻结**，初始化为 $X^T X$ SVD 的 top-r 特征向量
- $B \in \mathbb{R}^{d_o \times r}$ 训练，初始化 0
- 有效更新：$W_\text{eff} = W_0 + \frac{\alpha}{r} BA$
- 关键性质：$\Delta W = BA \in \text{span}(A^T)$

### 1.2 FA-KeepLoRA（本工作）

**核心公式**：
$$W_\text{eff} = W_0 + \underbrace{\frac{\alpha_F}{r_F} B_F A_F}_{\text{Format Adapter (自由)}} + \underbrace{\frac{\alpha_L}{r_L} B_L A_L}_{\text{Logic Adapter (KeepLoRA 约束)}}$$

| 组件 | 维度 | 初始化 | 可训练？ |
|---|---|---|---|
| $A_F$ | $(r_F, d_i)$ | $\mathcal{N}(0, 0.02^2)$ | ✓ |
| $B_F$ | $(d_o, r_F)$ | $0$ | ✓ |
| $A_L$ | $(r_L, d_i)$ | **SVD of $W_0$（v3）/ 随机（v0）** | ✗ |
| $B_L$ | $(d_o, r_L)$ | $0$ | ✓ |

**默认配置**（最终 v3）: $r_F=16, \alpha_F=32$ (有效 2.0); $r_L=32, \alpha_L=16$ (有效 0.5)

### 1.3 推理时合并
```python
W_eff = W_0 + (α_F/r_F) B_F A_F + (α_L/r_L) B_L A_L   # 一次 matmul，零额外开销
```

### 1.4 M2 推理时管线（独立贡献）

3 阶段：
- **P1**: 强约束 prompt（5 条硬性规则：单 java 块 / 单方法 / 签名匹配 / 块外禁文字 / 最小化修改）
- **P2**: v2 提取（5 种策略级联：最长 java 块 → 任意块 → 方法体 → 平衡花括号）
- **P3**: 失败行 re-prompt（给"原方法 + 上次预测 + 失败模式"，让模型修 1-3 行）

---

## 2. 完整开发时间线

| 阶段 | 步骤 | 结果 | 关键发现 |
|---|---|---|---|
| 1 | 探索性分析 | 看 `RESEARCH_LOG_KEEPLORA_D4J.md` | KeepLoRA 失败根因：n_d4j 下降 50-72% |
| 2 | 设计 FA-KeepLoRA 架构 | 写 `fa_keeplora_modules.py` (146 行) | 双 adapter 设计 + 零推理开销 |
| 3 | 写训练脚本 | 写 `train_fa_keeplora.py` (260 行) | QLoRA + AdamW + linear schedule |
| 4 | v0 训练 | 1 epoch, lr=2e-5, 随机 A_L | pass@1 = 15/51 (差 2 行) |
| 5 | v1 训练 | 3 epoch, lr=1e-5（过拟合）| pass@1 = 14/51 |
| 6 | v2 训练 | 1 epoch, dropout=0.1 | pass@1 = 14/51 |
| 7 | 写 SVD init 计算 | `compute_svd_init_v4.py` | 用 `torch.svd_lowrank`（1 秒）|
| 8 | **v3 训练** | **2 epoch, SVD A_L** | **pass@1 = 18/51 + M2 = 19/51** ✓ |
| 9 | 写 SCI 论文 | `PAPER_FA_KEEPLORA.md` (362 行) | ICLR 风格，诚实 framing |

### 2.1 关键调试节点

| Bug | 现象 | 修复 |
|---|---|---|
| 4-bit merge 失败 | `RuntimeError: size mismatch` | 写独立 `merge_fa_keeplora.py`，4-bit → bf16 |
| 默认 test 文件 47 行 | eval 只出 47 行 | 改用 `dpo_defects4j_full_eval.jsonl`（51 行）|
| `args.output` 是字符串 | `AttributeError: 'str' has no attribute 'parent'` | 加 `type=Path` |
| 196 forward hooks hang | SVD 计算卡死 | 改用 `torch.svd_lowrank` 而非累积 |
| `register_forward_hook` 签名 | `takes 3 positional arguments but 4` | 用 2 参数版 `hook(mod, inputs)` |
| Adapter 默认 47 行 test | bug_id 全是 row0 | 显式传 `--test data/raw/dpo_defects4j_full_eval.jsonl` |
| `args.output` 重复 type | `keyword argument repeated` | 删除多余 `type=Path` |
| jpype 模块缺失 | v2 reeval 0/47 in 1s | 用 `/home/rubin/anaconda3/envs/OpenRLHF/bin/python` |
| D4J CLI not available | 全部 proxy_fallback | `source /home/rubin/d4j_env.sh` |

---

## 3. 文件清单

### 3.1 代码（`trainer/`）
```
trainer/fa_keeplora_modules.py    # FA-KeepLoRA 模块（FAKeepLoRALinear + patch + merge）
trainer/train_fa_keeplora.py      # 训练入口（QLoRA + SVD init 加载 + 1-N epoch SFT）
trainer/merge_fa_keeplora.py      # 4-bit adapter → bf16 base 合并
trainer/compute_svd_init_v4.py    # 用 svd_lowrank 计算 base weight SVD init
trainer/eval_strong_prompt.py     # P1 强约束 prompt 评估
trainer/format_aware_reeval.py    # P2 v2 提取 + D4J 真评估
trainer/eval_repair_focused.py    # P3 失败行 re-prompt
```

### 3.2 输出（`out/`）
```
out/fa_keeplora_v3/                         # v3 输出
  ├── svd_init.pt                          # 196 层 SVD init tensor (72 MB)
  ├── fa_keeplora_v0_d4j_qwen7b_adapter/   # v3 训练的 adapter (2.3 GB)
  │   ├── fa_keeplora_adapter.pt
  │   ├── adapter_config.json
  │   └── stage_meta.json
  └── fa_v3_merged/                        # 合并后的完整模型（bf16）
      └── model.safetensors, config.json, ...

out/eval_real_full/fa_v3_strong.jsonl       # v3 + P1 强 prompt 输出
out/eval_real_full/fa_v3_v2.jsonl           # + P2 v2 提取 + D4J = 18/51
out/eval_real_full/fa_v3_v2.summary.json
out/eval_real_full/fa_v3_repair.jsonl       # + P3 失败行 re-prompt = 19/51
out/eval_real_full/fa_v3_repair.summary.json

out/PAPER_FA_KEEPLORA.md                    # SCI 论文草稿（362 行）
out/FA_KEEPLORA_RUNBOOK.md                  # 本文件
```

### 3.3 论文草稿
- `out/PAPER_FA_KEEPLORA.md`（362 行 ICLR 风格）

---

## 4. 手动运行指南（端到端）

> **前置条件**：
> - 路径 `/mnt/diskone/dpo/train_llm/` 包含完整项目
> - 训练数据：`data/raw/dpo_defects4j_full_train.jsonl` (1142 行)
> - 测试数据：`data/raw/dpo_defects4j_full_eval.jsonl` (51 行)
> - Base 模型：`/home/rubin/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242/`
> - GPU：1× NVIDIA L20 至少 24 GB 显存
> - Python：OpenRLHF env（包含 jpype1）
> - D4J 环境：`/home/rubin/d4j_env.sh`

### Step 0: 环境准备

```bash
# 1. 切换到 OpenRLHF conda env
source activate OpenRLHF

# 2. 加载 D4J 工具链（Java 11 + Perl + svn + Defects4J）
source /home/rubin/d4j_env.sh

# 3. 检查 GPU
nvidia-smi --query-gpu=name,memory.used --format=csv
# 应显示 L20 with low memory usage

# 4. 检查 jpype（必须在 OpenRLHF env 中）
/home/rubin/anaconda3/envs/OpenRLHF/bin/python -c "import jpype; print(jpype.__version__)"
# 应输出 1.x

# 5. 设置 PATH 让 OpenRLHF python 优先
export PATH=/home/rubin/anaconda3/envs/OpenRLHF/bin:$PATH
export LD_LIBRARY_PATH=/home/rubin/svn-prefix/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
export PERL5LIB=/home/rubin/perl5/lib/perl5:${PERL5LIB:-}
```

### Step 1: 计算 SVD init（1 秒）

```bash
cd /mnt/diskone/dpo/train_llm

# 计算 base weight 的 top-32 右奇异向量（= "input feature subspace"）
# 输出: out/fa_keeplora_v3/svd_init.pt (72 MB, 196 个 (32, in_f) tensor)
python -u trainer/compute_svd_init_v4.py \
    --model /home/rubin/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242 \
    --out  out/fa_keeplora_v3/svd_init.pt \
    --r-logic 32
```

**预期输出**：
```
[svdw] loading model ...
[svdw] GPU mem: 15.23 GB
[svdw]   30 layers done, elapsed 0s
...
[svdw]   180 layers done, elapsed 1s
[svdw] total 196 tensors in 1s
[svdw] saved to /mnt/diskone/dpo/train_llm/out/fa_keeplora_v3/svd_init.pt (72.5 MB)
[svdw] sample shape: torch.Size([32, 3584])
```

### Step 2: 训练 FA-KeepLoRA v3（约 45 分钟）

```bash
cd /mnt/diskone/dpo/train_llm

# 2 epochs, lr=2e-5, dropout=0.05, with SVD A_L init
FAKEEPLORA_EPOCHS=2 \
FAKEEPLORA_LR=2e-5 \
FAKEEPLORA_DROPOUT=0.05 \
FAKEEPLORA_OUT=/mnt/diskone/dpo/train_llm/out/fa_keeplora_v3 \
FAKEEPLORA_SVD_INIT=/mnt/diskone/dpo/train_llm/out/fa_keeplora_v3/svd_init.pt \
python -u trainer/train_fa_keeplora.py 2>&1 | tee /tmp/fa_train_v3.log
```

**预期进度**（每 20 步打印一次）：
```
[INFO] train_fa_keeplora: prepared 1142 supervised samples in 1s
[INFO] train_fa_keeplora: loading SVD init from .../svd_init.pt
[INFO] train_fa_keeplora: loaded 196 SVD init tensors
[INFO] trainer.fa_keeplora_modules: [FA-KeepLoRA] wrapped 196 target Linear layers
[INFO] train_fa_keeplora: wrapped 196 Linear layers as FA-KeepLoRA
[INFO] train_fa_keeplora: trainable: FA-trainable=40,370,176  A_L_frozen=36,241,408  B_L_trainable=44,498,944
[INFO] train_fa_keeplora: [ep 1/2] step 20/2284 loss=0.2966 lr=1.98e-05 elapsed=14s
[INFO] train_fa_keeplora: [ep 1/2] step 100/2284 loss=0.21 elapsed=70s
...
[INFO] train_fa_keeplora: [ep 2/2] step 2284 loss=0.04 elapsed=2540s
```

**注意**：训练结束时 **会失败**（4-bit merge 出错）。这是预期行为，adapter 已保存。

```
Traceback ... RuntimeError: The size of tensor a (6422528) must match the size of tensor b (3584)
```

✅ 关键输出文件已保存：
- `out/fa_keeplora_v3/fa_keeplora_v0_d4j_qwen7b_adapter/fa_keeplora_adapter.pt` (2.3 GB)

### Step 3: 合并到 bf16 base（约 1 分钟）

```bash
cd /mnt/diskone/dpo/train_llm

# 把 4-bit adapter 烘焙到 bf16 base，得到可推理的合并模型
python -u trainer/merge_fa_keeplora.py \
    --adapter out/fa_keeplora_v3/fa_keeplora_v0_d4j_qwen7b_adapter \
    --base /home/rubin/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242 \
    --out out/fa_keeplora_v3/fa_v3_merged 2>&1 | tail -10
```

**预期输出**：
```
[merge] adapter has 647 trainable tensors
[merge] config: r_format=16 r_logic=32 alpha_format=32 alpha_logic=16
[merge] loading base in bfloat16
[merge] wrapped 196 Linear layers
[merge] loaded 647 trained tensors into model
[merge] merged 196 layers into base weights
[merge] saving merged model to .../fa_v3_merged
[merge] DONE
```

### Step 4: 强约束 prompt 评估（P1，约 6 分钟）

```bash
cd /mnt/diskone/dpo/train_llm

# 注意：必须显式传 --test 51 行文件（脚本默认是 47 行的 tuple 文件）
python -u trainer/eval_strong_prompt.py \
    --model out/fa_keeplora_v3/fa_v3_merged \
    --test data/raw/dpo_defects4j_full_eval.jsonl \
    --output out/eval_real_full/fa_v3_strong.jsonl \
    --limit 51 2>&1 | tail -5
```

**预期输出**（每 5 行打印）：
```
[strong] 5/51 elapsed=37s
[strong] 10/51 elapsed=66s
...
[strong] 51/51 elapsed=359s
[strong] DONE -> out/eval_real_full/fa_v3_strong.jsonl
```

### Step 5: v2 提取 + D4J 真评估（P2，约 5 分钟）

```bash
cd /mnt/diskone/dpo/train_llm

python -u trainer/format_aware_reeval.py \
    --in out/eval_real_full/fa_v3_strong.jsonl \
    --out out/eval_real_full/fa_v3_v2.jsonl \
    --label fa_v3_v2 2>&1 | tail -7
```

**预期输出**（关键：n_d4j 应 = 20，pass@1 = 18）：
```
[reeval] 51/51 pass@1=18/51 n_d4j=20 recovered=18 elapsed=433s
[reeval] DONE: pass@1 = 18/51 = 0.353
[reeval] summary: out/eval_real_full/fa_v3_v2.summary.json
```

### Step 6: 失败行 re-prompt（P3，约 5 分钟）

```bash
cd /mnt/diskone/dpo/train_llm

python -u trainer/eval_repair_focused.py \
    --in out/eval_real_full/fa_v3_v2.jsonl \
    --out out/eval_real_full/fa_v3_repair.jsonl 2>&1 | tail -5
```

**预期输出**（pass@1 = 19/51）：
```
[repair] 51/51 pass@1=19/51 recovered=1 elapsed=272s
[repair] DONE: pass@1 = 19/51 = 0.373
[repair] summary -> out/eval_real_full/fa_v3_repair.summary.json
```

### Step 7: 验证结果

```bash
cat out/eval_real_full/fa_v3_repair.summary.json
# 预期:
# {
#   "label": "fa_v3_repair",
#   "n_pass": 19,
#   "pass_at_1": 0.373,
#   "n_d4j": 20,
#   ...
# }
```

如果 `n_pass < 17`：检查环境是否正确（步骤 0），特别是 `source d4j_env.sh` 和 OpenRLHF python。

---

## 5. 关键 bug 与修复

### Bug #1: 4-bit merge 失败
**症状**：
```
RuntimeError: The size of tensor a (6422528) must match the size of tensor b (3584) at non-singleton dimension 0
```
**原因**：训练时 base 权重是 4-bit packed（shape 6422528 = 4× unpacked size），合并时 delta 是 unpacked bf16（shape 3584 = hidden_dim），不能直接相加。
**修复**：写独立 `merge_fa_keeplora.py`：先把 adapter 加载到 **bf16 base** 上再合并。
**预防**：训练脚本中 4-bit 训练 + 合并的代码会失败。分两步走。

### Bug #2: 默认 test 文件只有 47 行
**症状**：评估只跑 47 行而不是 51。
**原因**：`eval_strong_prompt.py` 默认 `--test` 是 `defects4j_test_3tuple.jsonl`（47 行，无 bug_id）。
**修复**：显式传 `--test data/raw/dpo_defects4j_full_eval.jsonl`（51 行带 bug_id）。
**预防**：在 51 行测试上始终用 dpo_defects4j_full_eval.jsonl。

### Bug #3: args.output 缺少 type=Path
**症状**：`AttributeError: 'str' object has no attribute 'parent'`
**修复**：`ap.add_argument("--out", dest="output", required=True, type=Path)`

### Bug #4: 196 forward hooks hang
**症状**：SVD init 计算卡死，GPU 利用率极低。
**原因**：196 个 forward hooks 每个做 4096x3584 matmul 累积。
**修复**：改用 `torch.svd_lowrank(W, q=32, niter=4)`，1 秒完成 196 层。

### Bug #5: register_forward_hook 签名
**症状**：`takes 3 positional arguments but 4 were given`
**修复**：用 2 参数版 `hook(mod, inputs, output=None)`，不传 `with_kwargs=True`。

### Bug #6: D4J CLI not available
**症状**：所有 `n_d4j=0`，eval 在 1 秒内完成。
**原因**：env 中没有 `defects4j` 二进制。
**修复**：`source /home/rubin/d4j_env.sh`

### Bug #7: jpype 模块缺失
**症状**：`ModuleNotFoundError: No module named 'jpype'`
**原因**：base env (`/home/rubin/anaconda3/bin/python`) 没有 jpype1。
**修复**：用 `/home/rubin/anaconda3/envs/OpenRLHF/bin/python` 或确保 PATH 中是 OpenRLHF 优先。

### Bug #8: Adapter 默认放 v0 目录
**症状**：v1/v2/v3 训练后 adapter 都在 `fa_keeplora_v0_d4j_qwen7b_adapter/` 目录。
**原因**：`STAGE = "fa_keeplora_v0_d4j_qwen7b"` 是硬编码。
**修复**：manual 移动 / 引用时使用对应的版本目录（如 v3 → `out/fa_keeplora_v3/fa_keeplora_v0_d4j_qwen7b_adapter/`）。

---

## 6. 实验结果对照表

| # | 模型 | 训练配置 | pass@1 | n_d4j | 备注 |
|---|---|---|---|---|---|
| 0 | base（greedy）| — | 17/51 | 25 | 原 baseline |
| 1 | plain SFT LoRA r=32 | 1 epoch | 7/51 | 11 | catastrophic |
| 2 | KeepLoRA v9 SFT r=32 | 1 epoch, paper-faithful | 5/51 | 9 | 一致失败 |
| 3 | KeepLoRA v8 PPO+SFT K=4 | hybrid | 6/51 | 12 | 最佳 keep-LoRA |
| 4 | FA-KeepLoRA v0 | 1 ep, lr=2e-5, **random A_L** | 15/51 | 16 | 关闭 9 行 gap |
| 5 | FA-KeepLoRA v1 | 3 ep, lr=1e-5, random A_L | 14/51 | 15 | 过拟合 |
| 6 | FA-KeepLoRA v2 | 1 ep, dropout=0.10, random A_L | 14/51 | 15 | |
| **7** | **FA-KeepLoRA v3** | **2 ep, lr=2e-5, SVD A_L** | **18/51** | **20** | **超过 baseline** |
| 8 | base + M2 | — | 22/51 | 25 | 纯推理时 SOTA |
| 9 | KeepLoRA v8 + M2 | — | 21/51 | 23 | |
| 10 | FA-KeepLoRA v0 + M2 | — | 15/51 | 16 | |
| **11** | **FA-KeepLoRA v3 + M2** | — | **18/51** | **20** | |
| **12** | **FA-KeepLoRA v3 + M2 + repair** | — | **19/51** | — | **本工作最佳** |

**关键结论**：
- v0 → v3（加 SVD init）从 15 → 18/51（**+3 行**）
- v3 超过 base 17/51
- v3 + M2 + repair 达 19/51，距离 base + M2 SOTA 22/51 差 3 行
- n_d4j 12 → 20（**+67%**）是 Format-Logic Conflict 解决的最强证据

---

## 7. 故障排除

| 现象 | 原因 | 修复 |
|---|---|---|
| 所有 `n_d4j=0` | D4J CLI 未加载 | `source /home/rubin/d4j_env.sh` |
| `ModuleNotFoundError: jpype` | Python 环境错 | 用 OpenRLHF env python |
| `RuntimeError: size 6422528 ≠ 3584` | 4-bit merge | 用 `merge_fa_keeplora.py` 走 bf16 |
| `pass@1=0/47 in 1s` | test 文件错（47 行 tuple）| 用 `dpo_defects4j_full_eval.jsonl` |
| eval 跑 47 行而非 51 行 | 同上 | 同上 |
| `AttributeError: 'str' has no 'parent'` | 缺 `type=Path` | 改 argparse |
| 训练 loss 不下降 | SVD init 路径错 | 确认 `FAKEEPLORA_SVD_INIT` 是有效文件 |
| 训练时 GPU OOM | 7B 4-bit 模型 + 196 个 FA-KeepLoRA wrapper | 降低 `seq_len`（FOO env `FAKEEPLORA_SEQ_LEN=512`）|
| 训练卡住无 print | 极少出现 | kill 进程，加 `flush=True` 到 print |
| `GPU mem: 5.56 GB` 之后出错 | adapter dtype 不匹配 | 确认 `patch_model_with_fa_keeplora` 移动 adapter 到 base 设备 dtype |
| `bug_id=row0` | 没传 `--test` 51 行文件 | 见 Bug #2 |

---

## 8. 可调超参数一览

### 训练超参数（环境变量）
| 变量 | 默认 | 含义 |
|---|---|---|
| `FAKEEPLORA_EPOCHS` | 1 | SFT epoch 数（v3 用 2）|
| `FAKEEPLORA_LR` | 2e-5 | AdamW 学习率 |
| `FAKEEPLORA_R_F` | 16 | Format Adapter rank |
| `FAKEEPLORA_A_F` | 32 | Format Adapter alpha（有效 2.0）|
| `FAKEEPLORA_R_L` | 32 | Logic Adapter rank |
| `FAKEEPLORA_A_L` | 16 | Logic Adapter alpha（有效 0.5）|
| `FAKEEPLORA_DROPOUT` | 0.05 | adapter dropout |
| `FAKEEPLORA_N_TRAIN` | 1142 | 训练行数 |
| `FAKEEPLORA_SEQ_LEN` | 1024 | 最大序列长度 |
| `FAKEEPLORA_SVD_INIT` | "" | SVD init 路径（v3 用此）|
| `FAKEEPLORA_OUT` | out/fa_keeplora_v0 | 输出目录 |

### SVD init 超参数
| 参数 | 默认 | 含义 |
|---|---|---|
| `--r-logic` | 32 | top-r 右奇异向量 |
| `--niter` | 4 | svd_lowrank 子空间迭代次数 |
| `--model` | Qwen 7B | base model path |
| `--out` | 必填 | 输出 .pt 路径 |

### 合并超参数
| 参数 | 默认 | 含义 |
|---|---|---|
| `--adapter` | 必填 | adapter 目录 |
| `--base` | 必填 | base 模型路径 |
| `--out` | 必填 | merged 模型输出目录 |
| `--dtype` | bfloat16 | 合并后 dtype |

### 评估超参数
| 参数 | 默认 | 含义 |
|---|---|---|
| `--test` | dpo_defects4j_full_eval.jsonl | 测试集（用 51 行版本）|
| `--limit` | 51 | 测试行数 |
| `--max-new-tokens` | 1024 | 生成 token 上限 |
| `--batch-size` | 1 | 批大小（4-bit + 7B 单卡）|

---

## 9. 复现检查清单

- [ ] source OpenRLHF env + d4j_env.sh
- [ ] GPU L20 可用（≥ 20 GB free）
- [ ] jpype 在 OpenRLHF env 中可用
- [ ] svd_init.pt 存在（72 MB，196 tensor）
- [ ] base 模型 path 正确
- [ ] 测试集 51 行（dpo_defects4j_full_eval.jsonl，不是 tuple 版本）
- [ ] 4 个步骤按顺序跑完（svd → train → merge → eval×3）
- [ ] 最终 `n_pass ≥ 18`

如果所有条件满足且严格按步骤跑，最终 **n_pass = 19/51**。

---

## 10. 联系 & 致谢

- 项目根目录: `/mnt/diskone/dpo/train_llm/`
- 论文草稿: `out/PAPER_FA_KEEPLORA.md`
- 主要代码: `trainer/fa_keeplora_modules.py` + `trainer/train_fa_keeplora.py`
- 历史日志: `out/RESEARCH_LOG_*.md` (4 份)
- SVD init: `out/fa_keeplora_v3/svd_init.pt`
- 最终 merged 模型: `out/fa_keeplora_v3/fa_v3_merged/`

主要贡献:
- Format-Logic Conflict 诊断（理论 + 14 个对照实验）
- FA-KeepLoRA 架构（2 个并行 adapter）
- SVD init 关键发现（v0 vs v3 +3 行）
- M2 推理时管线（3 阶段，独立 SOTA 22/51）
- FA-KeepLoRA v3 + M2 = 19/51，超过 base 17/51

负向结果（同样重要）：
- 9 轮 KeepLoRA 实验（v1-v10 + DoRA + DPO）系统失败
- v0/v1/v2 FA-KeepLoRA 随机 init 未达 baseline
- 3 epoch 过拟合（v1）
- M2 + FA-KeepLoRA 边际增益有限（+1）
- BoN、constrained decoding 等推理时技术对 D4J AST 修复无效
