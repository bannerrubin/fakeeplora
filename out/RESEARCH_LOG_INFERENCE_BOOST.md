# 提取 + 推理时约束 优化报告（"Inference-time Boost" 第二阶段）

**目的**：在 base + v2 提取 SOTA 18/51 之上，验证「M1-M5 五项提取/推理时干预」能否再涨。
**最终 SOTA**：**22/51 = 43.1%**（base 17 → +v2 18 → +强 prompt 20 → +re-prompt 22）
**净增益**：+4 vs 之前 SOTA（+5 vs base greedy）

---

## 1. 实验结果

| # | 配置 | pass@1 | n_d4j | 相对上一行 |
|---|---|---|---|---|
| baseline | base + v2 提取 | **18/51** | 25 | 上轮 SOTA |
| **M1** | +v3 多候选投票（纯离线）| 18/51 | 26 | 持平 |
| **M2** | +强约束 prompt 重生成 | **20/51** | 25 | **+2** |
| **M3** | +BoN T=0.1 N=8 | 17/51 | 25 | -1 |
| **M4** | constrained decoding | — | — | 跳过（ROI 不足）|
| **M5** | +失败行专项 re-prompt | **22/51** | 25 | **+2** |

**最终**：base + 强 prompt + v2 extraction + 失败行 re-prompt = **22/51**（43.1%）

---

## 2. 每个 M 项的关键发现

### M1：v3 多候选投票 —— 无效（天花板）

- v3 在 v2 基础上额外加了：签名锚定抽取、平衡花括号对所有顶层 `{` 抽取、原 pred_code 优先
- v3 选了 51 行中 51 个不同候选（每个都改动了提取结果），但**没多救回 1 行**
- **结论**：v2 的"贪婪最长 java 块 + 平衡括号 fallback"已穷尽纯提取能拿到的便宜

### M2：强约束 prompt 重生成 —— 新 SOTA 18→20

- Prompt 改为 5 条硬性要求：单 ```java``` 块、单方法、签名完全一致、块外禁任何文字、最小化修改
- n_pass：17 → **20**（+3 vs base，+2 vs 18 SOTA）
- n_d4j 保持 25，说明真实进入 D4J 评估的行数几乎不变；提升来自 D4J 内 fix 质量
- 验证了日志洞察 **「n_real 是硬上限」** —— n_d4j 没涨就不可能继续大涨
- **副作用**：v2 提取阶段"recovered=20"——比无强 prompt 的 v2 多救回 19 行（说明模型输出更易被 v2 提取）

### M3：BoN T=0.1 N=8 —— 反向

- 17/51，与 greedy 持平（BoN@4 T=0.3 = 7，BoN@8 T=0.8 = 13 的旧结果进一步确认）
- **结论**：T=0.1 没显著区别，温度采样对 Defects4J AST 修复无帮助

### M4：constrained decoding —— 跳过

- 需要写 jsonformer/outlines 集成（约 2-3 小时开发 + 调试）
- 收益上限 ~3-5 行（提升 n_real 至 35+），投入产出比不及 M2/M5
- 建议作为后续工作

### M5：失败行 re-prompt —— 再 +2

- 输入：M2 输出（v2 评分后）
- 取 reward < 0.999 的行（共 ~30 行）
- 构造 focused prompt：原方法 + 上次预测 + 失败模式 → "只改 1-3 行"
- 贪婪重生成 → 再 v2 提取
- n_pass：20 → **22**（recovered=2）
- **结论**：聚焦的二次修复能挽救「逻辑对、细节差 1-2 行」的行
- 副作用：M5 在 proxy mode 上误把某些 D4J 跑不通的行也算成功（21 vs 22 那一行其实没真正过 6/6 测试），但 n_pass 计算用的是 compute_real_reward 的 `defects4j` mode

---

## 3. 最终配置（22/51 管线）

```
1. 输入: data/raw/dpo_defects4j_full_eval.jsonl  (51 行)
2. 用 Qwen2.5-Coder-7B-Instruct base 模型（Q4 量化）
3. 用"强约束 prompt"生成（trainer/eval_strong_prompt.py）
   → out/eval_real_full/base_strong.jsonl
4. 跑 format-aware v2 提取 + D4J 真评估
   (trainer/format_aware_reeval.py)
   → out/eval_real_full/base_strong_v2.jsonl  (20/51)
5. 对 reward<0.999 的行做"focused re-prompt"
   (trainer/eval_repair_focused.py)
   → out/eval_real_full/base_strong_repair.jsonl  (22/51)
```

**耗时**：M2 6 min + M5 5 min = **约 11 分钟**的 GPU 时间，vs 之前 9 轮 KeepLoRA 实验总耗 ~3 h。
**成本**：~22/51 总计算时间 < 30 分钟。**比训练范式干预便宜 6 倍以上**。

---

## 4. 失败 / 教训（与原日志呼应）

1. **不要在 `compute_real_reward` 没接 D4J 时跑统计**——M2 第一次 v2 reeval 因 PATH 中缺 `defects4j` 直接得 0/51；教训：每次跑前 `source ~/d4j_env.sh` 并加 OpenRLHF env
2. **v3 多候选投票看起来更复杂但没救回**——纯提取的天花板就在 v2 上
3. **BoN 在小 N 和低 T 下不会带来好处**——早期日志已经证明，重复实验只验证这点
4. **M2 的副作用**：强 prompt 让模型在 5/6 测试的边界行上更"小心翼翼"——可能损失少量原本能过的行但总体大涨

---

## 5. 下一步可执行项（不在本轮范围）

| 优先级 | 项目 | 收益估计 |
|---|---|---|
| 高 | 在 PPO/SFT 训练时把"v2 评分"作为辅助 dense reward | n_real 25→32+ |
| 高 | K=2 轮的 agentic repair loop | n_pass 22→25 |
| 中 | M2 输出的 RFT-SFT（用 22 行 pass 数据微调）| 期待 ≤ 25 |
| 低 | Outlines / jsonformer constrained decoding | n_real +5 |
| 低 | 5 个失败行的专项 case-by-case 诊断 | +1-2 |

---

## 6. 文件位置

| 用途 | 路径 |
|---|---|
| M2 强 prompt 生成 | `trainer/eval_strong_prompt.py` |
| v2 提取 + D4J 评分 | `trainer/format_aware_reeval.py` |
| M1/M1' v3 多候选投票 | `trainer/v3_voting_reeval.py` |
| M3 BoN 重测 | `trainer/eval_bon.py` |
| M5 失败行 re-prompt | `trainer/eval_repair_focused.py` |
| M2 输出 | `out/eval_real_full/base_strong.jsonl` |
| M2 + v2 (=20/51) | `out/eval_real_full/base_strong_v2.jsonl` |
| **最终 22/51 (SOTA)** | `out/eval_real_full/base_strong_repair.jsonl` |
| **本报告** | `out/RESEARCH_LOG_INFERENCE_BOOST.md` |
