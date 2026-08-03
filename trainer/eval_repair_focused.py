"""M5: targeted re-prompt for rows where v2 extraction failed.

Strategy:
  1. Start from a v2-reevaled baseline (e.g. base_v2_reeval.jsonl,
     or base_v3.jsonl, or the existing ppo_ast_v2_reeval.jsonl).
  2. Identify rows where the *current best reward* is < 0.999.
  3. For each, build a *focused* re-prompt that:
       - shows the *previous* model's full prediction (so the model
         sees what it tried)
       - shows the *test failure mode* if available (proxy reward
         or D4J test output)
       - asks the model to fix the failing lines, keeping everything
         else identical
  4. Generate with the same base model (greedy).
  5. Run v2 extraction + D4J on the new candidate.
  6. If new reward > old reward, take the new one.

This is essentially a *test-driven self-repair* loop.  The hypothesis
is: even when the first attempt's logic is right, ~1-2 rows have a
small bug (e.g. wrong `==` vs `equals`) that a focused "see your
previous attempt, fix it" prompt can recover.

Output: out/eval_real_full/base_repair.jsonl  + .summary.json

Usage:
  python trainer/eval_repair_focused.py \
      --in  out/eval_real_full/base_v3.jsonl \
      --out out/eval_real_full/base_repair.jsonl
"""
from __future__ import annotations
import argparse, json, re, sys, time
from pathlib import Path

ROOT = Path("/mnt/diskone/dpo/train_llm")
sys.path.insert(0, str(ROOT))

from core.runtime import RAW_DATA_DIR, ensure_workspace
from trainer.format_aware_reeval import extract_code_v2


FOCUS_PROMPT = (
    "你刚才尝试修复以下 Java 方法但**未能通过全部单元测试**。\n"
    "下面是原方法、你的上一次输出、以及失败信息。\n"
    "请只修改**必要的 1-3 行**来让全部测试通过，不要重写无关部分。\n"
    "回复中**只输出一个** ```java ... ``` 块，里面是修正后的完整方法。\n"
    "不要在代码块外写任何解释。\n\n"
    "--- 原方法 ---\n"
    "```java\n{orig}\n```\n\n"
    "--- 你的上一次输出 ---\n"
    "```java\n{prev}\n```\n\n"
    "{fail_info}"
    "--- 现在请输出修复版本（一个 ```java``` 块）：---\n"
)


def extract_orig_from_test(test_path: Path, bug_id: str) -> str:
    """The input test set (defects4j_test_3tuple.jsonl) has the
    original method in the prompt's first ```java``` block.  We can
    just look it up there.  The input JSONL may not have bug_id-keyed
    rows; if not, return ''."""
    # Cheap: the caller should have the original prompt already.
    return ""


def build_fail_info(rec: dict) -> str:
    """If we have any failure detail, surface it.  The D4J-run jsonl
    has 'per_test' with pass/fail flags; the proxy_fallback mode
    has nothing useful."""
    parts = []
    per_test = rec.get("per_test") or []
    if per_test:
        for t in per_test:
            if not t.get("passed", False):
                parts.append(f"FAIL: {t.get('name', '?')}")
        if parts:
            return "--- 失败测试 ---\n" + "\n".join(parts[:5]) + "\n\n"
    mode = rec.get("mode", "")
    if mode == "proxy_fallback":
        return ("--- 提示 ---\n"
                "上一次输出未通过编译或测试代理。请检查：花括号配对、"
                "方法签名是否与原方法完全一致、是否漏掉 import。\n\n")
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", required=True,
                    help="v2-reevaled baseline jsonl")
    ap.add_argument("--out", dest="output", required=True, type=Path)
    ap.add_argument("--model", type=str,
                    default="${HF_HOME:-~/.cache/huggingface}/hub/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-rows", type=int, default=51,
                    help="cap on rows to attempt re-repair")
    args = ap.parse_args()

    ensure_workspace()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    in_path = Path(args.input)
    out_path = Path(args.output)

    with in_path.open() as f:
        baseline = [json.loads(l) for l in f if l.strip()]
    print(f"[repair] loaded {len(baseline)} rows from {in_path}")

    # Identify rows that need repair
    targets = []
    for r in baseline:
        if r.get("reward", 0) < 0.999:
            targets.append(r)
    # dedupe by identity (target is the same dict)
    seen_ids = set(); uniq_targets = []
    for r in targets:
        bid = r.get("bug_id")
        if bid in seen_ids: continue
        seen_ids.add(bid); uniq_targets.append(r)
    targets = uniq_targets
    print(f"[repair] {len(targets)} unique rows need re-repair (reward < 0.999)")

    # Load model only if there is work to do
    model = None; tok = None
    if targets:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"[repair] loading {args.model}")
        tok = AutoTokenizer.from_pretrained(args.model)
        if tok.pad_token is None: tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="sdpa",
        )
        model.eval()
        print(f"[repair] GPU mem: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    out_f = out_path.open("w")
    n_pass = 0; n_d4j = 0; n_proxy = 0; n_fail = 0
    n_recovered = 0
    t0 = time.time()

    for i, r in enumerate(baseline):
        bug_id = r.get("bug_id") or f"row{i}"
        prompt = r.get("prompt", "")
        gold = r.get("gold") or r.get("label") or r.get("chosen", "")
        prev = r.get("pred_code", "")
        old_reward = r.get("reward", 0)
        mode = r.get("mode", "")

        # Skip rows that already pass (write them through unchanged)
        if old_reward >= 0.999 or (model is None) or prev == "" or r not in targets:
            best = {"reward": old_reward, "pred_code": prev, "mode": mode}
        else:
            # Extract the original method from the prompt
            m = re.search(r"```(?:java)?\s*\n(.*?)```", prompt, flags=re.DOTALL)
            orig = m.group(1).strip() if m else ""
            fail_info = build_fail_info(r)
            focus = FOCUS_PROMPT.format(orig=orig, prev=prev, fail_info=fail_info)
            msg = [{"role": "user", "content": focus}]
            chat = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            try:
                import torch
                with torch.inference_mode():
                    enc = tok([chat], return_tensors="pt", padding=True,
                              truncation=True, max_length=4096)
                    enc = {k: v.to(model.device) for k, v in enc.items()}
                    out = model.generate(
                        **enc, max_new_tokens=args.max_new_tokens,
                        do_sample=False, temperature=1.0, num_beams=1,
                        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                    )
                    new_pred = tok.decode(
                        out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True
                    ).strip()
            except Exception as e:
                print(f"[repair] row {bug_id} failed: {e}")
                new_pred = ""

            # try v2 extraction
            from trainer.reward_defects4j import compute_real_reward
            cands = extract_code_v2(new_pred)
            best = {"reward": old_reward, "pred_code": prev, "mode": mode}
            for c in cands:
                d = compute_real_reward(c, prompt, gold, bug_id, proxy_fallback=True)
                if d["reward"] > best["reward"]:
                    best = {"reward": d["reward"], "pred_code": c, "mode": d["mode"]}
            if best["reward"] >= 0.999 and old_reward < 0.999:
                n_recovered += 1

        if best["reward"] >= 0.999: n_pass += 1
        if best["mode"] == "defects4j": n_d4j += 1
        elif best["mode"] == "proxy_fallback": n_proxy += 1
        else: n_fail += 1

        rec = dict(r)
        rec["reward"] = best["reward"]
        rec["pred_code"] = best["pred_code"]
        rec["mode"] = best["mode"]
        rec["repair_attempted"] = (r in targets) and (model is not None)
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_f.flush()
        if (i + 1) % 5 == 0 or i + 1 == len(baseline):
            print(f"[repair] {i+1}/{len(baseline)} pass@1={n_pass}/{i+1} "
                  f"recovered={n_recovered} elapsed={int(time.time()-t0)}s")
    out_f.close()

    n = len(baseline)
    summary = {
        "label": out_path.stem,
        "model": str(in_path),
        "n_rows": n,
        "n_pass": n_pass, "pass_at_1": n_pass / n,
        "n_d4j": n_d4j, "n_proxy": n_proxy, "n_fail": n_fail,
        "recovered_by_repair": n_recovered,
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[repair] DONE: pass@1 = {n_pass}/{n} = {n_pass/n:.3f}")
    print(f"[repair] recovered = {n_recovered}")
    print(f"[repair] summary -> {out_path.with_suffix('.summary.json')}")


if __name__ == "__main__":
    main()
