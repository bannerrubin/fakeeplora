"""M2: Re-generate base with a strongly-constrained prompt.

The original eval used the prompt verbatim from defects4j_test_3tuple.jsonl.
That prompt asks for "修复后的完整方法代码" but doesn't forbid
explanations / multi-block output / debug prints, which is why v2
extraction often has to fall back to balanced-bracket guesses.

This script:
  1. Loads Qwen2.5-Coder-7B-Instruct base
  2. Builds a *strong* prompt that demands:
       - exactly one ```java ... ``` block
       - the block must contain a single method
       - the method signature must match the original
       - no text outside the block
  3. Greedy-decodes the predictions to out/eval_real_full/base_strong.jsonl
  4. Runs v2 reeval on those predictions and writes a summary

Usage:
  python trainer/eval_strong_prompt.py --output out/eval_real_full/base_strong.jsonl
"""
from __future__ import annotations
import argparse, json, re, sys, time
from pathlib import Path

ROOT = Path("/mnt/diskone/dpo/train_llm")
sys.path.insert(0, str(ROOT))

from core.runtime import RAW_DATA_DIR, ensure_workspace


# ---------- strong prompt ----------
ORIGINAL_HEAD = "你是一名 Java 工程师。请找出以下方法中的缺陷并修复它，只返回修复后的完整方法代码。"

STRONG_INSTRUCTIONS = (
    "你是一名 Java 工程师。下面给出一个存在缺陷的 Java 方法，请输出**修复后的完整方法**。\n"
    "严格遵守以下格式要求：\n"
    "1. 你的回复中**只允许出现一个** ```java ... ``` 代码块。\n"
    "2. 代码块内**只能包含一个 Java 方法**，方法签名（修饰符、返回类型、方法名、参数列表）必须与原方法**完全一致**。\n"
    "3. 代码块外**不要写任何解释、注释、调试 print、空行外的文字**。\n"
    "4. 不要新增 import（如果方法体没用到就保留原状）。\n"
    "5. 修复要最小化：只改必要行，保持原有缩进和风格。\n"
    "下面是待修复的方法：\n"
)


def extract_method_signature(java_block: str) -> str:
    """Pull a one-line method signature from a Java code block, so we
    can echo it in the prompt.  Falls back to '' if not found."""
    m = re.search(
        r"((?:public|private|protected|static|final|synchronized|abstract|default|\s)+"
        r"[\w<>\[\],\s\?]+\s+\w+\s*\([^)]*\))",
        java_block,
    )
    return m.group(1).strip() if m else ""


def build_strong_prompt(original_prompt: str) -> str:
    """Take the original prompt, drop its header sentence, extract the
    signature, and prepend strong instructions."""
    # find the ```java ...``` block
    m = re.search(r"```(?:java)?\s*\n(.*?)```", original_prompt, flags=re.DOTALL)
    if not m:
        return original_prompt  # fall back
    block = m.group(1).strip()
    sig = extract_method_signature(block)
    out = STRONG_INSTRUCTIONS + "\n```java\n" + block + "\n```\n"
    if sig:
        out += f"\n目标方法签名：`{sig}`\n"
    out += "\n现在请只输出修复后的方法代码（一个 ```java``` 块）："
    return out


# ---------- generation ----------
def gen_batch(model, tok, prompts, max_new_tokens):
    import torch
    with torch.inference_mode():
        enc = tok(prompts, return_tensors="pt", padding=True,
                  truncation=True, max_length=4096)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens,
            do_sample=False, temperature=1.0, num_beams=1,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
        return [
            tok.decode(ids[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            for ids in out
        ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, default=RAW_DATA_DIR / "defects4j_test_3tuple.jsonl")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", type=str,
                    default="${HF_HOME:-~/.cache/huggingface}/hub/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--limit", type=int, default=51)
    args = ap.parse_args()

    ensure_workspace()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"[strong] loading {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.eval()
    print(f"[strong] GPU mem: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    samples = []
    with args.test.open() as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            samples.append(json.loads(ln))
            if len(samples) >= args.limit: break
    print(f"[strong] {len(samples)} rows")

    # Normalize: the eval jsonl uses 'input' instead of 'prompt'.
    for s in samples:
        if "prompt" not in s and "input" in s:
            s["prompt"] = s["input"]
        if "bug_id" not in s and "d4j-id" in s.get("input", ""):
            # pull from '# d4j-id: Chart-21' header
            m = re.search(r"d4j-id:\s*(\S+)", s.get("input", ""))
            if m: s["bug_id"] = m.group(1)

    out_f = args.output.open("w")
    t0 = time.time()
    for i, s in enumerate(samples):
        strong_prompt = build_strong_prompt(s["prompt"])
        # build chat-templated input
        msg = [{"role": "user", "content": strong_prompt}]
        chat_prompt = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        try:
            preds = gen_batch(model, tok, [chat_prompt], args.max_new_tokens)
            pred = preds[0]
        except Exception as e:
            print(f"[strong] row {i} failed: {e}")
            pred = ""

        # record
        rec = {
            "bug_id": s.get("bug_id") or s.get("id") or f"row{i}",
            "project": s.get("project") or "",
            "prompt": s["prompt"],
            "strong_prompt": strong_prompt,
            "prediction": pred,
            "gold": s.get("chosen", "") or s.get("output", ""),
        }
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_f.flush()
        if (i + 1) % 5 == 0 or i + 1 == len(samples):
            print(f"[strong] {i+1}/{len(samples)} elapsed={int(time.time()-t0)}s")
    out_f.close()
    print(f"[strong] DONE -> {args.output}")


if __name__ == "__main__":
    main()
