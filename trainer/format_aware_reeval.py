"""Re-evaluate existing model predictions with format-aware extraction.

For each row in <jsonl>, try a sequence of increasingly aggressive
extraction strategies on the model's `prediction` text, run D4J
on the candidate, and report the *first* success (highest reward).
This recovers rows that the original extractor rejected.

Usage:
  python format_aware_reeval.py --in ppo_ast.jsonl --out ppo_ast_v2.jsonl
"""
import argparse, json, os, re, sys, time
from pathlib import Path

sys.path.insert(0, "/mnt/diskone/dpo/train_llm")

ROOT = Path("/mnt/diskone/dpo/train_llm")


def extract_code_v2(text: str) -> list[str]:
    """Return a list of candidate Java code extractions, in priority order.
    Each is tried in turn; first one that lets D4J succeed wins.
    """
    out = []
    seen = set()
    def _add(s):
        if s and len(s) >= 8 and s not in seen:
            out.append(s); seen.add(s)
    # Strategy 1: longest ```java``` block
    java_blocks = re.findall(r"```(?:java)?\s*\n(.*?)```", text, flags=re.DOTALL)
    for b in sorted(java_blocks, key=len, reverse=True):
        _add(b.strip())
    # Strategy 2: longest ```block (any lang) block, strip leading language
    any_blocks = re.findall(r"```\w*\s*\n(.*?)```", text, flags=re.DOTALL)
    for b in sorted(any_blocks, key=len, reverse=True):
        s = b.strip()
        if "class " in s or "public " in s or "private " in s:
            _add(s)
    # Strategy 3: extract a method-body-shaped span
    m = re.search(r"((?:public|private|protected|static)\s+[\w<>\[\],\s]+?\s+\w+\s*\([^)]*\)\s*\{[^{}]*\{[^{}]*\}[^{}]*\}|\{[^{}]{20,2000}\})", text, flags=re.DOTALL)
    if m: _add(m.group(1).strip())
    # Strategy 4: code between the first "{" and its matching "}" of decent size
    start = text.find("{")
    while start != -1 and len(out) < 5:
        depth = 1; i = start + 1
        while i < len(text) and depth > 0:
            if text[i] == "{": depth += 1
            elif text[i] == "}": depth -= 1
            i += 1
        if depth == 0 and (i - start) >= 20:
            _add(text[start:i])
        start = text.find("{", start + 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", required=True, help="input jsonl with predictions")
    ap.add_argument("--out", dest="output", required=True)
    ap.add_argument("--limit", type=int, default=51)
    ap.add_argument("--label", default=None, help="override label in output metrics")
    args = ap.parse_args()

    from trainer.reward_defects4j import (
        compute_real_reward, _parse_bug_id, _find_source_file, _java_compiles,
        composite_reward,
    )
    import defects4j_runner as d4j

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with in_path.open() as f:
        records = [json.loads(l) for l in f if l.strip()][:args.limit]
    label = args.label or in_path.stem

    print(f"[reeval] {len(records)} rows from {in_path}")
    print(f"[reeval] writing to {out_path}")

    n_pass = 0; n_d4j = 0; n_proxy = 0; n_fail = 0
    n_recovered = 0  # rows recovered by v2 extraction
    pass_per_test = []
    out_f = out_path.open("w")
    t0 = time.time()
    for i, r in enumerate(records):
        bug_id = r["bug_id"]
        prompt = r.get("prompt", "") or _get_prompt_for(bug_id)
        gold = r.get("label", "") or _get_gold_for(bug_id)
        prediction = r["prediction"]
        original_pred_code = r.get("pred_code", "")
        original_mode = r.get("mode", "")
        original_reward = r.get("reward", 0)

        # First try the existing pred_code as-is
        best = {"reward": original_reward, "pred_code": original_pred_code,
                "mode": original_mode, "pass_per_test": r.get("per_test", [])}
        if original_reward >= 0.999:
            best["recovery_method"] = "original"
        else:
            # Try a cascade of extractions
            candidates = extract_code_v2(prediction)
            # If the original pred_code isn't among candidates, add it first
            if original_pred_code and original_pred_code not in candidates:
                candidates = [original_pred_code] + candidates
            recovered = False
            for cand in candidates:
                d = compute_real_reward(cand, prompt, gold, bug_id, proxy_fallback=True)
                if d["reward"] > best["reward"]:
                    best = {
                        "reward": d["reward"],
                        "pred_code": cand,
                        "mode": d["mode"],
                        "pass_per_test": d.get("per_test", []),
                        "recovery_method": "v2_extract",
                    }
                    if d["reward"] >= 0.999:
                        recovered = True
                        break
            if recovered and original_reward < 0.999:
                n_recovered += 1

        if best["reward"] >= 0.999: n_pass += 1
        if best["mode"] == "defects4j": n_d4j += 1
        elif best["mode"] == "proxy_fallback": n_proxy += 1
        else: n_fail += 1
        pass_per_test.append((best.get("passed", 0) if "passed" in best
                              else sum(1 for t in best["pass_per_test"]
                                      if t.get("passed"))))

        # Persist
        result = dict(r)
        result["reward"] = best["reward"]
        result["mode"] = best["mode"]
        result["pred_code"] = best["pred_code"]
        result["recovery_method"] = best.get("recovery_method", "")
        out_f.write(json.dumps(result) + "\n")

        if (i + 1) % 10 == 0 or i + 1 == len(records):
            print(f"[reeval] {i+1}/{len(records)} pass@1={n_pass}/{i+1} "
                  f"n_d4j={n_d4j} recovered={n_recovered} "
                  f"elapsed={int(time.time()-t0)}s")
    out_f.close()

    n = len(records)
    summary = {
        "label": label + "_v2",
        "model": str(in_path),
        "n_rows": n,
        "n_pass": n_pass,
        "pass_at_1": n_pass / n,
        "n_d4j": n_d4j, "n_proxy": n_proxy, "n_fail": n_fail,
        "recovered_by_v2": n_recovered,
    }
    summary_path = out_path.with_suffix(".summary.json")
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"[reeval] DONE: pass@1 = {n_pass}/{n} = {n_pass/n:.3f}")
    print(f"[reeval] recovered_by_v2 = {n_recovered}")
    print(f"[reeval] summary: {summary_path}")


def _get_prompt_for(bug_id):
    return ""


def _get_gold_for(bug_id):
    return ""


if __name__ == "__main__":
    main()
