"""Evaluate Qwen2.5-Coder-7B-Instruct (after DPO) on the held-out Defects4j
3-tuple test set.

Reads a merged HF model directory (produced by trainer/merge_lora_qwen7b.py),
generates predictions for the prompts in `data/raw/defects4j_test_3tuple.jsonl`,
and computes EM / TokenF1 / chrF / Sim / WinRate — the same five metrics as
`trainer/eval_defects4j.py`, so the numbers are directly comparable.

By default this evaluates the DPO checkpoint:
  --model out/dpo_defects4j_qwen7b_merged
  --output out/eval/qwen7b_dpo.jsonl

To evaluate the pre-DPO baseline instead, point --model at
`Qwen/Qwen2.5-Coder-7B-Instruct` (or a local copy):
  uv run python trainer/eval_qwen7b_defects4j.py --model Qwen/Qwen2.5-Coder-7B-Instruct

Usage:
  uv run python trainer/eval_qwen7b_defects4j.py [--model PATH] [--output PATH]
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from core.runtime import RAW_DATA_DIR, ensure_workspace


# ---------------------------------------------------------------------------
# Metrics (kept in sync with eval_defects4j.py)
# ---------------------------------------------------------------------------
CODE_FENCE = re.compile(r"```(?:java)?\s*(.*?)\s*```", flags=re.DOTALL)
LINE_COMMENT = re.compile(r"//[^\n]*")
WS = re.compile(r"\s+")


def extract_code(text: str) -> str:
    m = CODE_FENCE.search(text)
    return m.group(1).strip() if m else text.strip()


def normalize(s: str) -> str:
    s = LINE_COMMENT.sub("", s)
    s = WS.sub(" ", s).strip()
    return s


def token_f1(pred: str, gold: str) -> float:
    p, g = pred.split(), gold.split()
    if not p or not g:
        return 0.0
    pc, gc = Counter(p), Counter(g)
    overlap = sum((pc & gc).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(p)
    rec = overlap / len(g)
    return 2 * prec * rec / (prec + rec)


def chrf(pred: str, gold: str, beta: float = 2.0, max_n: int = 6) -> float:
    f_scores = []
    for n in range(1, max_n + 1):
        p = [pred[i:i + n] for i in range(len(pred) - n + 1)]
        g = [gold[i:i + n] for i in range(len(gold) - n + 1)]
        if not p or not g:
            f_scores.append(0.0)
            continue
        pc, gc = Counter(p), Counter(g)
        overlap = sum((pc & gc).values())
        if overlap == 0:
            f_scores.append(0.0)
            continue
        prec = overlap / len(p)
        rec = overlap / len(g)
        f_scores.append((1 + beta ** 2) * prec * rec / (beta ** 2 * prec + rec))
    return sum(f_scores) / len(f_scores)


def sim_ratio(pred: str, gold: str) -> float:
    return difflib.SequenceMatcher(None, pred, gold).ratio()


def evaluate_predictions(rows: list[dict]) -> dict:
    em, tf1, cf, sim, win = 0, [], [], [], []
    for r in rows:
        prompt = r["prompt"]
        gold = r["gold"]
        rejected = r.get("rejected")
        gp = normalize(extract_code(r["prediction"]))
        gg = normalize(extract_code(gold))
        em += int(gp == gg)
        tf1.append(token_f1(gp, gg))
        cf.append(chrf(gp, gg))
        sim.append(sim_ratio(gp, gg))
        if rejected is not None:
            gr = normalize(extract_code(rejected))
            win.append(int(sim_ratio(gp, gg) > sim_ratio(gp, gr)))
    n = len(rows)
    out = {
        "EM": em / n,
        "TokenF1": statistics.mean(tf1) if tf1 else 0.0,
        "chrF": statistics.mean(cf) if cf else 0.0,
        "Sim": statistics.mean(sim) if sim else 0.0,
        "n": n,
    }
    if win:
        out["WinRate"] = statistics.mean(win)
        out["win_n"] = sum(win)
    return out


def fmt(m: dict) -> str:
    out = (
        f"  EM      : {m['EM']:.3%}  ({int(m['EM'] * m['n'])}/{m['n']})\n"
        f"  TokenF1 : {m['TokenF1']:.3f}\n"
        f"  chrF    : {m['chrF']:.3f}\n"
        f"  Sim     : {m['Sim']:.3f}  (1 - normalized edit distance)"
    )
    if "WinRate" in m:
        out += (
            f"\n  WinRate : {m['WinRate']:.3%}  "
            f"({m.get('win_n', 0)}/{m['n']}  Sim(pred,chosen) > Sim(pred,rejected))"
        )
    return out


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int,
                   batch_max_len: int = 4096) -> list[str]:
    import torch
    with torch.inference_mode():
        enc = tokenizer(prompts, return_tensors="pt", padding=True,
                        truncation=True, max_length=batch_max_len)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        out = []
        for ids in gen:
            new_tokens = ids[enc["input_ids"].shape[1]:]
            out.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
        return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=str,
                    default=str(ROOT_DIR / "out" / "dpo_defects4j_qwen7b_merged"),
                    help="HF model id or local merged-model directory.  "
                         "Default: out/dpo_defects4j_qwen7b_merged (after DPO).  "
                         "Use 'Qwen/Qwen2.5-Coder-7B-Instruct' for the pre-DPO baseline.")
    ap.add_argument("--test", type=Path, default=RAW_DATA_DIR / "defects4j_test_3tuple.jsonl")
    ap.add_argument("--output", type=Path, default=ROOT_DIR / "out" / "eval" / "qwen7b_dpo.jsonl")
    ap.add_argument("--label", type=str, default="qwen7b_dpo",
                    help="Label written in the metrics JSON (default 'qwen7b_dpo').")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=1,
                    help="Qwen 7B + bf16 KV cache uses ~1.5 GB per sample at "
                         "seq_len=1024.  Default 1 is safest on a single L20.")
    ap.add_argument("--num", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--dtype", type=str, default="bfloat16",
                    choices=["bfloat16", "float16"],
                    help="Dtype to load the model in (must match what merge_lora saved).")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    ensure_workspace()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if not args.test.exists():
        print(f"[error] test set not found: {args.test}", file=sys.stderr)
        print("        run trainer/prepare_defects4j_dpo.py --use-hf first", file=sys.stderr)
        return 1

    import torch
    print(f"[info] loading model: {args.model}  (dtype={args.dtype})")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.eval()
    print(f"[info]   GPU mem after load: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    samples = []
    with args.test.open("r", encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if i < args.start:
                continue
            ln = ln.strip()
            if not ln:
                continue
            samples.append(json.loads(ln))
            if args.num is not None and len(samples) >= args.num:
                break
    print(f"[info] evaluating on {len(samples)} samples from {args.test}")

    predictions: list[dict] = []
    em_count = 0
    win_count = 0
    t0 = time.time()
    for batch_start in range(0, len(samples), args.batch_size):
        batch = samples[batch_start: batch_start + args.batch_size]
        prompts = [s["prompt"] for s in batch]
        try:
            preds = generate_batch(model, tokenizer, prompts, args.max_new_tokens)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] batch {batch_start} failed: {e}", file=sys.stderr)
            preds = [""] * len(batch)

        for s, pred in zip(batch, preds):
            gold_code = normalize(extract_code(s["chosen"]))
            pred_code = normalize(extract_code(pred))
            match = (gold_code == pred_code)
            em_count += int(match)
            record = {
                "prompt": s["prompt"],
                "gold": s["chosen"],
                "rejected": s.get("rejected"),
                "prediction": pred,
                "em": match,
            }
            if s.get("rejected"):
                rej_code = normalize(extract_code(s["rejected"]))
                win = sim_ratio(pred_code, gold_code) > sim_ratio(pred_code, rej_code)
                win_count += int(win)
                record["win"] = win
                record["sim_chosen"] = sim_ratio(pred_code, gold_code)
                record["sim_rejected"] = sim_ratio(pred_code, rej_code)
            predictions.append(record)

        done = min(batch_start + args.batch_size, len(samples))
        line = f"[progress] {done}/{len(samples)}  EM={em_count / max(done, 1):.3%}"
        if any(p.get("rejected") for p in predictions[:done]):
            line += f"  WinRate={win_count / max(done, 1):.3%}"
        print(line)

    elapsed = time.time() - t0
    metrics = evaluate_predictions(predictions)
    metrics["label"] = args.label
    metrics["model"] = args.model
    print(f"\n[result] label={args.label}  model={args.model}")
    print(fmt(metrics))
    print(f"[result] total time: {elapsed:.1f}s ({elapsed / max(len(samples), 1):.2f}s/sample)")

    with args.output.open("w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[done] saved predictions to {args.output}")
    metrics_path = args.output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] saved metrics to {metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())