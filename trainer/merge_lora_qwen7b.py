"""Merge a Qwen 7B LoRA adapter (saved by dpo_qwen7b.py) into the base model
and save the result as a fully-loadable HF model directory.

Why this exists:
  - `trainer/dpo_qwen7b.py` saves only the LoRA adapter, not the base.
  - For evaluation we want a single HF model directory that contains the
    merged weights (no runtime LoRA hot-patching) so vLLM / transformers
    can load it as a normal causal LM.

Output:
  out/dpo_defects4j_qwen7b_merged/      -- a full HF model directory,
  ready to be loaded by trainer/eval_qwen7b_defects4j.py or vLLM.

Usage:
  uv run python trainer/merge_lora_qwen7b.py
  uv run python trainer/merge_lora_qwen7b.py --adapter out/dpo_defects4j_qwen7b_adapter --out out/qwen7b_merged
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
from core.runtime import ensure_workspace


STAGE = "dpo_defects4j_qwen7b"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, default=ROOT_DIR / "out" / f"{STAGE}_adapter",
                    help="Path to the LoRA adapter directory (produced by dpo_qwen7b.py)")
    ap.add_argument("--out",     type=Path, default=ROOT_DIR / "out" / f"{STAGE}_merged",
                    help="Where to write the merged HF model directory")
    ap.add_argument("--base",    type=str, default=None,
                    help="Override base model id (otherwise read from adapter/stage_meta.json)")
    ap.add_argument("--dtype",   type=str, default="bfloat16",
                    choices=["bfloat16", "float16"],
                    help="Dtype to save the merged model in (default bf16).")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    ensure_workspace()
    args.out.mkdir(parents=True, exist_ok=True)

    if not args.adapter.exists():
        print(f"[error] adapter not found: {args.adapter}", file=sys.stderr)
        print("        run trainer/dpo_qwen7b.py first", file=sys.stderr)
        return 1

    # 1) Locate base model id from the sidecar meta file
    meta_path = args.adapter / "stage_meta.json"
    base_model = args.base
    if base_model is None:
        if not meta_path.exists():
            print(f"[error] no stage_meta.json in adapter dir; pass --base", file=sys.stderr)
            return 1
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        base_model = meta["base_model"]
    print(f"[merge] base model: {base_model}")
    print(f"[merge] adapter:    {args.adapter}")
    print(f"[merge] output:     {args.out}")

    # 2) Load base in bf16 (no 4-bit — we're saving a fully-loadable model).
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    print(f"[merge] loading base model in {args.dtype} ...")
    base = AutoModelForCausalLM.from_pretrained(
        base_model, dtype=dtype, device_map={"": "cpu"},
        attn_implementation="sdpa",
    )

    # 3) Apply LoRA and merge.
    from peft import PeftModel
    print(f"[merge] applying LoRA from {args.adapter} ...")
    peft_model = PeftModel.from_pretrained(base, str(args.adapter))
    print(f"[merge] merging adapter into base weights ...")
    merged = peft_model.merge_and_unload()

    # 4) Save the merged model + tokenizer
    print(f"[merge] saving merged model to {args.out} ...")
    merged.save_pretrained(str(args.out), safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.save_pretrained(str(args.out))

    # 5) Sidecar meta for eval script auto-discovery
    (args.out / "stage_meta.json").write_text(json.dumps({
        "stage": STAGE,
        "base_model": base_model,
        "adapter":   str(args.adapter),
        "dtype":     args.dtype,
    }, indent=2), encoding="utf-8")

    print(f"[done] merged model saved to {args.out}")
    print(f"       load with: transformers.AutoModelForCausalLM.from_pretrained('{args.out}')")
    return 0


if __name__ == "__main__":
    sys.exit(main())