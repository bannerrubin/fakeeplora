"""Merge a saved FA-KeepLoRA adapter into a fresh bf16 base model.

This is the post-processing step for train_fa_keeplora.py when the
training itself ran with 4-bit QLoRA (so the in-training merge fails
because adding a bf16 delta to a 4-bit packed tensor is impossible).

Usage:
  python -u trainer/merge_fa_keeplora.py \
      --adapter out/fa_keeplora_v0/fa_keeplora_v0_d4j_qwen7b_adapter \
      --base ${HF_HOME:-~/.cache/huggingface}/hub/.../Qwen2.5-Coder-7B-Instruct \
      --out out/fa_keeplora_v0/fa_keeplora_v0_d4j_qwen7b_merged
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=str, required=True)
    ap.add_argument("--base", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--dtype", type=str, default="bfloat16",
                    choices=["bfloat16", "float16"])
    args = ap.parse_args()

    adapter_dir = Path(args.adapter)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. load the adapter state dict
    sd_path = adapter_dir / "fa_keeplora_adapter.pt"
    cfg_path = adapter_dir / "adapter_config.json"
    sd = torch.load(sd_path, map_location="cpu", weights_only=False)
    cfg = json.loads(cfg_path.read_text())
    print(f"[merge] adapter has {len(sd)} trainable tensors")
    print(f"[merge] config: r_format={cfg['r_format']} r_logic={cfg['r_logic']} "
          f"alpha_format={cfg['alpha_format']} alpha_logic={cfg['alpha_logic']}")

    # 2. load base in bf16 (NOT 4-bit)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    print(f"[merge] loading base in {dtype} (no quantization)")
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=dtype, device_map={"": 0},
        attn_implementation="sdpa",
    )

    # 3. patch target Linears with FA-KeepLoRA
    target_modules = cfg["target_modules"]
    from trainer.fa_keeplora_modules import (
        patch_model_with_fa_keeplora, merge_fa_keeplora,
    )

    # Build per-layer A_L init lookup
    A_L_inits = {}
    for n, p in sd.items():
        if n.endswith(".A_L"):
            base_name = n[:-len(".A_L")]
            A_L_inits[base_name] = p  # the saved value will be used as init
            # but we will overwrite it after with the trained value
    n_wrap = patch_model_with_fa_keeplora(
        model, target_modules,
        r_format=cfg["r_format"], r_logic=cfg["r_logic"],
        alpha_format=cfg["alpha_format"], alpha_logic=cfg["alpha_logic"],
        lora_dropout=0.0,  # no dropout at merge time
        A_logic_inits=A_L_inits,
    )
    print(f"[merge] wrapped {n_wrap} Linear layers")

    # 4. load trained adapter values into the patched modules
    n_loaded = 0
    for n, p in model.named_parameters():
        if n in sd:
            with torch.no_grad():
                p.copy_(sd[n].to(dtype=p.dtype, device=p.device))
            n_loaded += 1
    print(f"[merge] loaded {n_loaded} trained tensors into model")

    # 5. merge in place: each FA-KeepLoRA wrapper adds delta to base weight
    n_merged = merge_fa_keeplora(model)
    print(f"[merge] merged {n_merged} layers into base weights")

    # 6. save the merged full-precision model
    print(f"[merge] saving merged model to {out_dir}")
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    (out_dir / "stage_meta.json").write_text(json.dumps({
        "stage": "fa_keeplora_v0_d4j_qwen7b_merged",
        "method": "FA-KeepLoRA — merged from 4-bit adapter into bf16 base",
        "adapter_dir": str(adapter_dir),
    }, indent=2))
    print("[merge] DONE")


if __name__ == "__main__":
    main()
