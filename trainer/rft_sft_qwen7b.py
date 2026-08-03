"""SFT on the 57 RFT-surviving candidates from base model greedy decoding.

This is Scheme 3 of the improvement plan: train a new LoRA on the
57 high-quality SFT examples (base's greedy outputs that passed D4J
on the training set). This is the most direct way to push the model
beyond the 17/51 baseline.
"""
from __future__ import annotations

import argparse, json, os, random, statistics, sys, time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np, torch
import torch.nn.functional as F

STAGE = "rft_sft_qwen7b"

SEQ_LEN = int(os.environ.get("PPO_Q7B_SEQ_LEN", "512"))
CONFIG = {
    "model": os.environ.get(
        "PPO_Q7B_MODEL",
        "${HF_HOME:-~/.cache/huggingface}/hub/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242",
    ),
    "lr": float(os.environ.get("PPO_Q7B_LR", "2e-5")),
    "epochs": int(os.environ.get("PPO_Q7B_EPOCHS", "3")),
    "lora_r": int(os.environ.get("PPO_Q7B_LORA_R", "32")),
    "lora_alpha": int(os.environ.get("PPO_Q7B_LORA_ALPHA", "16")),
    "lora_dropout": float(os.environ.get("PPO_Q7B_LORA_DROPOUT", "0.05")),
    "seed": int(os.environ.get("PPO_Q7B_SEED", "42")),
    "rft_data": os.environ.get("PPO_Q7B_RFT_DATA",
        str(ROOT_DIR / "out" / "rft_data" / "base_greedy_300rows.jsonl")),
    "out_dir": os.environ.get(
        "PPO_Q7B_OUT",
        str(ROOT_DIR / "out" / "rft_sft_v0_ast_real_reward"),
    ),
}

LORA_TARGET = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]


def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def _build_4bit(name):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    return AutoModelForCausalLM.from_pretrained(
        name,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True),
        dtype=torch.bfloat16, device_map={"":0}, attn_implementation="sdpa")


def _build_supervised(tokenizer, rec, seq_len):
    user = rec["input"]
    gold = rec.get("output", "")
    if gold.startswith("```java"): gold = gold[len("```java"):].strip()
    if gold.endswith("```"): gold = gold[:-3].strip()
    chat = tokenizer.apply_chat_template(
        [{"role":"user","content":user}], tokenize=False, add_generation_prompt=True)
    p = tokenizer(chat, add_special_tokens=False, truncation=True,
                  max_length=seq_len, return_tensors="pt")["input_ids"][0]
    g = tokenizer(gold, add_special_tokens=False, truncation=True,
                  max_length=seq_len, return_tensors="pt")["input_ids"][0]
    if tokenizer.eos_token_id is not None:
        g = torch.cat([g, torch.tensor([tokenizer.eos_token_id], dtype=g.dtype)])
    ids = torch.cat([p, g]).unsqueeze(0)
    lab = ids.clone(); lab[0, :p.size(0)] = -100
    return ids, lab


def save_adapter(model, out_dir, base):
    a = out_dir / f"{STAGE}_adapter"
    a.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(a))
    (a / "stage_meta.json").write_text(json.dumps({
        "stage": STAGE, "base_model": base,
        "lora_target_modules": LORA_TARGET,
        "method": (f"RFT SFT: trained on {len(json.load(open(CONFIG['rft_data'])))} "
                   f"greedy-RFT-surviving candidates from base model "
                   f"(these passed D4J tests on the training set)"),
    }, indent=2))
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-data", type=Path, default=Path(CONFIG["rft_data"]))
    ap.add_argument("--out-dir", type=Path, default=Path(CONFIG["out_dir"]))
    a = ap.parse_args()
    seed_everything(CONFIG["seed"])
    a.out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    print(f"[{STAGE}] tokenizer")
    tok = AutoTokenizer.from_pretrained(CONFIG["model"])
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    print(f"[{STAGE}] 4-bit base + LoRA r={CONFIG['lora_r']} α={CONFIG['lora_alpha']} (RFT-SFT)")
    pol = _build_4bit(CONFIG["model"])
    pol.config.use_cache = False
    pol = prepare_model_for_kbit_training(pol, use_gradient_checkpointing=False)
    try: pol.gradient_checkpointing_disable()
    except Exception: pass
    pol = get_peft_model(pol, LoraConfig(
        r=CONFIG["lora_r"], lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        target_modules=LORA_TARGET, bias="none", task_type="CAUSAL_LM"))
    n_train = sum(p.numel() for p in pol.parameters() if p.requires_grad)
    print(f"[{STAGE}] trainable: {n_train:,}")

    with open(a.raw_data) as f:
        rft_records = [json.loads(l) for l in f if l.strip()]
    print(f"[{STAGE}] {len(rft_records)} RFT-surviving candidates")

    # Also load a small chunk of original training data for gold mix
    train_path = ROOT_DIR / "data" / "raw" / "dpo_defects4j_full_train_ast.jsonl"
    with open(train_path) as f:
        all_records = [json.loads(l) for l in f if l.strip()]

    # Mix: rft_records + first 100 gold records (defensive: prevent catastrophic drift to model output style)
    gold_mix = all_records[:100]
    train_records = rft_records + gold_mix
    print(f"[{STAGE}] training on {len(train_records)} records "
          f"({len(rft_records)} RFT + {len(gold_mix)} gold)")

    idx = list(range(len(train_records)))
    random.Random(CONFIG["seed"]).shuffle(idx)

    opt = torch.optim.AdamW([p for p in pol.parameters() if p.requires_grad],
                            lr=CONFIG["lr"], betas=(0.9, 0.95))
    losses = []
    t0 = time.time()
    pol.train()
    for step, i in enumerate(idx):
        rec = train_records[i]
        ids, lab = _build_supervised(tok, rec, SEQ_LEN)
        ids = ids.to("cuda"); lab = lab.to("cuda")
        opt.zero_grad(set_to_none=True)
        out = pol(input_ids=ids, labels=lab)
        l = out.loss
        l.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in pol.parameters() if p.requires_grad], 1.0)
        opt.step()
        losses.append(l.item())
        if step % 20 == 0 or step + 1 == len(idx):
            print(f"[{STAGE}] step {step+1}/{len(idx)} loss={l.item():.4f} "
                  f"mean50={statistics.mean(losses[-50:]):.4f} "
                  f"elapsed={int(time.time()-t0)}s")
    a_ = save_adapter(pol, a.out_dir, CONFIG["model"])
    (a_ / "completed.flag").touch()
    print(f"[{STAGE}] done. last50 loss = {statistics.mean(losses[-50:]):.4f}")
    print('✅ RFT-SFT done')
    return 0


if __name__ == "__main__":
    sys.exit(main())
