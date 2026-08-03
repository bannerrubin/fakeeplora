"""DoRA (Weight-Decomposed LoRA) fine-tuning on Qwen2.5-Coder-7B for D4J.

DoRA decomposes the LoRA update as W' = m * (W + ΔW) / ||W + ΔW||
where m is a learnable magnitude vector. Often outperforms vanilla
LoRA, especially at small r.

Identical training loop to plain_sft_qwen7b.py; only difference is
LoraConfig(use_dora=True, ...).
"""
from __future__ import annotations

import argparse, json, os, random, statistics, sys, time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np, torch

STAGE = "dora_sft_d4j_qwen7b"

SEQ_LEN = int(os.environ.get("PPO_Q7B_SEQ_LEN", "512"))
CONFIG = {
    "model": os.environ.get(
        "PPO_Q7B_MODEL",
        "${HF_HOME:-~/.cache/huggingface}/hub/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242",
    ),
    "lr": float(os.environ.get("PPO_Q7B_LR", "2e-5")),
    "epochs": int(os.environ.get("PPO_Q7B_EPOCHS", "1")),
    "lora_r": int(os.environ.get("PPO_Q7B_LORA_R", "32")),
    "lora_alpha": int(os.environ.get("PPO_Q7B_LORA_ALPHA", "16")),
    "lora_dropout": float(os.environ.get("PPO_Q7B_LORA_DROPOUT", "0.05")),
    "n_train": int(os.environ.get("PPO_Q7B_N_TRAIN", "800")),
    "seed": int(os.environ.get("PPO_Q7B_SEED", "42")),
    "data_path": os.environ.get(
        "PPO_Q7B_DATA",
        str(ROOT_DIR / "data" / "raw" / "dpo_defects4j_full_train_ast.jsonl"),
    ),
    "out_dir": os.environ.get(
        "PPO_Q7B_OUT",
        str(ROOT_DIR / "out" / "dora_v0_ast_real_reward"),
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
        "method": ("DoRA (Weight-Decomposed LoRA) SFT — no KeepLoRA, "
                   f"r={CONFIG['lora_r']} alpha={CONFIG['lora_alpha']}, "
                   f"magnitude vector learned per output channel"),
    }, indent=2))
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-data", type=Path, default=Path(CONFIG["data_path"]))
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
    print(f"[{STAGE}] 4-bit base + DoRA r={CONFIG['lora_r']} "
          f"alpha={CONFIG['lora_alpha']} (use_dora=True)")
    pol = _build_4bit(CONFIG["model"])
    pol.config.use_cache = False
    pol = prepare_model_for_kbit_training(pol, use_gradient_checkpointing=True)
    try: pol.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception: pass
    pol = get_peft_model(pol, LoraConfig(
        r=CONFIG["lora_r"], lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        target_modules=LORA_TARGET, bias="none",
        task_type="CAUSAL_LM",
        use_dora=True,        # *** the DoRA switch ***
    ))
    n_train = sum(p.numel() for p in pol.parameters() if p.requires_grad)
    print(f"[{STAGE}] trainable: {n_train:,} (DoRA adds magnitude vector)")

    with open(a.raw_data) as f:
        records = [json.loads(l) for l in f if l.strip()]
    idx = list(range(len(records)))
    random.Random(CONFIG["seed"]).shuffle(idx)
    train_idx = idx[:CONFIG["n_train"]]

    opt = torch.optim.AdamW([p for p in pol.parameters() if p.requires_grad],
                            lr=CONFIG["lr"], betas=(0.9, 0.95))
    losses = []
    t0 = time.time()
    pol.train()
    for step, i in enumerate(train_idx):
        rec = records[i]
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
        if step % 20 == 0 or step + 1 == len(train_idx):
            print(f"[{STAGE}] step {step+1}/{len(train_idx)} loss={l.item():.4f} "
                  f"mean50={statistics.mean(losses[-50:]):.4f} "
                  f"elapsed={int(time.time()-t0)}s")
    a_ = save_adapter(pol, a.out_dir, CONFIG["model"])
    (a_ / "completed.flag").touch()
    print(f"[{STAGE}] done. last50 loss = {statistics.mean(losses[-50:]):.4f}")
    print('✅ DoRA done')
    return 0


if __name__ == "__main__":
    sys.exit(main())
