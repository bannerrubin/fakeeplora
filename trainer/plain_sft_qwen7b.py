"""Plain SFT on Qwen2.5-Coder-7B-Instruct — no KeepLoRA.

The cleanest baseline: train LoRA r=32 alpha=16 with cross-entropy on
gold tokens, *no* KeepLoRA structure (no SVD init, no A freeze, no W_p
projection).  This is the right control for our KeepLoRA study: an
otherwise-identical SFT run that does NOT use KeepLoRA tells us whether
the v1-v9 collapses are due to KeepLoRA or to other factors
(noise in the gradient, K=1 PPO reward, etc.).

Identical to sft_keeplora_qwen7b.py with two changes:
- No `keeplora_init_from_grad` call.  A stays at PEFT default
  (kaiming, small-norm), B stays 0, both fully trainable.
- No `requires_grad_(False)` on lora_A: both A and B optimize.
"""
from __future__ import annotations

import argparse, json, os, random, statistics, sys, time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np, torch

STAGE = "plain_sft_d4j_qwen7b"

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
        str(ROOT_DIR / "out" / "plain_sft_v0_ast_real_reward"),
    ),
}

LORA_TARGET = ["q_proj", "k_proj", "v_proj", "o_proj",
               "gate_proj", "up_proj", "down_proj"]


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def _build_4bit(name):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    return AutoModelForCausalLM.from_pretrained(
        name,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True),
        dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")


def _build_supervised(tokenizer, rec, seq_len):
    user = rec["input"]
    gold = rec.get("output", "")
    if gold.startswith("```java"): gold = gold[len("```java"):].strip()
    if gold.endswith("```"): gold = gold[:-3].strip()
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    p = tokenizer(chat, add_special_tokens=False, truncation=True,
                  max_length=seq_len, return_tensors="pt")["input_ids"][0]
    g = tokenizer(gold, add_special_tokens=False, truncation=True,
                  max_length=seq_len, return_tensors="pt")["input_ids"][0]
    if tokenizer.eos_token_id is not None:
        g = torch.cat([g, torch.tensor([tokenizer.eos_token_id], dtype=g.dtype)])
    ids = torch.cat([p, g]).unsqueeze(0)
    lab = ids.clone(); lab[0, :p.size(0)] = -100
    return ids, lab


def save_adapter(model, out_dir, base_name):
    adir = out_dir / f"{STAGE}_adapter"
    adir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adir))
    (adir / "stage_meta.json").write_text(json.dumps({
        "stage": STAGE, "base_model": base_name,
        "lora_target_modules": LORA_TARGET,
        "method": ("plain SFT (CE on gold), LoRA r=32 alpha=16, NO KeepLoRA — "
                   "the no-KeepLoRA control for v9 SFT+KeepLoRA"),
    }, indent=2))
    return adir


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
    print(f"[{STAGE}] 4-bit base + LoRA r={CONFIG['lora_r']} "
          f"alpha={CONFIG['lora_alpha']} — NO KeepLoRA")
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
    print(f"[{STAGE}] trainable: {n_train:,}  (no KeepLoRA: A & B both free)")

    with open(a.raw_data) as f:
        records = [json.loads(l) for l in f if l.strip()]
    idx = list(range(len(records)))
    random.Random(CONFIG["seed"]).shuffle(idx)
    train_idx = idx[:CONFIG["n_train"]]

    opt = torch.optim.AdamW([p for p in pol.parameters() if p.requires_grad],
                            lr=CONFIG["lr"], betas=(0.9, 0.95))
    pol.train()
    losses = []
    t0 = time.time()
    for step, i in enumerate(train_idx):
        ids, lab = _build_supervised(tok, records[i], SEQ_LEN)
        ids = ids.to("cuda"); lab = lab.to("cuda")
        opt.zero_grad(set_to_none=True)
        out = pol(input_ids=ids, labels=lab)
        l = out.loss
        l.backward()
        torch.nn.utils.clip_grad_norm_([p for p in pol.parameters() if p.requires_grad], 1.0)
        opt.step()
        losses.append(l.item())
        if step % 20 == 0 or step + 1 == len(train_idx):
            print(f"[{STAGE}] step {step+1}/{len(train_idx)} loss={l.item():.4f} "
                  f"mean50={statistics.mean(losses[-50:]):.4f} "
                  f"elapsed={int(time.time()-t0)}s")
    print(f"[{STAGE}] done in {int(time.time()-t0)}s. last50 loss={statistics.mean(losses[-50:]):.4f}")
    ap_ = save_adapter(pol, a.out_dir, CONFIG["model"])
    (ap_ / "completed.flag").touch()
    print('✅ plain SFT done')
    return 0


if __name__ == "__main__":
    sys.exit(main())
