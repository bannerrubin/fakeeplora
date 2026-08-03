"""DPO baseline on Qwen2.5-Coder-7B-Instruct for Defects4J AST repair.

Constructs preference pairs from training data: `chosen` is the gold
output, `rejected` is gold with `CONFIG["reject_noise"]` fraction of
tokens replaced by random vocabulary tokens (a strong negative).

DPO loss:
    L = -logsigmoid(β · (log π(chosen) − log π(rejected) − log π_ref(chosen) + log π_ref(rejected)))

Reference model = base with adapter disabled (PEFT).
"""
from __future__ import annotations

import argparse, json, os, random, statistics, sys, time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np, torch
import torch.nn.functional as F

STAGE = "dpo_d4j_qwen7b"

SEQ_LEN = int(os.environ.get("PPO_Q7B_SEQ_LEN", "512"))
CONFIG = {
    "model": os.environ.get(
        "PPO_Q7B_MODEL",
        "${HF_HOME:-~/.cache/huggingface}/hub/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242",
    ),
    "lr":           float(os.environ.get("PPO_Q7B_LR", "5e-6")),
    "beta_dpo":     float(os.environ.get("PPO_Q7B_BETA_DPO", "0.1")),
    "epochs":       int(os.environ.get("PPO_Q7B_EPOCHS", "1")),
    "lora_r":       int(os.environ.get("PPO_Q7B_LORA_R", "32")),
    "lora_alpha":   int(os.environ.get("PPO_Q7B_LORA_ALPHA", "16")),
    "lora_dropout": float(os.environ.get("PPO_Q7B_LORA_DROPOUT", "0.05")),
    "n_train":      int(os.environ.get("PPO_Q7B_N_TRAIN", "200")),
    "reject_noise": float(os.environ.get("PPO_Q7B_REJECT_NOISE", "0.30")),
    "seed":         int(os.environ.get("PPO_Q7B_SEED", "42")),
    "data_path": os.environ.get(
        "PPO_Q7B_DATA",
        str(ROOT_DIR / "data" / "raw" / "dpo_defects4j_full_train_ast.jsonl"),
    ),
    "out_dir": os.environ.get(
        "PPO_Q7B_OUT",
        str(ROOT_DIR / "out" / "dpo_v0_ast_real_reward"),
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


def _build_prompt(tokenizer, user_text, max_len):
    chat = tokenizer.apply_chat_template(
        [{"role":"user","content":user_text}], tokenize=False, add_generation_prompt=True)
    return tokenizer(chat, add_special_tokens=False, truncation=True,
                     max_length=max_len, return_tensors="pt")["input_ids"].squeeze(0)


def _build_completion(tokenizer, text, max_len, device="cuda"):
    ids = tokenizer(text, add_special_tokens=False, truncation=True,
                    max_length=max_len, return_tensors="pt")["input_ids"].squeeze(0)
    if tokenizer.eos_token_id is not None:
        ids = torch.cat([ids, torch.tensor([tokenizer.eos_token_id])])
    return ids.to(device)


def _random_corrupt(ids, p, vocab_size, rng):
    """Replace `p * len(ids)` random tokens with random vocab tokens."""
    out = ids.clone().cpu()
    n = max(1, int(len(out) * p))
    idxs = rng.sample(range(len(out)), min(n, len(out)))
    for i in idxs:
        out[i] = torch.tensor(rng.randrange(0, vocab_size))
    return out.to("cuda")


def _log_prob(model, prompt_ids, comp_ids):
    full = torch.cat([prompt_ids, comp_ids]).unsqueeze(0)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(full).logits
    pred = logits[:, prompt_ids.size(0)-1:full.size(1)-1, :].float()
    lp = F.log_softmax(pred, dim=-1)
    g_ids = comp_ids.unsqueeze(0)
    return torch.gather(lp, dim=-1, index=g_ids.unsqueeze(-1)).squeeze(-1).sum()


def save_adapter(model, out_dir, base):
    a = out_dir / f"{STAGE}_adapter"
    a.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(a))
    (a / "stage_meta.json").write_text(json.dumps({
        "stage": STAGE, "base_model": base,
        "lora_target_modules": LORA_TARGET,
        "method": (f"DPO baseline (no KeepLoRA). chosen=gold, "
                   f"rejected=corrupted-gold (token noise p={CONFIG['reject_noise']}, β={CONFIG['beta_dpo']})"),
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

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    print(f"[{STAGE}] 4-bit base + LoRA r={CONFIG['lora_r']} α={CONFIG['lora_alpha']}")
    policy = _build_4bit(CONFIG["model"])
    policy.config.use_cache = False
    policy = prepare_model_for_kbit_training(policy, use_gradient_checkpointing=False)
    try: policy.gradient_checkpointing_disable()
    except Exception: pass
    policy = get_peft_model(policy, LoraConfig(
        r=CONFIG["lora_r"], lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        target_modules=LORA_TARGET, bias="none", task_type="CAUSAL_LM"))
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"[{STAGE}] trainable: {n_train:,}")
    reference = policy

    with open(a.raw_data) as f:
        records = [json.loads(l) for l in f if l.strip()]
    idx = list(range(len(records)))
    rng = random.Random(CONFIG["seed"])
    rng.shuffle(idx)
    train_idx = idx[:CONFIG["n_train"]]

    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],
                            lr=CONFIG["lr"], betas=(0.9, 0.95))
    vocab_size = tok.vocab_size

    losses, margins = [], []
    t0 = time.time()
    for step, i in enumerate(train_idx):
        rec = records[i]
        user = rec["input"]
        gold = rec.get("output", "")
        if gold.startswith("```java"): gold = gold[len("```java"):].strip()
        if gold.endswith("```"): gold = gold[:-3].strip()

        prompt_ids = _build_prompt(tok, user, SEQ_LEN).to("cuda")
        chosen_ids = _build_completion(tok, gold, SEQ_LEN)
        rejected_ids = _random_corrupt(chosen_ids, CONFIG["reject_noise"],
                                      vocab_size, rng)

        try:
            policy_chosen_logp = _log_prob(policy, prompt_ids, chosen_ids)
            policy_rejected_logp = _log_prob(policy, prompt_ids, rejected_ids)
            with torch.no_grad():
                with reference.disable_adapter():
                    ref_chosen_logp = _log_prob(reference, prompt_ids, chosen_ids)
                    ref_rejected_logp = _log_prob(reference, prompt_ids, rejected_ids)
        except Exception as e:
            print(f"[warn] step {step} failed: {e}", file=sys.stderr)
            continue

        pi_logratios = policy_chosen_logp - policy_rejected_logp
        ref_logratios = ref_chosen_logp - ref_rejected_logp
        loss = -F.logsigmoid(CONFIG["beta_dpo"] * (pi_logratios - ref_logratios)).mean()
        margins.append((pi_logratios - ref_logratios).item())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in policy.parameters() if p.requires_grad], 1.0)
        opt.step()

        losses.append(loss.item())
        del policy_chosen_logp, policy_rejected_logp, ref_chosen_logp, ref_rejected_logp
        torch.cuda.empty_cache()

        if step % 10 == 0 or step + 1 == len(train_idx):
            print(f"[{STAGE}] step {step+1}/{len(train_idx)} "
                  f"loss={loss.item():.4f} margin={statistics.mean(margins[-10:]):+.3f} "
                  f"mean_loss={statistics.mean(losses[-20:]):.4f} "
                  f"elapsed={int(time.time()-t0)}s")

    a_ = save_adapter(policy, a.out_dir, CONFIG["model"])
    (a_ / "completed.flag").touch()
    print(f"[{STAGE}] done. last20 loss={statistics.mean(losses[-20:]):.4f}, "
          f"final margin={statistics.mean(margins[-20:]):+.3f}")
    print('✅ DPO done')
    return 0


if __name__ == "__main__":
    sys.exit(main())
