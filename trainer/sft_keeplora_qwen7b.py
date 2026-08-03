"""v9 — Pure SFT (cross-entropy) with KeepLoRA structure (no PPO).

This is the **honest test of KeepLoRA**.  The paper assumes supervised
loss; v1-v8 used PPO + KeepLoRA combinations, all of which failed
because PPO's sparse/high-variance reward signal misaligns with
KeepLoRA's "frozen-A + B-only + clean gradient" assumption (see
COMPARISON_REPORT_KEEPLORA_AST.md §6 for the full diagnosis).

v9 strictly follows the paper's recipe:
1. Compute policy gradient ∇W on a small supervised batch (forward +
   backward + cross-entropy on gold tokens).
2. SVD(Ĝᵀ) → take top-r right singular vectors → A_init (frozen).
3. B_init = 0.
4. Freeze A.requires_grad=False; B.requires_grad=True.
5. Train **only B** with cross-entropy loss on gold tokens.
6. No PPO, no advantage, no KL penalty, no hybrid loss — just plain
   supervised learning with the LoRA path narrowed to span(A).

Differences from v1-v8:
- v1-v6 used supervised gradient for **both** A init (via SVD) and
  bound B via PPO. v9 uses SFT-on-gold for B.
- v7 PPO-native already dropped the supervised step but kept PPO.
- v8 mixed SFT + PPO hybrid loss. v9 is **pure SFT** — the most
  faithful implementation of KeepLoRA's actual training recipe.

If v9 ≥ base (17/51): KeepLoRA works on D4J when given clean gradient
signal, and the failure mode is PPO-specific. Worth integrating into
RLHF pipelines via SFT warmup + SFT-tail.
If v9 < 17/51: KeepLoRA itself doesn't help D4J; the entire research
direction should be abandoned.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn.functional as F

from core.runtime import ensure_workspace
from trainer.keeplora_modules import keeplora_init_from_grad

STAGE = "sft_v9_keeplora_d4j_qwen7b"

SEQ_LEN = int(os.environ.get("PPO_Q7B_SEQ_LEN", "512"))
CONFIG = {
    "model": os.environ.get(
        "PPO_Q7B_MODEL",
        "${HF_HOME:-~/.cache/huggingface}/hub/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242",
    ),
    "lr":           float(os.environ.get("PPO_Q7B_LR", "2e-5")),         # LLaVA paper α=16 uses 2e-5
    "epochs":       int(os.environ.get("PPO_Q7B_EPOCHS", "1")),
    "batch_size":   int(os.environ.get("PPO_Q7B_BATCH", "1")),
    "lora_r":       int(os.environ.get("PPO_Q7B_LORA_R", "32")),
    "lora_alpha":   int(os.environ.get("PPO_Q7B_LORA_ALPHA", "16")),    # scaling=0.5 (LLaVA style)
    "lora_dropout": float(os.environ.get("PPO_Q7B_LORA_DROPOUT", "0.05")),
    "n_grad_prompts": int(os.environ.get("PPO_Q7B_KEEPLORA_N_GRAD", "32")),  # for KeepLoRA init
    "n_train":      int(os.environ.get("PPO_Q7B_N_TRAIN", "800")),       # 800 SFT steps (= ~1 epoch on 1142 records)
    "seed":         int(os.environ.get("PPO_Q7B_SEED", "42")),
    "data_path":    os.environ.get("PPO_Q7B_DATA",
        str(ROOT_DIR / "data" / "raw" / "dpo_defects4j_full_train_ast.jsonl")),
    "out_dir":      os.environ.get(
        "PPO_Q7B_OUT",
        str(ROOT_DIR / "out" / "sft_keeplora_v9_ast_real_reward")),
}

LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_4bit_model(model_name: str):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    return AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb_cfg, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="sdpa",
    )


def _build_supervised(tokenizer, rec: dict, seq_len: int):
    """Same as ppo_keeplora — (input_ids[1,T], labels[1,T]) with prompt masked to -100."""
    user_text = rec["input"]
    gold = rec.get("output", "")
    if gold.startswith("```java"):
        gold = gold[len("```java"):].strip()
    if gold.endswith("```"):
        gold = gold[:-3].strip()
    chat_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False, add_generation_prompt=True,
    )
    prompt_ids = tokenizer(chat_prompt, add_special_tokens=False,
                           truncation=True, max_length=seq_len,
                           return_tensors="pt")["input_ids"][0]
    gold_ids = tokenizer(gold, add_special_tokens=False,
                         truncation=True, max_length=seq_len,
                         return_tensors="pt")["input_ids"][0]
    eos = tokenizer.eos_token_id
    if eos is not None:
        gold_ids = torch.cat([gold_ids, torch.tensor([eos], dtype=gold_ids.dtype)])
    input_ids = torch.cat([prompt_ids, gold_ids]).unsqueeze(0)
    labels = input_ids.clone()
    labels[0, :prompt_ids.size(0)] = -100
    return input_ids, labels


def save_adapter(model, out_dir: Path, base_name: str):
    adapter_dir = out_dir / f"{STAGE}_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    (adapter_dir / "stage_meta.json").write_text(json.dumps({
        "stage": STAGE,
        "base_model": base_name,
        "lora_target_modules": LORA_TARGET_MODULES,
        "method": ("v9 pure SFT + KeepLoRA (paper-faithful): "
                   "A from SVD(supervised-gradient) + W_p projection, "
                   "B=0, A frozen, **only B trained via cross-entropy on gold tokens**, "
                   "no PPO at all"),
    }, indent=2), encoding="utf-8")
    return adapter_dir


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-data", type=Path, default=Path(CONFIG["data_path"]))
    ap.add_argument("--out-dir", type=Path, default=Path(CONFIG["out_dir"]))
    return ap.parse_args()


def main():
    args = parse_args()
    ensure_workspace()
    seed_everything(CONFIG["seed"])
    if not torch.cuda.is_available():
        print("[error] CUDA is required.", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Tokenizer
    print(f"[{STAGE}] loading tokenizer for {CONFIG['model']}")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # 2) Policy (4-bit + LoRA r=32)
    print(f"[{STAGE}] loading 4-bit base + LoRA r={CONFIG['lora_r']} "
          f"α={CONFIG['lora_alpha']}")
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    policy = _build_4bit_model(CONFIG["model"])
    policy.config.use_cache = False
    # KeepLoRA paper doesn't specify GC; for pure SFT with bf16,
    # GC is unnecessary (no scaling-factor amplification).
    policy = prepare_model_for_kbit_training(policy, use_gradient_checkpointing=False)
    try: policy.gradient_checkpointing_disable()
    except Exception: pass
    lora_cfg = LoraConfig(
        r=CONFIG["lora_r"], lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        target_modules=LORA_TARGET_MODULES,
        bias="none", task_type="CAUSAL_LM",
    )
    policy = get_peft_model(policy, lora_cfg)
    print(f"[{STAGE}] BEFORE KeepLoRA: trainable params = "
          f"{sum(p.numel() for p in policy.parameters() if p.requires_grad):,}")

    # 3) Data
    print(f"[{STAGE}] loading data from {args.raw_data}")
    with args.raw_data.open("r") as f:
        records = [json.loads(ln) for ln in f if ln.strip()]
    indices_full = list(range(len(records)))
    random.Random(CONFIG["seed"]).shuffle(indices_full)
    print(f"[{STAGE}]   {len(records)} records")

    # 4) KeepLoRA init: A from supervised gradient SVD + W_p projection, B=0
    n_grad = min(CONFIG["n_grad_prompts"], len(indices_full))
    grad_records = [records[i] for i in indices_full[:n_grad]]
    print(f"[{STAGE}] KeepLoRA init: estimating ∇W on {n_grad} prompts, "
          f"SVD → A init, B=0, A frozen")
    kl_stats = keeplora_init_from_grad(
        policy, tokenizer, grad_records,
        n_grad_prompts=n_grad,
        seq_len=SEQ_LEN,
        seed=CONFIG["seed"],
    )
    for k_, v_ in kl_stats.items():
        print(f"[{STAGE}]   KeepLoRA.{k_} = {v_}")
    n_train_after = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"[{STAGE}] AFTER KeepLoRA: trainable params = {n_train_after:,} "
          f"(≈ 44M = B only)")

    (args.out_dir / "ke eplora_init_stats.json").write_text(
        json.dumps(kl_stats, indent=2), encoding="utf-8")

    # 5) Optimizer (only sees lora_B parameters)
    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=CONFIG["lr"], betas=(0.9, 0.95), weight_decay=0.0,
    )

    # 6) Pure SFT training loop (cross-entropy on gold tokens)
    print(f"[{STAGE}] starting SFT (cross-entropy only) on B with lr={CONFIG['lr']}")
    n_train_use = min(CONFIG["n_train"], len(indices_full) - n_grad)
    train_indices = indices_full[n_grad : n_grad + n_train_use]
    train_start = time.time()
    losses = []
    for epoch in range(CONFIG["epochs"]):
        epoch_start = time.time()
        # re-shuffle each epoch
        random.Random(CONFIG["seed"] + epoch).shuffle(train_indices)
        for step, idx in enumerate(train_indices):
            rec = records[idx]
            input_ids, labels = _build_supervised(tokenizer, rec, SEQ_LEN)
            input_ids = input_ids.to("cuda")
            labels = labels.to("cuda")
            optimizer.zero_grad(set_to_none=True)
            out = policy(input_ids=input_ids, labels=labels)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in policy.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            losses.append(loss.item())
            if step % 20 == 0 or step + 1 == len(train_indices):
                gpu = torch.cuda.memory_reserved() / 1e9
                elapsed = time.time() - epoch_start
                print(f"[{STAGE}] epoch {epoch + 1} step {step + 1}/{len(train_indices)} "
                      f"loss={loss.item():.4f}  "
                      f"mean_loss={statistics.mean(losses[-50:]):.4f}  "
                      f"gpu={gpu:.1f}GB  elapsed={int(elapsed)}s  "
                      f"total={int(time.time()-train_start)}s")
        print(f"[{STAGE}] epoch {epoch + 1} done in {int(time.time() - epoch_start)}s")

    total = time.time() - train_start
    print(f"[{STAGE}] SFT done in {int(total)}s. mean loss "
          f"({len(losses)} steps) = {statistics.mean(losses):.4f}, "
          f"last 50 = {statistics.mean(losses[-50:]):.4f}")

    # 7) Save adapter
    adapter_path = save_adapter(policy, args.out_dir, CONFIG["model"])
    (adapter_path / "completed.flag").touch()
    print(f"[{STAGE}] adapter saved to {adapter_path}")
    print('✅ "v9 SFT + KeepLoRA 完成"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
