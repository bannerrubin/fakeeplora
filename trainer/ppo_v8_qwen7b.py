"""v8 — PPO+SFT hybrid with KeepLoRA structure.

Implements the three suggestions chosen by the user:

- **Suggestion 1 (PPO+SFT hybrid loss)** — `loss = (1-α_sft)·ppo_loss + α_sft·CE(gold)`,
  α_sft = 0.3.  The SFT term anchors the model to the gold format (```java
  + valid Java syntax) so PPO cannot drift into English-explanation mode
  (which was the v1-v7 failure pattern).

- **Suggestion 3 (K=8 + group-baseline advantage)** — K=8 rollouts per
  prompt; advantage = (R_i − mean(R_group))/std(R_group).  Reduces
  advantage variance by ~K=8× compared to v1-v7 (which used K=1 with
  batch-mean baseline, the noisiest possible estimator).

- **Suggestion 4 (SFT warm-up phase)** — Phase 1 (30 steps of standard
  cross-entropy on gold tokens) before PPO.  Phases teach the model to
  emit Java code blocks first; PPO then refines within that subspace.

KeepLoRA structure (kept from v7, the PPO-native variant):
- A = random orthogonal matrix in W_p^⊥ (drawn once at init)
- B = 0 (PEFT default)
- A's gradient is projected onto W_p^⊥ via register_hook at every step
- B trains freely

Combined forward:
  loss = (1−α)·[−adv·log π + β_kl·KL] + α·CE(model(prompt+gold), gold)
  one .backward() call — projection hooks fire for both terms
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
from trainer.keeplora_modules import (
    compute_Wp_from_base,
    init_a_random_in_wp_perp,
    register_a_grad_projector,
)

STAGE = "ppo_v8_keep_d4j_qwen7b"

SEQ_LEN = int(os.environ.get("PPO_Q7B_SEQ_LEN", "512"))
CONFIG = {
    "model": os.environ.get(
        "PPO_Q7B_MODEL",
        "${HF_HOME:-~/.cache/huggingface}/hub/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242",
    ),
    "lr": float(os.environ.get("PPO_Q7B_LR", "1e-5")),
    "beta_kl": float(os.environ.get("PPO_Q7B_BETA_KL", "0.001")),
    "alpha_sft": float(os.environ.get("PPO_Q7B_ALPHA_SFT", "0.3")),
    "n_warmup": int(os.environ.get("PPO_Q7B_N_WARMUP", "30")),
    "n_prompts_phase2": int(os.environ.get("PPO_Q7B_N_PHASE2", "60")),
    "k_samples": int(os.environ.get("PPO_Q7B_K", "4")),
    "lora_r": int(os.environ.get("PPO_Q7B_LORA_R", "32")),
    "lora_alpha": int(os.environ.get("PPO_Q7B_LORA_ALPHA", "16")),
    "lora_dropout": float(os.environ.get("PPO_Q7B_LORA_DROPOUT", "0.05")),
    "max_new": int(os.environ.get("PPO_Q7B_MAX_NEW", "256")),
    "temperature": float(os.environ.get("PPO_Q7B_TEMP", "0.8")),
    "top_p": float(os.environ.get("PPO_Q7B_TOP_P", "0.95")),
    "seed": int(os.environ.get("PPO_Q7B_SEED", "42")),
    "data_path": os.environ.get(
        "PPO_Q7B_DATA",
        str(ROOT_DIR / "data" / "raw" / "dpo_defects4j_full_train_ast.jsonl"),
    ),
    "out_dir": os.environ.get(
        "PPO_Q7B_OUT",
        str(ROOT_DIR / "out" / "ppo_qwen7b_v8_ast_real_reward"),
    ),
}

LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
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
    """Build (input_ids[1,T], labels[1,T]) teacher-forcing gold output.
    Prompt portion is masked to -100 so loss is only on the gold region.
    """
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


class QwenDataset:
    def __init__(self, raw_path: Path, tokenizer, seq_len: int):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        with raw_path.open("r") as f:
            self.records = [json.loads(ln) for ln in f if ln.strip()]

    def __len__(self) -> int:
        return len(self.records)

    def _build_chat(self, user_text: str) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False, add_generation_prompt=True,
        )

    def get_batch(self, indices):
        raw, golds, toks = [], [], []
        for i in indices:
            r = self.records[i]
            chat = self._build_chat(r["input"])
            ids = self.tokenizer(chat, add_special_tokens=False, truncation=True,
                                max_length=self.seq_len, padding="max_length",
                                return_tensors="pt")["input_ids"].squeeze(0)
            toks.append(ids)
            raw.append(r["input"])
            gold = r["output"]
            if gold.startswith("```java"):
                gold = gold[len("```java"):].strip()
            if gold.endswith("```"):
                gold = gold[:-3].strip()
            golds.append(gold)
        return raw, golds, toks


def _compute_log_prob_fwd(model, input_ids, gen_ids):
    """Return sum-of-log-prob per row (same as keep_lora friend's)."""
    P = input_ids.size(1); G = gen_ids.size(1)
    pad_id = model.config.pad_token_id or model.config.eos_token_id
    gi = gen_ids.clone().long()
    mask = (gi != pad_id).long()
    full = torch.cat([input_ids, gen_ids], dim=1)
    with torch.enable_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(full).logits
    pred_logits = logits[:, P - 1: P - 1 + G, :].float()
    log_probs = F.log_softmax(pred_logits, dim=-1)
    gathered = torch.gather(
        log_probs, dim=-1,
        index=gi.unsqueeze(-1),
    ).squeeze(-1)
    return (gathered * mask).sum(dim=-1)  # [B]


def _sample_k(policy, tokenizer, prompt_ids, k, max_new, temperature, top_p):
    B = prompt_ids.size(0)
    expanded = prompt_ids.repeat_interleave(k, dim=0).to("cuda")
    with torch.inference_mode():
        gen = policy.generate(
            input_ids=expanded, max_new_tokens=max_new,
            do_sample=True, temperature=temperature, top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.05,
        )
    new_tokens = gen[:, prompt_ids.size(1):]
    texts = [tokenizer.decode(ids, skip_special_tokens=True) for ids in gen]
    return new_tokens, texts


def load_reward_func(reward_module: str = None):
    if reward_module is None:
        reward_module = os.environ.get(
            "PPO_Q7B_REWARD_MODULE", "trainer/reward_ast_defects4j.py",
        )
    path = Path(reward_module)
    if not path.is_absolute():
        path = ROOT_DIR / path
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("ppo_reward_mod", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    from functools import partial
    if hasattr(mod, "reward_func"):
        return partial(mod.reward_func, mode="defects4j")
    raise AttributeError(f"{path} has no reward_func")


def save_adapter(model, out_dir: Path, base_name: str):
    adapter_dir = out_dir / f"{STAGE}_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    (adapter_dir / "stage_meta.json").write_text(json.dumps({
        "stage": STAGE,
        "base_model": base_name,
        "lora_target_modules": LORA_TARGET_MODULES,
        "method": ("v8 PPO+SFT hybrid + KeepLoRA structure: "
                   "Suggestion 1 (PPO+SFT hybrid α=0.3) + "
                   "Suggestion 3 (K=8 group-baseline) + "
                   "Suggestion 4 (SFT warm-up 30 steps before PPO); "
                   "A random orthogonal in W_p^⊥ with gradient projection"),
    }, indent=2), encoding="utf-8")
    return adapter_dir


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-data", type=Path, default=Path(CONFIG["data_path"]))
    ap.add_argument("--out-dir", type=Path, default=Path(CONFIG["out_dir"]))
    return ap.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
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
    # v8 needs to fit K rollouts + SFT gold forward through policy + reference in
    # 44 GB.  Re-enable gradient checkpointing (no supervised hooks to break it
    # this time; v1-v2's GC conflict was specific to the supervised-hook design).
    policy = prepare_model_for_kbit_training(policy, use_gradient_checkpointing=True)
    try:
        policy.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception:
        pass
    lora_cfg = LoraConfig(
        r=CONFIG["lora_r"], lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        target_modules=LORA_TARGET_MODULES,
        bias="none", task_type="CAUSAL_LM",
    )
    policy = get_peft_model(policy, lora_cfg)
    reference = policy  # shared; PEFT disable_adapter for KL ref

    n_train_init = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"[{STAGE}] BEFORE v8 init: trainable params = {n_train_init:,}")

    # 3) v8 init: W_p from base + random orthogonal A in W_p^⊥ + B=0
    print(f"[{STAGE}] v8 init: computing W_p from base weights (one-time)...")
    wp_cache = compute_Wp_from_base(policy)
    init_a_random_in_wp_perp(policy, wp_cache, seed=CONFIG["seed"])
    with torch.no_grad():
        for m in policy.modules():
            if hasattr(m, "lora_B"):
                for ad in m.lora_B:
                    m.lora_B[ad].weight.zero_()
    n_hooks = register_a_grad_projector(policy, wp_cache)

    # ensure both A and B have requires_grad (A is constrained via hooks only)
    for m in policy.modules():
        if hasattr(m, "lora_A"):
            for ad in m.lora_A:
                m.lora_A[ad].weight.requires_grad_(True)
            for ad in m.lora_B:
                m.lora_B[ad].weight.requires_grad_(True)

    n_train_after = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"[{STAGE}] AFTER v8 init: trainable = {n_train_after:,} "
          f"(A={n_train_after // 2:,} constrained by {n_hooks} W_p^⊥ grad-projection hooks; "
          f"B={n_train_after // 2:,} free)")

    # 4) Data
    print(f"[{STAGE}] loading data from {args.raw_data}")
    dataset = QwenDataset(args.raw_data, tokenizer, SEQ_LEN)

    # 5) Reward function
    print(f"[{STAGE}] loading reward_func from trainer/reward_ast_defects4j.py")
    reward_func = load_reward_func()

    # 6) Optimizer (sees A and B LoRA params)
    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=CONFIG["lr"], betas=(0.9, 0.95), weight_decay=0.0,
    )

    train_start = time.time()

    # ========================================================================
    # PHASE 1 — SFT warm-up (Suggestion 4)
    # ========================================================================
    rng_warmup = random.Random(CONFIG["seed"] + 100)
    warmup_indices = rng_warmup.sample(range(len(dataset)), CONFIG["n_warmup"])
    print(f"[{STAGE}] Phase 1: SFT warm-up, n_warmup={CONFIG['n_warmup']}, "
          f"lr={CONFIG['lr']}, CE on gold tokens")
    policy.train()
    phase1_loss_log = []
    phase1_start = time.time()
    for step, idx in enumerate(warmup_indices):
        rec = dataset.records[idx]
        ids, labels = _build_supervised(tokenizer, rec, SEQ_LEN)
        ids = ids.to("cuda"); labels = labels.to("cuda")
        optimizer.zero_grad(set_to_none=True)
        out = policy(input_ids=ids, labels=labels)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in policy.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        phase1_loss_log.append(loss.item())
        if step % 5 == 0 or step + 1 == len(warmup_indices):
            print(f"[{STAGE}] Phase 1 step {step + 1}/{len(warmup_indices)} "
                  f"loss={loss.item():.4f} "
                  f"mean_loss={statistics.mean(phase1_loss_log):.4f} "
                  f"elapsed={int(time.time() - phase1_start)}s")

    phase1_time = time.time() - phase1_start
    print(f"[{STAGE}] Phase 1 done in {int(phase1_time)}s. "
          f"Now starting Phase 2 (PPO+K={CONFIG['k_samples']} hybrid).")

    # ========================================================================
    # PHASE 2 — PPO with K=8 group-baseline + hybrid SFT loss
    # ========================================================================
    rng_phase2 = random.Random(CONFIG["seed"] + 200)
    warmup_set = set(warmup_indices)
    remaining_indices = [i for i in range(len(dataset)) if i not in warmup_set]
    phase2_indices = rng_phase2.sample(
        remaining_indices, CONFIG["n_prompts_phase2"])

    print(f"[{STAGE}] Phase 2: n={CONFIG['n_prompts_phase2']} prompts × "
          f"K={CONFIG['k_samples']} rollouts, "
          f"α_sft={CONFIG['alpha_sft']}, β_kl={CONFIG['beta_kl']}")
    all_rewards, all_pg, all_kls = [], [], []
    phase2_start = time.time()
    for step, idx in enumerate(phase2_indices):
        rec = dataset.records[idx]
        raw_prompts, golds, tok_prompts = dataset.get_batch([idx])
        prompt_ids = torch.stack(tok_prompts, dim=0)

        K = CONFIG["k_samples"]

        # 2.1 K rollouts
        t0 = time.time()
        gen_ids, gen_texts = _sample_k(
            policy, tokenizer, prompt_ids, K,
            max_new=CONFIG["max_new"],
            temperature=CONFIG["temperature"],
            top_p=CONFIG["top_p"],
        )
        t_gen = time.time() - t0

        # 2.2 Rewards on K rollouts
        t0 = time.time()
        try:
            flat_prompts = raw_prompts * K
            flat_labels = golds * K
            out_r = reward_func(gen_texts, flat_prompts, flat_labels)
            rewards = out_r["rewards"].to("cuda", dtype=torch.float32)
        except Exception as e:
            print(f"[warn] reward failed: {e}", file=sys.stderr)
            rewards = torch.zeros(K, device="cuda")
        t_reward = time.time() - t0

        # 2.3 K=8 group-baseline advantage (Suggestion 3)
        m_r = float(rewards.mean().item())
        std_r = float(rewards.std().item())
        if std_r < 1e-4:
            std_r = 1e-4
        adv_norm = (rewards - m_r) / std_r

        # 2.4 PPO forward: get policy_logp (with grad) and ref_logp (no grad)
        t0 = time.time()
        expanded_prompts = prompt_ids.repeat_interleave(K, dim=0).to("cuda")
        policy_logp = _compute_log_prob_fwd(policy, expanded_prompts, gen_ids)
        with torch.no_grad():
            with reference.disable_adapter():
                ref_logp = _compute_log_prob_fwd(reference, expanded_prompts, gen_ids)
        kl = (policy_logp - ref_logp).detach()
        t_fwd = time.time() - t0

        # 2.5 SFT forward on gold (with grad) — single forward, no K× scaling
        t0 = time.time()
        gold_ids, gold_labels = _build_supervised(tokenizer, rec, SEQ_LEN)
        gold_ids = gold_ids.to("cuda"); gold_labels = gold_labels.to("cuda")
        sft_out = policy(input_ids=gold_ids, labels=gold_labels)
        sft_loss = sft_out.loss
        t_sft = time.time() - t0

        # 2.6 Hybrid loss (Suggestion 1) — single .backward() call,
        # A's grad projection hooks fire once per backward.
        ppo_loss = -(adv_norm * policy_logp).mean() + CONFIG["beta_kl"] * kl.mean()
        loss = (1.0 - CONFIG["alpha_sft"]) * ppo_loss + CONFIG["alpha_sft"] * sft_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in policy.parameters() if p.requires_grad], 1.0)
        optimizer.step()

        all_rewards.extend(rewards.detach().cpu().tolist())
        all_pg.extend(adv_norm.detach().cpu().tolist())
        all_kls.extend(kl.detach().cpu().tolist())

        # free
        for v in (policy_logp, ref_logp, kl, ppo_loss, sft_loss):
            if v is not None:
                del v
        torch.cuda.empty_cache()

        if step % 2 == 0 or step + 1 == len(phase2_indices):
            print(
                f"[{STAGE}] Phase 2 step {step + 1}/{len(phase2_indices)} "
                f"loss={loss.item():.4f} ppo={ppo_loss.item():.4f} "
                f"sft={sft_loss.item():.4f} R={m_r:.3f} std(R)={std_r:.3f} "
                f"KL={kl.mean().item():.3f} "
                f"t_gen={t_gen:.1f}s t_rew={t_reward:.1f}s "
                f"t_fwd={t_fwd:.1f}s t_sft={t_sft:.1f}s "
                f"elapsed={int(time.time() - phase2_start)}s"
            )

    total = time.time() - train_start
    print(f"[{STAGE}] Phase 2 done in {int(time.time() - phase2_start)}s; "
          f"total {int(total)}s")
    print(f"[{STAGE}] mean reward (Phase 2) = {statistics.mean(all_rewards):.4f} "
          f"(last 20: {statistics.mean(all_rewards[-20:]):.4f})")
    print(f"[{STAGE}] mean adv = {statistics.mean(all_pg):.4f}, "
          f"mean KL = {statistics.mean(all_kls):.4f}")

    # save
    adapter_path = save_adapter(policy, args.out_dir, CONFIG["model"])
    (adapter_path / "completed.flag").touch()
    print(f"[{STAGE}] adapter saved to {adapter_path}")
    print('✅ "v8 PPO+SFT hybrid + KeepLoRA 完成"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
