"""PPO/REINFORCE-baseline on Qwen2.5-Coder-7B-Instruct with **KeepLoRA**.

Structurally identical to ``trainer.ppo_qwen7b.py`` — same REINFORCE-with-
group-baseline loss, same Defects4J real-reward module, same LR / KL / K.
The *only* divergence is the LoRA initialisation: instead of letting
PEFT's default ``kaiming_uniform`` + zero-B init stand, we

1. estimate ∇_W L on 8 training prompts (with adapters disabled, so the
   gradient only flows through the base linear weights);
2. do ``U S V = svd_lowrank(W_grad)`` and re-set every LoRA pair to the
   top-r rank approximation of that gradient;
3. **freeze A**, train only B.

After that, the rest of the loop is the same PPO recipe as
``ppo_qwen7b.py``.  By KeepLoRA Proposition 3.1, this means every
gradient step's ΔW lies in span(lora_A), which is the *residualised*
update direction — i.e. it does not touch the pre-trained model's
principal component subspace, mitigating catastrophic forgetting.

Usage
-----
    cd /mnt/diskone/dpo/train_llm
    bash scripts/run_ppo_keeplora_ast_real_reward.sh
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

# ---------------------------------------------------------------------------
# Paths and config (mirrors ppo_qwen7b.py)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn.functional as F

from core.runtime import ensure_workspace
from trainer.keeplora_modules import keeplora_init_from_grad

STAGE = "ppo_keeplora_defects4j_qwen7b"

SEQ_LEN = int(os.environ.get("PPO_Q7B_SEQ_LEN", "512"))
CONFIG = {
    "model":        os.environ.get("PPO_Q7B_MODEL",
                                    "${HF_HOME:-~/.cache/huggingface}/hub/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242"),
    "lr":           float(os.environ.get("PPO_Q7B_LR", "1e-5")),
    "epochs":       int(os.environ.get("PPO_Q7B_EPOCHS", "1")),
    "beta_kl":      float(os.environ.get("PPO_Q7B_BETA_KL", "0.001")),
    "beta_a":       float(os.environ.get("PPO_Q7B_BETA_A", "10.0")),
    "batch_size":   int(os.environ.get("PPO_Q7B_BATCH", "1")),
    "k_samples":    int(os.environ.get("PPO_Q7B_K", "1")),
    "max_new":      int(os.environ.get("PPO_Q7B_MAX_NEW", "384")),
    "temperature":  float(os.environ.get("PPO_Q7B_TEMP", "0.8")),
    "top_p":        float(os.environ.get("PPO_Q7B_TOP_P", "0.95")),
    "lora_r":       int(os.environ.get("PPO_Q7B_LORA_R", "32")),
    "lora_alpha":   int(os.environ.get("PPO_Q7B_LORA_ALPHA", "16")),
    "lora_dropout": float(os.environ.get("PPO_Q7B_LORA_DROPOUT", "0.05")),
    "seed":         int(os.environ.get("PPO_Q7B_SEED", "42")),
    "n_prompts":    int(os.environ.get("PPO_Q7B_N_PROMPTS", "200")),
    "n_grad_prompts": int(os.environ.get("PPO_Q7B_KEEPLORA_N_GRAD", "8")),
    "data_path":    os.environ.get(
        "PPO_Q7B_DATA",
        str(ROOT_DIR / "data" / "raw" / "dpo_defects4j_full_train_ast.jsonl"),
    ),
    "out_dir":      os.environ.get(
        "PPO_Q7B_OUT",
        str(ROOT_DIR / "out" / "ppo_qwen7b_keeplora_ast_real_reward"),
    ),
}


LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


# ---------------------------------------------------------------------------
# Reward function loader (same as ppo_qwen7b.py)
# ---------------------------------------------------------------------------
def load_reward_func(reward_module: str = None, reward_mode: str = "defects4j") -> callable:
    if reward_module is None:
        reward_module = os.environ.get("PPO_Q7B_REWARD_MODULE",
                                        "trainer/reward_ast_defects4j.py")
    path = Path(reward_module)
    if not path.is_absolute():
        path = ROOT_DIR / path
    if not path.exists():
        raise FileNotFoundError(f"reward module not found: {path}")
    spec = importlib.util.spec_from_file_location("ppo_reward_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from functools import partial
    if hasattr(mod, "reward_func"):
        return partial(mod.reward_func, mode=reward_mode)
    raise AttributeError(f"{path} has no reward_func")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_4bit_model(model_name: str):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    return AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_cfg,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )


def _gather_log_probs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# Dataset — same shape as ppo_qwen7b
# ---------------------------------------------------------------------------
class Qwen7bPPODataset:
    def __init__(self, raw_path: Path, tokenizer, seq_len: int):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        with raw_path.open("r", encoding="utf-8") as f:
            self.records = [json.loads(ln) for ln in f if ln.strip()]

    def __len__(self) -> int:
        return len(self.records)

    def _build_chat_prompt(self, user_text: str) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False, add_generation_prompt=True,
        )

    def get_batch(self, indices: list[int]) -> tuple[list[str], list[str], list[torch.Tensor]]:
        raw_prompts, gold_labels, tok_prompts = [], [], []
        for i in indices:
            r = self.records[i]
            chat_prompt = self._build_chat_prompt(r["input"])
            ids = self.tokenizer(
                chat_prompt, add_special_tokens=False, truncation=True,
                max_length=self.seq_len, padding="max_length",
                return_tensors="pt",
            )["input_ids"].squeeze(0)
            tok_prompts.append(ids)
            raw_prompts.append(r["input"])
            gold = r["output"]
            if gold.startswith("```java"):
                gold = gold[len("```java"):].strip()
            if gold.endswith("```"):
                gold = gold[:-3].strip()
            gold_labels.append(gold)
        return raw_prompts, gold_labels, tok_prompts


def sample_k(policy, tokenizer, prompt_ids: torch.Tensor, k: int,
             max_new: int, temperature: float, top_p: float) -> tuple[torch.Tensor, list[str]]:
    B = prompt_ids.size(0)
    expanded = prompt_ids.repeat_interleave(k, dim=0).to("cuda")
    with torch.inference_mode():
        gen = policy.generate(
            input_ids=expanded,
            max_new_tokens=max_new,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.05,
        )
    new_tokens = gen[:, prompt_ids.size(1):]
    texts = [tokenizer.decode(ids, skip_special_tokens=True) for ids in gen]
    return new_tokens, texts


def compute_log_prob(model, input_ids: torch.Tensor, gen_ids: torch.Tensor,
                     chunk_size: int = 1) -> torch.Tensor:
    P = input_ids.size(1)
    G = gen_ids.size(1)
    pad_id = model.config.pad_token_id or model.config.eos_token_id
    gen_idx_all = gen_ids.clone().long()
    mask_all = (gen_idx_all != pad_id).long()
    out = []
    for i in range(0, input_ids.size(0), chunk_size):
        ids = input_ids[i:i + chunk_size]
        gids = gen_ids[i:i + chunk_size]
        full = torch.cat([ids, gids], dim=1)
        with torch.enable_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(full).logits
        pred_logits = logits[:, P - 1: P - 1 + G, :].float()
        log_probs = F.log_softmax(pred_logits, dim=-1)
        gathered = torch.gather(log_probs, dim=-1,
                                index=gen_idx_all[i:i + chunk_size].unsqueeze(-1)).squeeze(-1)
        out.append((gathered * mask_all[i:i + chunk_size]).sum(dim=-1))
    return torch.cat(out, dim=0)


def save_adapter(model, out_dir: Path, base_name: str) -> Path:
    adapter_dir = out_dir / f"{STAGE}_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    (adapter_dir / "stage_meta.json").write_text(json.dumps({
        "stage": STAGE,
        "base_model": base_name,
        "lora_target_modules": LORA_TARGET_MODULES,
        "method": "KeepLoRA (frozen A, SVD-init from task gradient)",
    }, indent=2), encoding="utf-8")
    return adapter_dir


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-data", type=Path, default=Path(CONFIG["data_path"]))
    ap.add_argument("--out-dir",  type=Path, default=Path(CONFIG["out_dir"]))
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    ensure_workspace()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(CONFIG["seed"])
    if not torch.cuda.is_available():
        print("[error] CUDA is required.", file=sys.stderr)
        return 1

    adapter_dir = args.out_dir / f"{STAGE}_adapter"
    if (adapter_dir / "completed.flag").exists():
        print(f"[{STAGE}] adapter already exists at {adapter_dir}, skipping.")
        return 0

    # 1) Tokenizer
    print(f"[{STAGE}] loading tokenizer for {CONFIG['model']}")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # 2) Policy (4-bit + LoRA, trainable)
    print(f"[{STAGE}] loading policy (4-bit + LoRA r={CONFIG['lora_r']})")
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    policy = _build_4bit_model(CONFIG["model"])
    policy.config.use_cache = False
    # Gradient checkpointing disabled for KeepLoRA runs: the supervised
    # pass in keeplora_init_from_grad changes lora_A.requires_grad mid-
    # graph, and a subsequent GC recompute then chokes on metadata
    # mismatch.  4-bit + LoRA r=32 on a 7B model fits in 46 GB without GC.
    policy = prepare_model_for_kbit_training(policy, use_gradient_checkpointing=False)
    try:
        policy.gradient_checkpointing_disable()
    except Exception:
        pass
    lora_cfg = LoraConfig(
        r=CONFIG["lora_r"], lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        target_modules=LORA_TARGET_MODULES,
        bias="none", task_type="CAUSAL_LM",
    )
    policy = get_peft_model(policy, lora_cfg)
    print(f"[{STAGE}] BEFORE KeepLoRA: trainable params = "
          f"{sum(p.numel() for p in policy.parameters() if p.requires_grad):,}")

    # 3) Reference — share the policy model with adapter DISABLED
    print(f"[{STAGE}] reference = policy (PEFT disable_adapter trick)")
    reference = policy

    # 4) Data
    print(f"[{STAGE}] loading data from {args.raw_data}")
    dataset = Qwen7bPPODataset(args.raw_data, tokenizer, SEQ_LEN)
    n_use = min(CONFIG["n_prompts"], len(dataset))
    print(f"[{STAGE}]   {len(dataset)} records; subsampling {n_use}")
    indices = list(range(len(dataset)))
    random.Random(CONFIG["seed"]).shuffle(indices)
    indices = indices[:n_use]

    # ===========================================================================
    # **KeepLoRA step**: estimate ∇_W on a few prompts, SVD-init A, freeze A.
    # ===========================================================================
    n_grad = min(CONFIG["n_grad_prompts"], len(indices))
    grad_records = [dataset.records[i] for i in indices[:n_grad]]
    print(f"[{STAGE}] KeepLoRA: estimating ∇_W on {n_grad} prompts and "
          f"re-initialising every LoRA (A,B) pair via top-{CONFIG['lora_r']} SVD")
    kl_stats = keeplora_init_from_grad(
        policy, tokenizer, grad_records,
        n_grad_prompts=n_grad,
        seq_len=SEQ_LEN,
        seed=CONFIG["seed"],
    )
    for k_, v_ in kl_stats.items():
        print(f"[{STAGE}]   KeepLoRA.{k_} = {v_}")
    n_train_after = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"[{STAGE}] AFTER KeepLoRA: trainable params = {n_train_after:,}  "
          f"(≈ {n_train_after * 2 // 1000}k — should be half of BEFORE)")

    # Mode switch: 'supervised' = v5/v6 (SVD init + L2 penalty on A),
    #              'online'    = v7 (random-orthogonal-in-W_p^⊥ init + gradient projection, no L2).
    keeplora_mode = os.environ.get("PPO_Q7B_KEEPLORA_MODE", "supervised").lower()
    wp_cache = {}
    a_init_snapshot = []
    a_trainable_params = []
    b_trainable_params = []
    grad_projection_hooks = 0

    if keeplora_mode == "online":
        # ----- v7 PPO-native init -----
        from trainer.keeplora_modules import (compute_Wp_from_base,
                                              init_a_random_in_wp_perp,
                                              register_a_grad_projector)
        wp_cache = compute_Wp_from_base(policy)
        init_a_random_in_wp_perp(policy, wp_cache, seed=CONFIG["seed"])
        for module in policy.modules():
            if hasattr(module, "lora_A"):
                for ad in module.lora_A:
                    wA = module.lora_A[ad].weight
                    wB = module.lora_B[ad].weight
                    wA.requires_grad_(True)              # A trainable, but constrained by grad projection
                    wB.requires_grad_(True)              # B trainable, free
                    a_trainable_params.append(wA)
                    b_trainable_params.append(wB)
        grad_projection_hooks = register_a_grad_projector(policy, wp_cache)
        print(f"[{STAGE}] v7 (PPO-native): "
              f"{len(a_trainable_params)} lora_A trained w/ W_p^⊥ gradient projection "
              f"({grad_projection_hooks} hooks); "
              f"{len(b_trainable_params)} lora_B trained free; "
              f"no L2 penalty (β_a={CONFIG['beta_a']}).")
    else:
        # ----- v5/v6 supervised init -----
        for module in policy.modules():
            if hasattr(module, "lora_A"):
                for ad in module.lora_A:
                    wA = module.lora_A[ad].weight
                    wB = module.lora_B[ad].weight
                    wA.requires_grad_(True)               # unfreeze A
                    a_init_snapshot.append((id(wA), wA.detach().clone()))
                    a_trainable_params.append(wA)
                    b_trainable_params.append(wB)
        print(f"[{STAGE}] v5/v6 (supervised): {len(a_trainable_params)} lora_A "
              f"L2-penalised to SVD-init (β_a={CONFIG['beta_a']}); "
              f"{len(b_trainable_params)} lora_B free.")

    # Save the keeplora init stats next to the adapter dir
    (args.out_dir / "keeplora_init_stats.json").write_text(
        json.dumps(kl_stats, indent=2), encoding="utf-8"
    )

    # 5) Reward function
    print(f"[{STAGE}] loading reward_func from "
          f"{os.environ.get('PPO_Q7B_REWARD_MODULE', 'trainer/reward_ast_defects4j.py')}")
    reward_func = load_reward_func()

    # 6) Optimizer — only sees lora_B parameters
    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=CONFIG["lr"], betas=(0.9, 0.95), weight_decay=0.0,
    )

    # 7) Training loop (identical to ppo_qwen7b.py)
    print(f"[{STAGE}] starting PPO/REINFORCE w/ KeepLoRA: epochs={CONFIG['epochs']} "
          f"batch={CONFIG['batch_size']} K={CONFIG['k_samples']} "
          f"beta_kl={CONFIG['beta_kl']} lr={CONFIG['lr']}")
    n_batches = (n_use + CONFIG["batch_size"] - 1) // CONFIG["batch_size"]

    train_start = time.time()
    all_rewards, all_advantages, all_kls = [], [], []
    for epoch in range(CONFIG["epochs"]):
        epoch_rewards_mean = 0.0
        epoch_rewards_count = 0
        epoch_start = time.time()
        random.Random(CONFIG["seed"] + epoch).shuffle(indices)
        for step, batch_start in enumerate(range(0, n_use, CONFIG["batch_size"])):
            batch_idx = indices[batch_start: batch_start + CONFIG["batch_size"]]
            if not batch_idx:
                continue
            raw_prompts, gold_labels, tok_prompts = dataset.get_batch(batch_idx)
            prompt_ids = torch.stack(tok_prompts, dim=0)

            t0 = time.time()
            gen_ids, gen_texts = sample_k(
                policy, tokenizer, prompt_ids, CONFIG["k_samples"],
                max_new=CONFIG["max_new"],
                temperature=CONFIG["temperature"],
                top_p=CONFIG["top_p"],
            )
            t_gen = time.time() - t0

            t1 = time.time()
            try:
                flat_prompts, flat_labels = [], []
                for rp, gl in zip(raw_prompts, gold_labels):
                    flat_prompts.extend([rp] * CONFIG["k_samples"])
                    flat_labels.extend([gl] * CONFIG["k_samples"])
                out = reward_func(gen_texts, flat_prompts, flat_labels)
                rewards = out["rewards"].to("cuda", dtype=torch.float32)
                scores  = out["scores"].to("cuda", dtype=torch.float32)
            except Exception as e:
                print(f"[warn] reward_func failed: {e}", file=sys.stderr)
                rewards = torch.zeros(len(gen_texts), device="cuda")
                scores  = rewards
            t_reward = time.time() - t1

            BK = len(rewards)
            B  = len(batch_idx)
            K  = BK // B
            rewards_g = rewards.view(B, K)
            with torch.no_grad():
                m = float(rewards.mean().item())
                if epoch_rewards_count == 0:
                    epoch_rewards_mean = m
                else:
                    epoch_rewards_mean = (epoch_rewards_mean * epoch_rewards_count + m) / (epoch_rewards_count + 1)
                epoch_rewards_count += 1
            if K == 1:
                baseline = torch.full((B, 1), epoch_rewards_mean, device=rewards.device)
                std      = torch.ones((B, 1), device=rewards.device)
            else:
                baseline = rewards_g.mean(dim=1, keepdim=True)
                std      = rewards_g.std(dim=1, keepdim=True).clamp(min=1e-4)
            adv_norm = ((rewards_g - baseline) / std).view(-1)
            advantages = (rewards_g - baseline).view(-1)

            t2 = time.time()
            expanded_prompts = prompt_ids.repeat_interleave(K, dim=0).to("cuda")
            policy_logp = None
            ref_logp = None
            try:
                policy_logp = compute_log_prob(policy, expanded_prompts, gen_ids)
            except Exception as e:
                print(f"[warn] policy_log_prob failed: {e}", file=sys.stderr)
            t_fwd_policy = time.time() - t2

            t3 = time.time()
            kl = None
            try:
                with torch.no_grad():
                    with reference.disable_adapter():
                        ref_logp = compute_log_prob(reference, expanded_prompts, gen_ids)
                if policy_logp is not None and ref_logp is not None:
                    kl = (policy_logp - ref_logp).detach()
            except Exception as e:
                print(f"[warn] ref_log_prob failed: {e}", file=sys.stderr)
            t_fwd_ref = time.time() - t3

            if policy_logp is None:
                print("[warn] skipping optimizer step: policy_logp is None", file=sys.stderr)
                continue
            if kl is None:
                kl = torch.zeros_like(policy_logp).detach()

            if keeplora_mode == "online":
                # v7 PPO-native: pure PPO loss.  The W_p^⊥ subspace constraint
                # is enforced by gradient projection (registered hooks above),
                # so no extra L2 / KL term on A is needed.  B trains free.
                loss = (
                    -(adv_norm * policy_logp).mean()
                    + CONFIG["beta_kl"] * kl.mean()
                )
            else:
                # v5/v6 supervised: A is L2-pulled back to SVD init (β_a),
                # B is fully free, plus the standard PPO loss + KL.
                a_drift_sq = 0.0
                for (wA_id, wA_init), wA_cur in zip(a_init_snapshot, a_trainable_params):
                    diff = (wA_cur - wA_init)
                    a_drift_sq = a_drift_sq + (diff * diff).sum()
                a_drift_sq = a_drift_sq / max(1, len(a_trainable_params))
                loss = (
                    -(adv_norm * policy_logp).mean()
                    + CONFIG["beta_kl"] * kl.mean()
                    + CONFIG["beta_a"] * a_drift_sq
                )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in policy.parameters() if p.requires_grad], 1.0,
            )
            optimizer.step()

            all_rewards.extend(rewards.detach().cpu().tolist())
            all_advantages.extend(advantages.detach().cpu().tolist())
            all_kls.extend(kl.detach().cpu().tolist())

            for v in (loss, policy_logp, ref_logp, kl, expanded_prompts):
                if v is not None:
                    del v
            torch.cuda.empty_cache()

            if step % 5 == 0 or step + 1 == n_batches:
                gpu_mem = torch.cuda.memory_reserved() / 1e9
                mean_r  = float(rewards.mean().item())
                mean_a  = float(advantages.mean().item())
                mean_kl = float(kl.mean().item())
                elapsed = time.time() - epoch_start
                print(
                    f"[{STAGE}] epoch {epoch + 1} step {step + 1}/{n_batches} "
                    f"loss={loss.item():.4f}  R={mean_r:.3f}  A={mean_a:+.3f}  "
                    f"KL={mean_kl:.3f}  "
                    f"t_gen={t_gen:.1f}s t_fwd={t_fwd_policy:.1f}s+{t_fwd_ref:.1f}s t_reward={t_reward:.2f}s  "
                    f"gpu={gpu_mem:.1f}GB  elapsed={int(elapsed)}s"
                )

        epoch_elapsed = time.time() - epoch_start
        print(f"[{STAGE}] epoch {epoch + 1} done in {int(epoch_elapsed)}s")

    adapter_path = save_adapter(policy, args.out_dir, CONFIG["model"])
    (adapter_path / "completed.flag").touch()
    total = time.time() - train_start
    print(f"[{STAGE}] adapter saved to {adapter_path}")
    print(f"[{STAGE}] total time {int(total)}秒")
    print(f"[{STAGE}] final loss={loss.item():.4f}")
    print(f"[{STAGE}] mean reward (over training) = "
          f"{statistics.mean(all_rewards):.4f}  (last 100: {statistics.mean(all_rewards[-100:]):.4f})")
    print(f"[{STAGE}] mean advantage = {statistics.mean(all_advantages):.4f}")
    print(f"[{STAGE}] mean KL = {statistics.mean(all_kls):.4f}")
    print(f'✅ "Qwen 7B PPO/REINFORCE + KeepLoRA 完成"')
    return 0


if __name__ == "__main__":
    sys.exit(main())