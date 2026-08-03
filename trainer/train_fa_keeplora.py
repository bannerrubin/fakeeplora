"""Train FA-KeepLoRA on the D4J train set.

This is the FA-KeepLoRA counterpart to plain_sft_qwen7b.py:
  - Same QLoRA-4bit base
  - Same AdamW, lr=2e-5, 1 epoch, LoRA-target list
  - LoRA r=32 alpha=16 is replaced by
        Format Adapter:   r=16 alpha=32 (free / unconstrained)
        Logic  Adapter:   r=32 alpha=16 (KeepLoRA-constrained,
                                          A_L frozen from SVD-of-inputs)

Stage name: fa_keeplora_v0_d4j_qwen7b
Output: out/fa_keeplora_v0/{adapter, merged}/

Run:
  python -u trainer/train_fa_keeplora.py
"""
from __future__ import annotations

import argparse, json, os, random, sys, time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np, torch

STAGE = "fa_keeplora_v0_d4j_qwen7b"

SEQ_LEN = int(os.environ.get("FAKEEPLORA_SEQ_LEN", "1024"))

CONFIG = {
    "model": os.environ.get(
        "FAKEEPLORA_MODEL",
        "${HF_HOME:-~/.cache/huggingface}/hub/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242",
    ),
    "lr": float(os.environ.get("FAKEEPLORA_LR", "2e-5")),
    "epochs": int(os.environ.get("FAKEEPLORA_EPOCHS", "1")),
    "r_format": int(os.environ.get("FAKEEPLORA_R_F", "16")),
    "alpha_format": int(os.environ.get("FAKEEPLORA_A_F", "32")),
    "r_logic": int(os.environ.get("FAKEEPLORA_R_L", "32")),
    "alpha_logic": int(os.environ.get("FAKEEPLORA_A_L", "16")),
    "lora_dropout": float(os.environ.get("FAKEEPLORA_DROPOUT", "0.05")),
    "n_train": int(os.environ.get("FAKEEPLORA_N_TRAIN", "1142")),
    "seed": int(os.environ.get("FAKEEPLORA_SEED", "42")),
    "data_path": os.environ.get(
        "FAKEEPLORA_DATA",
        str(ROOT_DIR / "data" / "raw" / "dpo_defects4j_full_train_ast.jsonl"),
    ),
    "out_dir": os.environ.get(
        "FAKEEPLORA_OUT",
        str(ROOT_DIR / "out" / "fa_keeplora_v0"),
    ),
    "svd_init_path": os.environ.get(
        "FAKEEPLORA_SVD_INIT",
        "",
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
        dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa")


def _build_supervised(tokenizer, rec, seq_len):
    """Mirror plain_sft_qwen7b._build_supervised."""
    user = rec["input"]
    gold = rec.get("output", "")
    if gold.startswith("```java"): gold = gold[len("```java"):].strip()
    if gold.endswith("```"): gold = gold[:-3].strip()
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False,
        add_generation_prompt=True)
    p = tokenizer(chat, add_special_tokens=False, truncation=True,
                  max_length=seq_len, return_tensors="pt")["input_ids"][0]
    g = tokenizer(gold, add_special_tokens=False, truncation=True,
                  max_length=seq_len, return_tensors="pt")["input_ids"][0]
    if tokenizer.eos_token_id is not None:
        g = torch.cat([g, torch.tensor([tokenizer.eos_token_id], dtype=g.dtype)])
    ids = torch.cat([p, g]).unsqueeze(0)
    lab = ids.clone(); lab[0, :p.size(0)] = -100
    return ids, lab


def save_adapter_and_merged(model, tokenizer, out_dir, base_name):
    """Save (1) the FA-KeepLoRA wrapper as a state_dict, and (2) a merged
    HF model dir that has the effective ΔW baked into the base weight."""
    adir = out_dir / f"{STAGE}_adapter"
    adir.mkdir(parents=True, exist_ok=True)
    # save only the trainable adapter weights (we don't want to save
    # the full QLoRA-quantized base because we want to merge into a
    # bf16 base for evaluation)
    from trainer.fa_keeplora_modules import FAKeepLoRALinear
    ad = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            ad[n] = p.detach().cpu()
    torch.save(ad, adir / "fa_keeplora_adapter.pt")
    (adir / "adapter_config.json").write_text(json.dumps({
        "stage": STAGE, "base_model": base_name,
        "target_modules": LORA_TARGET,
        "r_format": CONFIG["r_format"], "alpha_format": CONFIG["alpha_format"],
        "r_logic": CONFIG["r_logic"], "alpha_logic": CONFIG["alpha_logic"],
        "dropout": CONFIG["lora_dropout"],
        "method": "FA-KeepLoRA: Free Format Adapter r={rF} + KeepLoRA-constrained Logic Adapter r={rL}".format(
            rF=CONFIG["r_format"], rL=CONFIG["r_logic"]),
    }, indent=2))
    (adir / "stage_meta.json").write_text(json.dumps({
        "stage": STAGE, "base_model": base_name,
        "lora_target_modules": LORA_TARGET,
        "method": ("FA-KeepLoRA — Format Adapter (free) r={rF} α={aF} + "
                   "Logic Adapter (KeepLoRA-constrained) r={rL} α={aL}, "
                   "trained by CE on gold tokens for {ep} epoch(s)").format(
            rF=CONFIG["r_format"], aF=CONFIG["alpha_format"],
            rL=CONFIG["r_logic"], aL=CONFIG["alpha_logic"],
            ep=CONFIG["epochs"]),
    }, indent=2))

    # also save merged (full-precision) model for inference
    mdir = out_dir / f"{STAGE}_merged"
    mdir.mkdir(parents=True, exist_ok=True)
    # merge FA-KeepLoRA into the base weights
    from trainer.fa_keeplora_modules import merge_fa_keeplora
    n = merge_fa_keeplora(model)
    LOG.info(f"[merge] merged {n} layers; saving merged model to {mdir}")
    # The merged model is now a plain HF model.  Save it as bf16 (we have
    # 32+ GB GPU after merging, so this is fine).
    # We need a fresh, full-precision base model to merge INTO, so we can't
    # trust the 4-bit weights.  However, merge_fa_keeplora adds delta to
    # the existing base weight (4-bit packed values converted on the fly
    # to bf16), so the merged weight is bf16-valued.
    model.save_pretrained(str(mdir), safe_serialization=True)
    tokenizer.save_pretrained(str(mdir))
    return adir, mdir


def main():
    LOG_FORMAT = "[%(asctime)s] %(levelname)s %(name)s: %(message)s"
    logging.basicConfig(format=LOG_FORMAT, level=logging.INFO)
    LOG = logging.getLogger("train_fa_keeplora")

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--r_format", type=int, default=None)
    ap.add_argument("--r_logic", type=int, default=None)
    ap.add_argument("--alpha_format", type=int, default=None)
    ap.add_argument("--alpha_logic", type=int, default=None)
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--data", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--no_merge", action="store_true",
                    help="skip merged-model save (only save adapter)")
    args = ap.parse_args()

    # allow CLI overrides of CONFIG
    for k in ("epochs", "lr", "r_format", "alpha_format",
              "r_logic", "alpha_logic", "n_train"):
        v = getattr(args, k, None)
        if v is not None: CONFIG[k] = v
    if args.data: CONFIG["data_path"] = args.data
    if args.out: CONFIG["out_dir"] = args.out

    LOG.info(f"CONFIG = {json.dumps(CONFIG, indent=2)}")
    out_dir = Path(CONFIG["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(CONFIG["seed"])

    # ---- load records ----
    with open(CONFIG["data_path"]) as f:
        records = [json.loads(l) for l in f if l.strip()][:CONFIG["n_train"]]
    LOG.info(f"loaded {len(records)} training records")

    # ---- build QLoRA base ----
    LOG.info(f"loading base model: {CONFIG['model']}")
    model = _build_4bit(CONFIG["model"])
    LOG.info(f"GPU mem after load: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # ---- tokenize (precompute) ----
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CONFIG["model"])
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    SUPERVISED = []
    t0 = time.time()
    for i, r in enumerate(records):
        try:
            ids, lab = _build_supervised(tok, r, SEQ_LEN)
            SUPERVISED.append((ids, lab))
        except Exception as e:
            LOG.warning(f"skip row {i}: {e}")
    LOG.info(f"prepared {len(SUPERVISED)} supervised samples in {int(time.time()-t0)}s")

    # ---- patch model with FA-KeepLoRA ----
    from trainer.fa_keeplora_modules import (
        patch_model_with_fa_keeplora, trainable_param_summary,
    )

    # load SVD init if available
    svd_init = None
    if CONFIG["svd_init_path"] and Path(CONFIG["svd_init_path"]).exists():
        LOG.info(f"loading SVD init from {CONFIG['svd_init_path']}")
        svd_init = torch.load(CONFIG["svd_init_path"], map_location="cpu", weights_only=False)
        LOG.info(f"loaded {len(svd_init)} SVD init tensors")
    else:
        LOG.info("no SVD init provided; A_L will use random init")

    n_wrap = patch_model_with_fa_keeplora(
        model, LORA_TARGET,
        r_format=CONFIG["r_format"], r_logic=CONFIG["r_logic"],
        alpha_format=CONFIG["alpha_format"], alpha_logic=CONFIG["alpha_logic"],
        lora_dropout=CONFIG["lora_dropout"],
        A_logic_inits=svd_init,
    )
    LOG.info(f"wrapped {n_wrap} Linear layers as FA-KeepLoRA")
    LOG.info(f"trainable: {trainable_param_summary(model)}")

    # gradient checkpointing for memory
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    # ---- optimizer (AdamW, only trainable params) ----
    trainable = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(trainable, lr=CONFIG["lr"], weight_decay=0.0)
    n_steps = len(SUPERVISED) * CONFIG["epochs"]
    sched = torch.optim.lr_scheduler.LinearLR(
        optim, start_factor=1.0, end_factor=0.1, total_iters=n_steps)

    # ---- training loop ----
    model.train()
    losses = []
    step_t0 = time.time()
    step = 0
    for ep in range(CONFIG["epochs"]):
        random.shuffle(SUPERVISED)
        for i, (ids, lab) in enumerate(SUPERVISED):
            ids = ids.to(model.device); lab = lab.to(model.device)
            out = model(input_ids=ids, labels=lab)
            loss = out.loss
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optim.step()
            sched.step()
            losses.append(loss.item())
            step += 1
            if step % 20 == 0 or step == n_steps:
                avg = sum(losses[-20:]) / max(len(losses[-20:]), 1)
                LOG.info(
                    f"[ep {ep+1}/{CONFIG['epochs']}] step {step}/{n_steps} "
                    f"loss={avg:.4f} lr={sched.get_last_lr()[0]:.2e} "
                    f"elapsed={int(time.time()-step_t0)}s"
                )

    # ---- save ----
    LOG.info("training complete; saving...")
    save_adapter_and_merged(
        model, tok, out_dir, CONFIG["model"],
    ) if not args.no_merge else None
    LOG.info("DONE")


if __name__ == "__main__":
    import logging
    main()
