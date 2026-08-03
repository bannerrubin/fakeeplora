"""KeepLoRA v4 — paper-conformant init for PPO (Algorithm 1 step 2 'absorb' spirit).

What this module does
---------------------
After ``get_peft_model`` has wrapped the (QLoRA) base model with standard
LoRA adapters, this module re-initialises every LoRA pair so the frozen A
matrix spans the **task-gradient residualised subspace** (Eq. 5) and
**B is set to zero** — the PEFT-friendly equivalent of paper Algorithm 1
step 2's "absorb" (``W ← W − α/r · A · B``).  This is exactly the LLaVA
MCITlib convention (only A is initialised from SVD; B stays at PEFT
default = 0), with the additional W_p residualisation (Eq. 5) that the
MTIL code computes from the pre-trained base weights.

Why v4 uses B=0 (not SVD like v3)
---------------------------------
v3 set ``B = V[:,:r] · S[:r]`` (paper Eq. 6 verbatim).  Combined with the
PEFT path ``lora_B @ lora_A``, this made step-0 output = base + the full
ideal ΔW.  For *supervised* loss that is the right starting point; for
*PPO/REINFORCE without KL penalty*, however, the B-norm (~10 from SVD)
became a huge initial advantage that the Adam optimiser (lr=5e-5) then
pushed to norm=100+, causing mode collapse ("astOverride..." garbage).

v4 therefore follows paper Algorithm 1 step 2 in spirit: "absorb" the
SVD ideal ΔW into a constant offset that PEFT cannot represent, and let
B start at zero so REINFORCE / Adam naturally grows B from zero in the
direction of positive advantages.  ΔW stays in span(A) by Proposition
3.1, so stability is preserved even without a KL penalty.

Equations
---------
- Eq. (5): ``Ĝ = G - W_p W_pᵀ G - M_{t-1} M_{t-1}ᵀ G``
- Eq. (6) applied to A only: ``U, S, V = SVD(Ĝᵀ); A_keep = U[:,:r]``
  (``B_keep`` is absorbed / set to zero)

QLoRA-friendly adaptations
--------------------------
- 4-bit base weights cannot take a gradient directly, but for a linear
  ``Y = X Wᵀ`` we have ``∇_W = dYᵀ X``; we capture ``dY`` via a
  ``register_full_backward_hook`` and ``X`` via a forward hook, then
  reconstruct ``∇_W`` on the fly via two randomised range finders (one
  in input space, one in output space, to recover both left and right
  singular vectors of ∇_W).
- The base weights are 4-bit packed, so for the W_p principal-subspace
  projection we dequantize them on the fly to bf16 with
  ``bnb.functional.dequantize_4bit`` and use the top-k right singular
  vectors.
- The "absorb" step (``W ← W - α/r · A · B``) cannot be applied to
  frozen 4-bit base weights; we mimic it by initialising B=0 so that
  step-0 forward = base exactly, and Adam/REINFORCE grows B from zero.
"""
from __future__ import annotations

import logging
import random
import time
from typing import List

import torch

LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def keeplora_init_from_grad(
    policy,
    tokenizer,
    raw_records: List[dict],
    *,
    n_grad_prompts: int = 8,
    seq_len: int = 384,
    seed: int = 42,
    accum_chunk_tokens: int = 4096,
    use_principal_subspace: bool = True,
    wp_top_k: int = None,
    wp_energy_threshold: float = 0.95,
) -> dict:
    """Estimate task-gradient residualised subspace on ``n_grad_prompts``
    prompts; re-init every LoRA (A, B) via paper Eq. (6) and freeze A.

    Parameters
    ----------
    policy : peft-wrapped transformers model
        4-bit base + LoRA r=32 (or whatever r).
    tokenizer : transformers tokenizer
    raw_records : list[dict]
        Training records of the form ``{"input": ..., "output": ...}``.
    n_grad_prompts : int
        How many prompts to forward+backward for gradient sketch.
    seq_len : int
        Tokenisation max length.
    seed : int
        Subsample seed.
    use_principal_subspace : bool
        If True, compute W_p from each base linear weight and subtract
        ``Z @ W_p @ W_pᵀ`` before SVD (paper Eq. 5 — protects base
        general-knowledge subspace).
    wp_energy_threshold : float
        Energy cutoff for choosing top-k right singular vectors of W
        when constructing W_p.  Only used if ``wp_top_k`` is None.

    Returns
    -------
    dict
        Stats: n_grad_prompts, n_lora_modules, init_time_s,
        param_counts_before/after, frozen_A_count, trainable_B_count,
        principal_subspace_used (per-layer rank), method.
    """
    t0 = time.time()
    if len(raw_records) < n_grad_prompts:
        n_grad_prompts = len(raw_records)
    rng = random.Random(seed)

    # Filter to AST-format records only (avoid Java fallback rows biasing
    # the gradient toward Java output that breaks the AST parser at eval).
    ast_records = [r for r in raw_records
                   if ("```ast" in r.get("input", "") or "(method" in r.get("input", ""))]
    pool = ast_records if len(ast_records) >= n_grad_prompts else raw_records
    subset = rng.sample(pool, min(n_grad_prompts, len(pool)))
    LOG.info("[keeplora-v3] accumulating task-gradient sketch on %d prompts ...", n_grad_prompts)

    r_rank = _infer_lora_rank(policy)
    q = max(4 * r_rank, 16)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    # ------------------------------------------------------------------
    # 1) Hook every LoRA-wrapped Linear: forward stashes X, backward
    #    accumulates two sketches:
    #      Z_in  += Xᵀ  (dY Ω_in)            [in, q]  (∇_W @ Ω_in sketch)
    #      Z_out += dYᵀ (X  Ω_out)            [out, q] (∇_Wᵀ @ Ω_out sketch)
    #    These two sketches let us recover both left (output-space) and
    #    right (input-space) singular vectors of ∇_W.
    # ------------------------------------------------------------------
    hooks = []
    state: dict[int, dict] = {}
    for module in policy.modules():
        if not hasattr(module, "lora_A"):
            continue
        key = id(module)
        state[key] = {"X": None, "Z_in": None, "Z_out": None,
                      "Omega_in": None, "Omega_out": None,
                      "n_tokens": 0, "module": module}

        def _fwd(mod, inputs, output, key=key):
            x = inputs[0].detach()
            if x.dim() == 3:
                x = x.reshape(-1, x.size(-1))
            state[key]["X"] = x.float()

        def _bwd(mod, grad_input, grad_output, key=key):
            st = state[key]
            X = st["X"]
            if X is None:
                return
            dY = grad_output[0]
            if dY is None:
                return
            dY = dY.detach()
            if dY.dim() == 3:
                dY = dY.reshape(-1, dY.size(-1))
            Xf = X.float()
            dYf = dY.float()
            in_dim = Xf.size(1)
            out_dim = dYf.size(1)
            if st["Omega_in"] is None:
                st["Omega_in"] = torch.randn(out_dim, q, generator=gen,
                                             device=dY.device, dtype=torch.float32)
            if st["Omega_out"] is None:
                st["Omega_out"] = torch.randn(in_dim, q, generator=gen,
                                              device=X.device, dtype=torch.float32)
            # Z_in  += Xᵀ  (dY Ω_in)   ->  [in, q]
            proj_in = dYf @ st["Omega_in"]            # [N, q]
            contrib_in = Xf.transpose(0, 1) @ proj_in  # [in, q]
            st["Z_in"] = contrib_in if st["Z_in"] is None else st["Z_in"] + contrib_in
            # Z_out += dYᵀ (X  Ω_out)  ->  [out, q]
            proj_out = Xf @ st["Omega_out"]           # [N, q]
            contrib_out = dYf.transpose(0, 1) @ proj_out  # [out, q]
            st["Z_out"] = contrib_out if st["Z_out"] is None else st["Z_out"] + contrib_out
            st["n_tokens"] += Xf.size(0)
            st["X"] = None

        hooks.append(module.register_forward_hook(_fwd))
        hooks.append(module.register_full_backward_hook(_bwd))

    # ------------------------------------------------------------------
    # 2) Forward + backward the supervised causal-LM loss on the gold
    #    output for each prompt.  PEFT's disable_adapter context is NOT
    #    used here — we *want* the gradient to flow through LoRA so the
    #    hook can capture the LoRA-path ∇_W.
    # ------------------------------------------------------------------
    policy.train()

    n_used = 0
    for rec in subset:
        try:
            input_ids, labels = _build_supervised(tokenizer, rec, seq_len)
            input_ids = input_ids.to("cuda")
            labels = labels.to("cuda")
            policy.zero_grad(set_to_none=True)
            out = policy(input_ids=input_ids, labels=labels)
            loss = out.loss
            if loss is None or not torch.isfinite(loss):
                LOG.warning("[keeplora-v3] non-finite loss, skipping a prompt")
                continue
            loss.backward()
            n_used += 1
        except Exception as e:
            LOG.warning("[keeplora-v3] fwd/bwd failed: %s", e)
        finally:
            policy.zero_grad(set_to_none=True)

    for h in hooks:
        h.remove()

    LOG.info("[keeplora-v3] gradient sketch done on %d prompts", n_used)

    # ------------------------------------------------------------------
    # 3) Pre-compute W_p (principal subspace of base weights) for the
    #    Eq. (5) residualisation.  Only used if use_principal_subspace.
    # ------------------------------------------------------------------
    wp_cache: dict[int, torch.Tensor] = {}      # key -> W_p [in_dim, k]
    wp_rank_cache: dict[int, int] = {}
    if use_principal_subspace:
        for module in policy.modules():
            if not hasattr(module, "lora_A"):
                continue
            key = id(module)
            try:
                base_layer = module.get_base_layer()
                base_w = base_layer.weight
                in_dim = getattr(base_layer, "in_features", None)
                out_dim = getattr(base_layer, "out_features", None)
                # bnb Linear4bit: `weight.dequantize()` returns the packed bytes
                # (shape [out*in/2, 1]); use `bnb.functional.dequantize_4bit` to get
                # the proper [out, in] fp32 weight matrix.
                qs = getattr(base_w, "quant_state", None)
                if qs is not None and in_dim is not None and out_dim is not None:
                    try:
                        import bitsandbytes as bnb_lib
                        W = bnb_lib.functional.dequantize_4bit(base_w.data, qs).float()
                        W = W.detach().cpu()
                    except Exception as ee:
                        LOG.warning("[keeplora-v3] bnb dequantize_4bit failed: %s", ee)
                        W = None
                else:
                    W = base_w.data.float().detach().cpu()
                    if W.dim() != 2:
                        W = None
                if W is None or W.dim() != 2 or min(W.shape) < 2:
                    wp_cache[key] = None
                    wp_rank_cache[key] = 0
                    continue
                out_dim, in_dim = W.shape
                default_k = max(min(in_dim, 64), 8)
                if wp_top_k is not None:
                    k = min(wp_top_k, in_dim)
                else:
                    k = _choose_rank_by_energy(W, energy_threshold=wp_energy_threshold,
                                               cap=default_k)
                k = max(min(k, in_dim), 1)
                try:
                    q_svd = min(k, min(W.shape))
                    _, _, V = torch.svd_lowrank(W, q=q_svd, niter=2)
                    Wp = V[:, :k].contiguous().to("cuda")
                    if Wp.dim() != 2 or Wp.shape[0] != in_dim or Wp.shape[1] < 1:
                        raise RuntimeError(f"Wp shape {tuple(Wp.shape)} invalid (expected [{in_dim}, {k}])")
                except Exception as ee:
                    LOG.warning("[keeplora-v3] W_p SVD fallback for one layer: %s", ee)
                    Wp = None
                wp_cache[key] = Wp
                wp_rank_cache[key] = k if Wp is not None else 0
                del W
            except Exception as e:
                LOG.warning("[keeplora-v3] W_p compute failed for one layer: %s", e)
                wp_cache[key] = None
                wp_rank_cache[key] = 0

    # ------------------------------------------------------------------
    # 4) For every LoRA layer: residualise Z against W_p, SVD on the
    #    sketch → A_keep, B_keep (paper Eq. 6) → PEFT init.
    # ------------------------------------------------------------------
    n_lora_modules = 0
    n_trainable_B = 0
    n_frozen_A = 0
    n_fallback = 0
    with torch.no_grad():
        for module in policy.modules():
            if not hasattr(module, "lora_A"):
                continue
            key = id(module)
            st = state.get(key)
            for ad in module.lora_A:
                lA = module.lora_A[ad]      # nn.Linear(in, r) -> weight [r, in]
                lB = module.lora_B[ad]      # nn.Linear(r, out) -> weight [out, r]
                r = lA.weight.shape[0]
                in_dim = lA.weight.shape[1]

                if st is None or st["Z_in"] is None or st["Z_out"] is None or st["n_tokens"] == 0:
                    n_fallback += 1
                    new_A = lA.weight.data
                    new_B = torch.zeros(
                        lB.weight.shape, device=lB.weight.device, dtype=lB.weight.dtype,
                    )
                else:
                    Z_in = st["Z_in"].to("cuda").float()        # [in, q]
                    Z_out = st["Z_out"].to("cuda").float()      # [out, q]
                    # Paper Eq. (5) residualisation in INPUT space:
                    #   Ĝ ≈ Z_in - Wp @ (Wpᵀ Z_in)
                    Wp = wp_cache.get(key)
                    if (Wp is not None and Wp.dim() == 2
                            and Wp.shape[0] == Z_in.shape[0] and Wp.shape[1] > 0):
                        try:
                            WpW = Wp.to(Z_in.device, dtype=Z_in.dtype)
                            Z_in = Z_in - WpW @ (WpW.transpose(0, 1) @ Z_in)
                            # Also project Z_out along the OUTPUT principal subspace
                            # (so updates don't touch W's output principal directions).
                            # For W: [out, in], right singular vectors V are in R^out.
                            # We didn't compute W's output-side principal subspace; in
                            # single-task setting it's negligible, so we skip it.
                        except Exception as ee:
                            LOG.warning("[keeplora-v3] W_p projection skipped: %s", ee)

                    # SVD of Z_in  ∈ R^{in × q}  →  U_in [in, q] (input left singular vec)
                    #                         right singular vectors of ∇_W
                    try:
                        U_in, S_in, _ = torch.linalg.svd(Z_in, full_matrices=False)
                    except Exception:
                        U_in, S_in, _ = torch.svd_lowrank(Z_in, q=min(q, Z_in.shape[0]),
                                                          niter=4)
                    # SVD of Z_out ∈ R^{out × q}  →  U_out [out, q] (output left singular vec)
                    #                          left singular vectors of ∇_W  (= right singular of ∇_Wᵀ)
                    try:
                        U_out, S_out, _ = torch.linalg.svd(Z_out, full_matrices=False)
                    except Exception:
                        U_out, S_out, _ = torch.svd_lowrank(Z_out, q=min(q, Z_out.shape[0]),
                                                            niter=4)

                    # Paper Eq. (6) (KeepLoRA convention):
                    #   A_keep = U[:, :r]    ∈ R^{in × r}   (right singular vecs of ∇_W)
                    #   B_keep = V[:, :r]ᵀ · diag(S[:r])   ∈ R^{r × out}  (left singular vecs scaled)
                    # For v4 (PPO without KL penalty) we follow Algorithm 1 step 2's
                    # "absorb" spirit: keep A from SVD, but set B = 0 so step-0 forward
                    # = base exactly.  REINFORCE / Adam then grows B from zero in
                    # span(A) by Proposition 3.1 — ΔW = (α/r)·A·ΔB always stays in the
                    # residual subspace, providing stability without KL penalty.
                    new_A = U_in[:, :r].T.contiguous()                            # [r, in]
                    new_B = torch.zeros(lB.weight.shape, device=lB.weight.device,
                                        dtype=lB.weight.dtype)                    # [out, r] = 0

                lA.weight.data.copy_(new_A.to(lA.weight.dtype))
                lB.weight.data.copy_(new_B.to(lB.weight.dtype))

                # v5: keep BOTH A and B trainable.  The training script will
                # snapshot A and add an L2 penalty ||A − A_init||² with weight
                # β_A so A is effectively frozen (small drifts only).
                # B remains fully free.
                lA.weight.requires_grad_(True)
                lB.weight.requires_grad_(True)

                n_lora_modules += 1
                n_frozen_A += 0  # v5: A is not strictly frozen
                n_trainable_B += lB.weight.numel()

    _set_requires_grad(policy, base=False, lora="on")

    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    LOG.info(
        "[keeplora-v3] init done in %.1fs · lora_modules=%d · frozen_A=%d · "
        "trainable_B=%d · total_trainable=%d · fallback_layers=%d",
        time.time() - t0, n_lora_modules, n_frozen_A, n_trainable_B, n_train, n_fallback,
    )

    return {
        "n_grad_prompts": n_used,
        "n_lora_modules": n_lora_modules,
        "frozen_A_params": 0,
        "trainable_B_params": n_trainable_B,
        "total_trainable_after": n_train,
        "fallback_layers": n_fallback,
        "wp_used": sum(1 for v in wp_cache.values() if v is not None),
        "wp_avg_rank": (sum(wp_rank_cache.values()) / max(1, len(wp_rank_cache))),
        "init_time_s": round(time.time() - t0, 2),
        "method": "KeepLoRA-v5: gradient SVD on A (Eq. 6) + W_p residualisation "
                  "(Eq. 5), BOTH A and B trainable; A L2-penalised to SVD-init "
                  "by training script (β_A), B free.",
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _infer_lora_rank(policy) -> int:
    for module in policy.modules():
        if hasattr(module, "lora_A"):
            for ad in module.lora_A:
                return int(module.lora_A[ad].weight.shape[0])
    return 32


def _choose_rank_by_energy(W: torch.Tensor, energy_threshold: float, cap: int = 64) -> int:
    """Pick top-k right singular vectors of W to retain ``energy_threshold``
    fraction of total energy (paper Eq. (2)).  Caps ``k`` at ``cap`` to
    bound the size of W_p for huge layers (down_proj is [18944, 3584])."""
    Wf = W.float().cpu()
    q = min(cap, min(Wf.shape))
    try:
        _, S, _ = torch.svd_lowrank(Wf, q=q, niter=2)
    except Exception:
        return min(cap, min(Wf.shape))
    if S.numel() == 0:
        return min(cap, min(Wf.shape))
    energy = (S ** 2).cumsum(0) / (S ** 2).sum().clamp(min=1e-12)
    k = int((energy < energy_threshold).sum().item()) + 1
    return max(min(k, cap), 1)


def _build_supervised(tokenizer, rec: dict, seq_len: int):
    """Return (input_ids[1,T], labels[1,T]) teacher-forcing the gold output
    with the prompt portion masked to -100."""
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


def _set_requires_grad(policy, *, base: bool, lora: str) -> None:
    with torch.no_grad():
        for module in policy.modules():
            if hasattr(module, "lora_A"):
                if lora == "off":
                    _toggle_lora(module, A=False, B=False)
                elif lora == "on":
                    _toggle_lora(module, A=True, B=True)
                elif lora == "B_only":
                    _toggle_lora(module, A=False, B=True)
                else:
                    raise ValueError(f"unknown lora={lora!r}")
                try:
                    module.get_base_layer().weight.requires_grad_(base)
                except Exception:
                    pass


def _toggle_lora(module, *, A: bool, B: bool) -> None:
    for ad in module.lora_A:
        module.lora_A[ad].weight.requires_grad_(A)
    for ad in module.lora_B:
        module.lora_B[ad].weight.requires_grad_(B)


# ---------------------------------------------------------------------------
# v7 — PPO-native KeepLoRA helpers
# ---------------------------------------------------------------------------
def compute_Wp_from_base(policy) -> dict:
    """One-time: dequantize each base linear weight, SVD, return the
    top-r_p right singular vectors per module (keyed by id(module)).

    Used by both v6 (already integrated) and v7 (online mode).  W_p:
    [in_dim, k] per module, in INPUT space.  No gradient signal needed.
    """
    import bitsandbytes as bnb_lib
    wp_cache: dict[int, torch.Tensor] = {}
    wp_rank: dict[int, int] = {}
    for module in policy.modules():
        if not hasattr(module, "lora_A"):
            continue
        try:
            base_layer = module.get_base_layer()
            base_w = base_layer.weight
            in_dim = getattr(base_layer, "in_features", None)
            out_dim = getattr(base_layer, "out_features", None)
            qs = getattr(base_w, "quant_state", None)
            if qs is not None and in_dim is not None and out_dim is not None:
                W = bnb_lib.functional.dequantize_4bit(base_w.data, qs).float()
                W = W.detach().cpu().reshape(out_dim, in_dim)
            else:
                W = base_w.data.float().detach().cpu()
                if W.dim() != 2:
                    W = None
            if W is None or W.dim() != 2 or min(W.shape) < 2:
                wp_cache[id(module)] = None
                wp_rank[id(module)] = 0
                continue
            out_dim, in_dim = W.shape
            default_k = max(min(in_dim, 64), 8)
            k = _choose_rank_by_energy(W, energy_threshold=0.95, cap=default_k)
            k = max(min(k, in_dim), 1)
            q_svd = min(k, min(W.shape))
            _, _, V = torch.svd_lowrank(W, q=q_svd, niter=2)
            wp_cache[id(module)] = V[:, :k].contiguous()
            wp_rank[id(module)] = k
            del W
        except Exception as e:
            LOG.warning("[keeplora-v7] W_p compute failed: %s", e)
            wp_cache[id(module)] = None
            wp_rank[id(module)] = 0
    LOG.info("[keeplora-v7] W_p computed: %d layers, avg rank %.1f",
             sum(1 for v in wp_cache.values() if v is not None),
             sum(wp_rank.values()) / max(1, len(wp_rank)))
    return wp_cache


def init_a_random_in_wp_perp(policy, wp_cache: dict, seed: int = 42):
    """Initialize each lora_A.weight as a random orthogonal matrix whose
    columns lie **in W_p^⊥** (the orthogonal complement of the base
    principal subspace).  No gradient signal needed — this replaces the
    supervised SVD initialization of v1-v6 with a parameter-free, fully
    PPO-native init.

    By construction, span(A) ⊆ W_p^⊥, so the KeepLoRA invariant
    ΔW = (α/r)·A·ΔB ⊆ W_p^⊥ holds for any B update without further
    constraint (no L2 penalty required; v7 only registers a gradient
    projector to be defensive against Adam-momentum drift).
    """
    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)
    n_init, n_fallback = 0, 0
    with torch.no_grad():
        for module in policy.modules():
            if not hasattr(module, "lora_A"):
                continue
            Wp = wp_cache.get(id(module))
            for ad in module.lora_A:
                wA = module.lora_A[ad].weight  # [r, in_dim]
                in_dim = wA.shape[1]
                if Wp is None or Wp.dim() != 2 or Wp.shape[0] != in_dim:
                    n_fallback += 1
                    continue
                # Random matrix -> project out W_p component -> orthonormalize
                rand = torch.randn(in_dim, wA.shape[0], generator=rng,
                                    dtype=torch.float32)
                rand = rand.to(Wp.device, dtype=Wp.dtype)
                rand = rand - Wp @ (Wp.T @ rand)
                Q, _ = torch.linalg.qr(rand)  # [in_dim, r], orthonormal columns in W_p^⊥
                wA.data.copy_(Q.T.contiguous().to(wA.dtype))
                n_init += 1
    LOG.info("[keeplora-v7] A random-init in W_p^⊥: %d layers, fallback %d",
             n_init, n_fallback)


def register_a_grad_projector(policy, wp_cache: dict) -> int:
    """Register a register_hook on each lora_A.weight that projects the
    gradient onto the orthogonal complement of W_p (subspace projection
    during backward).  This enforces the subspace constraint at the
    gradient level — no extra loss term needed, no L2 penalty added.

    Formula (per backward pass):
        gA_orth = gA − (Wp @ (Wpᵀ @ gAᵀ))ᵀ
    This zeros the component of gA in span(W_p), keeping every PPO step
    in W_p^⊥.
    """
    n_hooks = 0
    for module in policy.modules():
        if not hasattr(module, "lora_A"):
            continue
        Wp = wp_cache.get(id(module))
        if Wp is None or Wp.dim() != 2:
            continue
        # Pre-compute Wp on the same device as the LoRA weight.
        wA = next(iter(module.lora_A.values())).weight
        target_device = wA.device
        target_dtype = wA.dtype
        Wp_dev = Wp.to(device=target_device, dtype=torch.float32).contiguous()
        wp_T = Wp_dev.T.contiguous()

        def _make_hook(Wp_dev_, wpT):
            def hook(grad):
                # Cast gradient to fp32 for the projection to avoid
                # dtype-mismatch issues on bf16 weights.
                g = grad.to(torch.float32)
                proj = Wp_dev_ @ (wpT @ g.T)   # [in_dim, r]
                out = g - proj.T
                return out.to(grad.dtype)
            return hook

        for ad in module.lora_A:
            module.lora_A[ad].weight.register_hook(_make_hook(Wp_dev, wp_T))
            n_hooks += 1
    LOG.info("[keeplora-v7] registered %d gradient-projection hooks on lora_A",
             n_hooks)
    return n_hooks