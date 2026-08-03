"""FA-KeepLoRA: Format-Aware KeepLoRA — module definitions.

This module defines the FA-KeepLoRA linear layer that replaces the
target projections (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj,
down_proj) in the base LLM.

Mathematical recap (see RESEARCH_LOG_KEEPLORA_FA.md for full derivation):

  Original KeepLoRA:
      ΔW = BA,  A frozen from SVD of input features, B trainable (init 0)
      ⇒ ΔW ∈ span(A^T)

  FA-KeepLoRA (this module):
      ΔW = (α_F/r_F) · B_F · A_F  +  (α_L/r_L) · B_L · A_L

      Format Adapter (FA):  A_F ~ N(0, σ²),  B_F = 0,  both trainable
                           ⇒ ΔW_F is free / unconstrained
      Logic  Adapter (LA):  A_L = SVD_top_r(X_train),  frozen
                           B_L = 0, trainable
                           ⇒ ΔW_L ∈ span(A_L^T)

  Inference: merge to a single effective ΔW
      W_eff = W_0 + (α_F/r_F) · B_F · A_F + (α_L/r_L) · B_L · A_L

The two adapters have distinct roles:
  - FA specializes in *format compliance* (single ```java``` block,
    signature match, no extraneous text).
  - LA specializes in the *logical fix*, regularized by the
    task-feature subspace so it does not catastrophically forget.

The result on Defects4J is a model that recovers base's n_d4j (rows
that successfully enter D4J's real evaluation) while keeping LA's
subspace-regularized semantic adaptation.
"""
from __future__ import annotations

import logging
from typing import List, Optional

import torch
import torch.nn as nn

LOG = logging.getLogger(__name__)


class FAKeepLoRALinear(nn.Module):
    """A linear layer with two parallel low-rank adapters:

      y = W_0 x  +  (α_F / r_F) · (B_F @ A_F) x  +  (α_L / r_L) · (B_L @ A_L) x

    where
      - W_0 is the frozen base weight (may be 4-bit, but the forward
        uses a 4-bit dequantized linear underneath)
      - (A_F, B_F) are the Format Adapter, both trainable
      - A_L is the Logic Adapter's fixed projection (frozen SVD direction),
        B_L is the trainable residual

    Initialization:
      A_F ~ N(0, σ²)        (LoRA-style kaiming init)
      B_F = 0               (so FA starts at zero contribution)
      A_L = SVD[:, :r_L]    (task-feature subspace, frozen)
      B_L = 0               (so LA starts at zero contribution too,
                             matching KeepLoRA's Algorithm 1 step 2
                             "absorb" convention used in v4 of the
                             companion KeepLoRA codebase)
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        r_format: int = 16,
        r_logic: int = 32,
        alpha_format: int = 32,
        alpha_logic: int = 16,
        lora_dropout: float = 0.05,
        A_logic_init: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.base_linear = base_linear
        # freeze base
        for p in self.base_linear.parameters():
            p.requires_grad = False

        in_f = base_linear.in_features
        out_f = base_linear.out_features

        # ---- Format Adapter (free, both trainable) ----
        self.A_F = nn.Parameter(torch.randn(r_format, in_f) * 0.02)
        self.B_F = nn.Parameter(torch.zeros(out_f, r_format))
        self.alpha_F = alpha_format
        self.r_format = r_format

        # ---- Logic Adapter (KeepLoRA-style, A_L frozen, B_L trainable) ----
        if A_logic_init is None:
            A_logic_init = torch.randn(r_logic, in_f) * 0.02
        # ensure shape
        if A_logic_init.shape != (r_logic, in_f):
            raise ValueError(
                f"A_logic_init shape {tuple(A_logic_init.shape)} "
                f"does not match (r_logic={r_logic}, in_f={in_f})"
            )
        self.A_L = nn.Parameter(A_logic_init.clone())
        self.A_L.requires_grad = False
        self.B_L = nn.Parameter(torch.zeros(out_f, r_logic))
        self.alpha_L = alpha_logic
        self.r_logic = r_logic

        self.dropout = nn.Dropout(lora_dropout) if lora_dropout > 0 else nn.Identity()

    # -- forward --
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., in_f]  →  [..., out_f]"""
        base_out = self.base_linear(x)
        x_in = self.dropout(x)
        # Format: free LoRA — Δ_F = (B_F @ A_F) x  = ((x A_F^T) B_F^T)
        # Compute: x @ A_F.T → [.., r_F], then @ B_F.T → [.., out_f]
        delta_F = (x_in @ self.A_F.T) @ self.B_F.T
        # Logic: constrained LoRA — Δ_L = (B_L @ A_L) x
        delta_L = (x_in @ self.A_L.T) @ self.B_L.T
        return (
            base_out
            + (self.alpha_F / self.r_format) * delta_F
            + (self.alpha_L / self.r_logic) * delta_L
        )

    # -- merge into single effective delta for inference --
    @torch.no_grad()
    def merged_delta(self) -> torch.Tensor:
        """Return the effective (out_f, in_f) ΔW after merging both adapters.
        Used by `merge_fa_keeplora` to bake the result into the base weight.
        """
        w_F = (self.B_F @ self.A_F) * (self.alpha_F / self.r_format)
        w_L = (self.B_L @ self.A_L) * (self.alpha_L / self.r_logic)
        return w_F + w_L

    def extra_repr(self) -> str:
        return (
            f"in={self.base_linear.in_features}, "
            f"out={self.base_linear.out_features}, "
            f"r_format={self.r_format}, r_logic={self.r_logic}, "
            f"α_format={self.alpha_F}, α_logic={self.alpha_L}"
        )


# ---------------------------------------------------------------------------
# Replace target linear layers with FA-KeepLoRA wrappers.
# ---------------------------------------------------------------------------
def patch_model_with_fa_keeplora(
    model: nn.Module,
    target_module_names: List[str],
    *,
    r_format: int = 16,
    r_logic: int = 32,
    alpha_format: int = 32,
    alpha_logic: int = 16,
    lora_dropout: float = 0.05,
    A_logic_inits: Optional[dict] = None,
) -> int:
    """Walk ``model`` and replace every targeted Linear layer with an
    FA-KeepLoRA wrapper.

    A_logic_inits: optional dict mapping `module_name_str` →
        (in_f, out_f, r_logic)-shaped init tensor for A_L.  If a name
        is missing, kaiming-style random init is used (this matches
        the convention in keeplora_modules.py v4 where SVD is only
        applied when subspace stats are available).

    Returns: number of layers wrapped.
    """
    if A_logic_inits is None:
        A_logic_inits = {}
    n = 0
    for name, mod in list(model.named_modules()):
        if any(name.endswith("." + t) or name == t for t in target_module_names):
            if isinstance(mod, FAKeepLoRALinear):
                continue
            if not isinstance(mod, nn.Linear):
                continue
            parent_name, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            init = A_logic_inits.get(name)
            new = FAKeepLoRALinear(
                mod,
                r_format=r_format,
                r_logic=r_logic,
                alpha_format=alpha_format,
                alpha_logic=alpha_logic,
                lora_dropout=lora_dropout,
                A_logic_init=init,
            )
            # Move the new adapter params to the same device/dtype as the
            # frozen base linear (4-bit packed) — we cast to bf16 since
            # that's the compute dtype for QLoRA forward.
            base_dev = mod.weight.device
            new.A_F.data = new.A_F.data.to(device=base_dev, dtype=torch.bfloat16)
            new.B_F.data = new.B_F.data.to(device=base_dev, dtype=torch.bfloat16)
            new.A_L.data = new.A_L.data.to(device=base_dev, dtype=torch.bfloat16)
            new.B_L.data = new.B_L.data.to(device=base_dev, dtype=torch.bfloat16)
            setattr(parent, child_name, new)
            n += 1
    LOG.info(f"[FA-KeepLoRA] wrapped {n} target Linear layers")
    return n


# ---------------------------------------------------------------------------
# Merge: bake the (α_F/r_F) B_F A_F + (α_L/r_L) B_L A_L into W_0 in place.
# ---------------------------------------------------------------------------
@torch.no_grad()
def merge_fa_keeplora(model: nn.Module) -> int:
    """For every FAKeepLoRALinear in ``model``, replace W_0 with
    W_0 + ΔW_eff and dispose of the adapter.  This yields a plain
    base model that has the FA-KeepLoRA updates baked in.

    Returns: number of layers merged.
    """
    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, FAKeepLoRALinear):
            base = mod.base_linear
            # bf16 / fp16 / fp32 merge
            device = base.weight.device
            dtype = base.weight.dtype
            delta = mod.merged_delta().to(device=device, dtype=dtype)
            new_w = base.weight.data + delta
            base.weight.data.copy_(new_w)
            # remove the wrapper, restoring the original Linear
            parent_name, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child_name, base)
            n += 1
    LOG.info(f"[FA-KeepLoRA] merged {n} layers into base weights")
    return n


# ---------------------------------------------------------------------------
# Trainable parameter summary (for logging / gradient-check).
# ---------------------------------------------------------------------------
def trainable_param_summary(model: nn.Module) -> str:
    fa = sum(p.numel() for n, p in model.named_parameters()
             if n.endswith(".A_F") or n.endswith(".B_F"))
    al = sum(p.numel() for n, p in model.named_parameters()
             if n.endswith(".A_L"))
    bl = sum(p.numel() for n, p in model.named_parameters()
             if n.endswith(".B_L"))
    return f"FA-trainable={fa:,}  A_L_frozen={al:,}  B_L_trainable={bl:,}"
