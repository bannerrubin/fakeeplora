"""Compute per-layer A_L SVD init — v4, using torch.svd_lowrank.

torch.linalg.eigh is O(d^3) and too slow for many large layers.
torch.svd_lowrank computes ONLY the top-r singular vectors via
randomised range finding, which is O(d^2 r) and much faster.
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str,
                    default="${HF_HOME:-~/.cache/huggingface}/hub/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--r-logic", type=int, default=32)
    ap.add_argument("--niter", type=int, default=4,
                    help="number of subspace iterations for svd_lowrank")
    ap.add_argument("--target-modules", nargs="+",
                    default=["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"])
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[svdw] loading model {args.model}", flush=True)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.eval()
    print(f"[svdw] GPU mem: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    init_dict: dict[str, torch.Tensor] = {}
    t0 = time.time()
    n_done = 0
    for n, m in model.named_modules():
        if not any(n.endswith("." + t) or n == t for t in args.target_modules):
            continue
        if not isinstance(m, torch.nn.Linear):
            continue
        # W_0 has shape (out_features, in_features)
        # Use svd_lowrank to get top-r right singular vectors of W_0^T
        # Actually we want right singular vectors of W_0 (i.e. columns of V)
        # torch.svd_lowrank(A, q) returns (U, S, V) such that A ≈ U diag(S) V^T
        # V has shape (in_f, q) — columns are top-q right singular vectors
        W = m.weight.data.to(torch.float32)  # (out_f, in_f)
        # SVD: A = W, we want top-r right singular vectors
        try:
            U, S, V = torch.svd_lowrank(W, q=args.r_logic, niter=args.niter)
            # V: (in_f, r) — each column is a right singular vector
            A_L_init = V.T.contiguous().to(torch.bfloat16)  # (r, in_f)
            init_dict[n] = A_L_init
        except Exception as e:
            print(f"[svdw] {n} failed: {e}", flush=True)
            continue
        n_done += 1
        if n_done % 30 == 0:
            print(f"[svdw]   {n_done} layers done, elapsed {int(time.time()-t0)}s", flush=True)
    print(f"[svdw] total {n_done} tensors in {int(time.time()-t0)}s", flush=True)

    torch.save(init_dict, out_path)
    sz = out_path.stat().st_size
    print(f"[svdw] saved to {out_path} ({sz/1e6:.1f} MB)")
    print(f"[svdw] sample shape: {list(init_dict.values())[0].shape}")


if __name__ == "__main__":
    main()
