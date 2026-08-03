#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Defects4J PPO reward function for OpenRLHF.

Loaded via `--reward.remote_url scripts/reward/defects4j_reward.py`. The framework
calls `reward_func(queries, prompts, labels)` once per generated sample (in
batches via asyncio.to_thread) and expects a dict with three fields:

    {
        "rewards":    Tensor/array,  # the actual advantage reward (any real value)
        "scores":     Tensor/array,  # bounded [0,1] used for dynamic filtering
        "extra_logs": dict,          # arbitrary keys for wandb / tensorboard
    }

Strategy
--------
The gold label is the inner Java code of the fixed method. The model
generates a continuation that *should* also be Java code. We score how
similar the generated code is to the gold using three lexical signals and
combine them into a single dense reward in [0, 1]:

    reward = 0.5 * chrf       (character n-gram F-score, n=1..6, β=2)
           + 0.3 * token_f1   (whitespace-token multiset F1)
           + 0.2 * format_bonus  (0.0 if no ```java fence, 0.2 if present)

A small length-penalty nudges the model to produce outputs that are neither
trivially short nor runaway long compared to the gold.

Notes
-----
* `rewards` and `scores` must be torch tensors of the same length as `queries`.
* We do not require `torch.cuda` — chrF is a pure-Python operation, fast enough
  for our 0.5B model rollouts on 1×L20.
* No external dependencies beyond the python stdlib + torch (already in env).
"""
from __future__ import annotations

import re
import sys
from collections import Counter

import torch


# --- code extraction --------------------------------------------------------

_CODE_FENCE = re.compile(r"```(?:java)?\s*(.*?)\s*```", flags=re.DOTALL)
_LINE_COMMENT = re.compile(r"//[^\n]*")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", flags=re.DOTALL)
_WS = re.compile(r"\s+")


def _extract_code(text: str) -> str:
    """Pull the inner Java code out of a ```java ... ``` fenced string.

    Falls back to the whole string if no fence is present.
    """
    m = _CODE_FENCE.search(text)
    return m.group(1).strip() if m else text.strip()


def _normalize(s: str) -> str:
    """Strip comments + collapse whitespace for stable string comparison."""
    s = _BLOCK_COMMENT.sub("", s)
    s = _LINE_COMMENT.sub("", s)
    s = _WS.sub(" ", s).strip()
    return s


# --- similarity metrics -----------------------------------------------------

def _token_f1(pred: str, gold: str) -> float:
    p, g = pred.split(), gold.split()
    if not p or not g:
        return 0.0
    pc, gc = Counter(p), Counter(g)
    overlap = sum((pc & gc).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(p)
    rec = overlap / len(g)
    return 2 * prec * rec / (prec + rec)


def _chrf(pred: str, gold: str, beta: float = 2.0, max_n: int = 6) -> float:
    f_scores = []
    for n in range(1, max_n + 1):
        def ngrams(s, k):
            return [s[i:i + k] for i in range(len(s) - k + 1)]
        p, g = ngrams(pred, n), ngrams(gold, n)
        if not p or not g:
            f_scores.append(0.0)
            continue
        pc, gc = Counter(p), Counter(g)
        overlap = sum((pc & gc).values())
        if overlap == 0:
            f_scores.append(0.0)
            continue
        prec = overlap / len(p)
        rec = overlap / len(g)
        f = (1 + beta ** 2) * prec * rec / (beta ** 2 * prec + rec)
        f_scores.append(f)
    return sum(f_scores) / len(f_scores)


def _format_bonus(text: str) -> float:
    """Small reward for emitting a ```java``` code fence — encourages the
    policy to format the answer like the training data."""
    return 0.2 if _CODE_FENCE.search(text) is not None else 0.0


def _length_penalty(pred_len: int, gold_len: int) -> float:
    """Smooth penalty that drops to 0 as |log(pred/gold)| grows. Keeps the
    reward in [-0.05, 0] so the policy can still get positive signal from
    semantically-correct but differently-sized implementations."""
    if gold_len == 0 or pred_len == 0:
        return -0.05
    import math
    ratio = max(pred_len, 1) / gold_len
    return -0.05 * min(1.0, abs(math.log(ratio)))


# --- main entry point -------------------------------------------------------

def reward_func(queries, prompts, labels, **kwargs):
    """Compute the PPO reward for a batch of (query, prompt, label) triples.

    Args:
        queries:  list[str]   — full text (prompt + generated response)
        prompts:  list[str]   — input prompt
        labels:   list[str]   — gold fixed Java method (no fence)

    Returns:
        dict with keys "rewards" (Tensor), "scores" (Tensor), "extra_logs" (dict).
    """
    # Defensive: tolerate tensors / numpy by coercing to list[str].
    if torch.is_tensor(queries):
        queries = queries.tolist()
    if torch.is_tensor(labels):
        labels = labels.tolist()
    if torch.is_tensor(prompts):
        prompts = prompts.tolist()
    if not isinstance(queries, list):
        queries = list(queries)
    if not isinstance(labels, list):
        labels = list(labels)

    n = len(queries)
    rewards, scores = [], []
    log_chrf, log_tokf1, log_format, log_lenpen = [], [], [], []

    for query, _prompt, label in zip(queries, prompts, labels):
        gen_text = query  # full text (prompt + response); we look at the *whole* thing
        gen_code = _normalize(_extract_code(gen_text))
        gold_code = _normalize(label if label else "")

        chrf = _chrf(gen_code, gold_code) if gold_code else 0.0
        tokf1 = _token_f1(gen_code, gold_code) if gold_code else 0.0
        fmt = _format_bonus(gen_text) if gold_code else 0.0
        lp = _length_penalty(len(gen_code), len(gold_code)) if gold_code else -0.05

        reward = 0.5 * chrf + 0.3 * tokf1 + fmt + lp
        # Clamp into [0, 1] for `scores` (used by dynamic filtering). The actual
        # `rewards` (for advantage) stay in the unclipped range so PPO can
        # distinguish small quality differences.
        score = max(0.0, min(1.0, reward))

        rewards.append(float(reward))
        scores.append(float(score))
        log_chrf.append(float(chrf))
        log_tokf1.append(float(tokf1))
        log_format.append(float(fmt))
        log_lenpen.append(float(lp))

    return {
        "rewards": torch.tensor(rewards, dtype=torch.float32),
        "scores": torch.tensor(scores, dtype=torch.float32),
        "extra_logs": {
            "reward/chrf": log_chrf,
            "reward/token_f1": log_tokf1,
            "reward/format_bonus": log_format,
            "reward/length_penalty": log_lenpen,
        },
    }


if __name__ == "__main__":
    # Quick smoke test from the command line.
    sample_queries = [
        # perfect match
        "```java\npublic int add(int a, int b) { return a + b; }\n```",
        # completely wrong
        "```java\npublic int add(int a, int b) { return a - b; }\n```",
        # missing fence
        "public int add(int a, int b) { return a + b; }",
    ]
    sample_prompts = ["fix this:", "fix this:", "fix this:"]
    sample_labels = [
        "public int add(int a, int b) { return a + b; }",
        "public int add(int a, int b) { return a + b; }",
        "public int add(int a, int b) { return a + b; }",
    ]
    out = reward_func(sample_queries, sample_prompts, sample_labels)
    print("[smoke test] reward output:")
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {v.tolist()}")
        else:
            print(f"  {k}: {v}")
