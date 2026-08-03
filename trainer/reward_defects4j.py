"""Functional-correctness reward for Java repair (Defects4J-style).

Replaces / supplements ``trainer/defects4j_reward.py`` (which is purely
lexical: chrF + token_f1 + format_bonus + length_penalty) with a reward
that measures **functional correctness**, not just surface similarity.

Why
---
The original reward gives high scores to "outputs that look like gold"
even if the program would still be broken.  Empirically this led to DPO
regressing vs base on CompRate (16 % vs 19 %).  A functional reward
breaks that loop.

What this gives you out-of-the-box (no Defects4J framework needed)
-------------------------------------------------------------------
* **CompileReward** (--mode compile): JavaParser-validates the wrapped
  output.  Returns 1.0 if it parses, 0.0 otherwise.

* **IdentifierReward** (--mode identifier): "Test-pass proxy" — given
  the gold fix, we extract the set of *meaningful* identifiers (types,
  method names, variable names that the fix introduces or modifies).
  The reward is the fraction of those identifiers that the prediction
  also contains.  This is a soft proxy for "would reference the right
  symbols" — a necessary condition for the real test to pass.

* **CompositeReward** (--mode composite, default): convex combination
    reward = 0.4 * compile + 0.4 * identifier + 0.2 * format

  Range [0, 1].  Use this for PPO training.

How to plug in real Defects4J when available
---------------------------------------------
Replace ``_java_compiles`` with a subprocess call to ``defects4j
checkout + apply patch + defects4j test`` and return 1.0 iff the
failing tests pass.  The interface (``compute_reward(prompt, output,
gold) -> float``) is identical, so no PPO script changes are needed.

Run (as a CLI sanity check, not for training):
  ${PROJECT_ROOT:-/path/to/fakeeplora}/anaconda3/envs/OpenRLHF/bin/python trainer/reward_defects4j.py
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # for defects4j_runner import

LOG = logging.getLogger("reward_defects4j")


# ---------------------------------------------------------------------------
# Java syntactic validity (via JavaParser / jpype)
# ---------------------------------------------------------------------------
JAVAPARSER_JAR = ROOT / "core" / "lib" / "javaparser-core-3.26.4.jar"
_JP_READY = False
_JP_PARSE = None


def _ensure_javaparser():
    global _JP_READY, _JP_PARSE
    if _JP_READY:
        return
    import jpype  # type: ignore
    import jpype.imports  # noqa: F401
    # Defensive: if some other code path already started a JVM, just
    # bind to the running one and continue.  Otherwise start a new one.
    if jpype.isJVMStarted():
        pass
    else:
        if not JAVAPARSER_JAR.exists():
            raise FileNotFoundError(
                f"javaparser jar not found at {JAVAPARSER_JAR}.  See "
                "https://repo1.maven.org/maven2/com/github/javaparser/javaparser-core/3.26.4/"
            )
        jpype.startJVM(jpype.getDefaultJVMPath(), "-ea",
                       f"-Djava.class.path={JAVAPARSER_JAR}")
    from com.github.javaparser import StaticJavaParser  # type: ignore
    _JP_PARSE = StaticJavaParser.parse
    _JP_READY = True


def _java_compiles(code: str) -> bool:
    """True iff JavaParser accepts the wrapped snippet as syntactically
    valid Java.  Wraps fragments in a top-level class so a bare method
    declaration is accepted.
    """
    if not code or not code.strip():
        return False
    _ensure_javaparser()
    wrapped = "public class __EvalW {\n" + code + "\n}"
    try:
        _JP_PARSE(wrapped)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Identifier extraction
# ---------------------------------------------------------------------------
_CODE_FENCE = re.compile(r"```(?:java)?\s*(.*?)\s*```", flags=re.DOTALL)
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_DROP_KEYWORDS = {
    "public", "private", "protected", "static", "final", "void",
    "int", "long", "short", "byte", "float", "double", "boolean",
    "char", "String", "Object", "class", "interface", "extends",
    "implements", "return", "if", "else", "for", "while", "do",
    "switch", "case", "break", "continue", "new", "this", "super",
    "null", "true", "false", "try", "catch", "finally", "throw",
    "throws", "import", "package", "abstract", "synchronized",
    "volatile", "transient", "native", "instanceof", "enum",
}


def extract_code(text: str) -> str:
    """Return the largest ```(java)? ... ``` fence in `text`.

    Earlier we used ``re.search`` which grabs the FIRST fence. Our training
    prompts contain a literal ``\`\`\`java ... \`\`\``` example in the
    English instructions, so that literal example was always picked up and
    `extract_code` returned ``'...'`` for every row, breaking the apply
    step. Here we iterate all fence matches and keep the longest non-trivial
    one (>= 8 chars and not just punctuation).
    """
    candidates = [m.group(1).strip() for m in _CODE_FENCE.finditer(text)]
    candidates = [c for c in candidates if len(c) >= 8 and c not in ("...", "..", ".")]
    if not candidates:
        m = _CODE_FENCE.search(text)
        return m.group(1).strip() if m else text.strip()
    return max(candidates, key=len)


def meaningful_identifiers(code: str) -> set[str]:
    """All non-keyword identifiers of length ≥ 3 in the code."""
    return {t for t in set(_IDENT_RE.findall(code))
            if t not in _DROP_KEYWORDS and len(t) >= 3}


# ---------------------------------------------------------------------------
# Reward components
# ---------------------------------------------------------------------------
def compile_reward(pred: str) -> float:
    """1.0 if pred parses as Java, 0.0 otherwise."""
    return 1.0 if _java_compiles(pred) else 0.0


def identifier_reward(pred: str, gold: str) -> float:
    """Fraction of meaningful gold identifiers that also appear in pred.

    Returns 0.5 if gold has no meaningful identifiers (degenerate — can't
    measure identifier coverage, but don't reward a free 1.0 either, so
    this case contributes 0.5 to the composite reward).
    """
    g = meaningful_identifiers(gold)
    if not g:
        return 0.5
    p = meaningful_identifiers(pred)
    return len(g & p) / len(g)


def format_reward(pred: str) -> float:
    """1.0 if pred contains a ```java fence, 0.0 otherwise."""
    return 1.0 if _CODE_FENCE.search(pred) else 0.0


def composite_reward(pred: str, gold: str,
                     w_compile: float = 0.4,
                     w_identifier: float = 0.4,
                     w_format: float = 0.2) -> float:
    """Convex combination of the three components."""
    if abs(w_compile + w_identifier + w_format - 1.0) > 1e-6:
        raise ValueError("weights must sum to 1.0")
    return (w_compile * compile_reward(pred)
            + w_identifier * identifier_reward(pred, gold)
            + w_format * format_reward(pred))


# ---------------------------------------------------------------------------
# Defects4J real-test reward
# ---------------------------------------------------------------------------
def _parse_bug_id(bug_id: str) -> tuple[str, str] | None:
    """Return (project, version_id) for a Defects4J-style bug_id like 'Chart-1'
    or 'Lang-27b'.  Returns None for non-D4J ids (e.g. 'chathuranga-63521').
    """
    m = re.match(r"^([A-Z][A-Za-z0-9]+)-(\d+[a-z]?)$", bug_id)
    if not m:
        return None
    return m.group(1), m.group(2)


def _find_source_file(workdir: Path, buggy_method: str) -> str | None:
    """Locate the file containing the buggy method inside ``workdir``.

    Strategy (best → worst):
      1. Files where the buggy method body appears as a substring.
      2. Files where the signature is followed by '{' AND at least one
         line of the method body (post-signature) is present (best heuristic
         for when only indentation/comments drifted).
      3. Files where the signature is followed by '{' (impl).
      4. Any file where the signature appears.

    Excludes pure-interface files (Source/Listener/Constants suffixes).
    """
    snippet = buggy_method.strip()
    sig = re.search(r"(?:(?:public|private|protected|static|final|abstract|synchronized)\s+)*"
                    r"[\w<>\[\],\s]+\s+\w+\s*\(",
                    snippet)
    needle = sig.group(0).rstrip("(").strip() if sig else snippet[:80]
    needle = needle.strip()
    if not needle:
        return None

    body_match: list[str] = []
    body_partial_match: list[str] = []
    impl_match: list[str] = []
    sig_match: list[str] = []

    # Extract a 2-line body snippet for partial-match scoring (more
    # discriminative than single line).  Try both space-joined and
    # newline-joined forms since indentation drift can break either.
    body_lines = [ln.strip() for ln in snippet.split("\n")[1:] if ln.strip()]
    body_snip_space = " ".join(body_lines[:2])[:120] if body_lines else ""
    body_snip_nl = "\n".join(body_lines[:2])[:200] if body_lines else ""
    body_snip = body_snip_space or body_snip_nl

    def _is_interface(name: str) -> bool:
        base = name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        return any(base.endswith(suf) for suf in
                   ("Source", "Listener", "Constants", "Keys", "Visitor"))

    for root in ("src/main/java", "src/main", "src/java", "source", "src"):
        candidate = workdir / root
        if not candidate.exists():
            continue
        try:
            for fp in candidate.rglob("*.java"):
                txt = fp.read_text(errors="ignore")
                rel = str(fp.relative_to(workdir))
                if snippet and snippet in txt:
                    body_match.append(rel)
                    continue
                # Check for body_snip inside the file at a position where
                # the signature is followed by '{'
                if body_snip:
                    idx = txt.find(needle + " {")
                    if idx == -1:
                        idx = txt.find(needle + "{")
                    if idx != -1:
                        # Look for body_snip within ~3000 chars after the brace
                        window = txt[idx: idx + 3000]
                        if (body_snip_space and body_snip_space in window) or \
                           (body_snip_nl and body_snip_nl in window):
                            body_partial_match.append(rel)
                            continue
                if needle + " {" in txt or needle + "{" in txt:
                    impl_match.append(rel)
                elif needle in txt:
                    sig_match.append(rel)
        except OSError:
            continue

    if body_match:
        return body_match[0]
    # Prefer partial-body match (signature+brace+first body line present)
    if body_partial_match:
        non_iface = [f for f in body_partial_match if not _is_interface(f)]
        return (non_iface or body_partial_match)[0]
    non_iface_impls = [f for f in impl_match if not _is_interface(f)]
    if non_iface_impls:
        return non_iface_impls[0]
    if impl_match:
        return impl_match[0]
    non_iface_sig = [f for f in sig_match if not _is_interface(f)]
    if non_iface_sig:
        return non_iface_sig[0]
    if sig_match:
        return sig_match[0]
    return None


def compute_real_reward(pred_code: str,
                        prompt: str,
                        label: str,
                        bug_id: str,
                        *,
                        runner: "defects4j_runner.Defects4JRunner | None" = None,
                        proxy_fallback: bool = True,
                        log_each: bool = False) -> dict:
    """Score a prediction by running the project's failing tests after
    applying the predicted fix to the checked-out buggy code.

    Inputs
    ------
    pred_code : str
        The model's generated fix (the ```java ... ``` body, already extracted).
    prompt : str
        The full chat prompt.  Used to recover the *buggy* method (the
        ```java ... ``` block in the input).
    label : str
        The gold fix (```java ... ```).  Used as fallback when the buggy
        snippet isn't in the input.
    bug_id : str
        Defects4J-style bug ID, e.g. ``Chart-1``.  Required.

    Returns
    -------
    dict with keys
        reward   : float in [0, 1]
        mode     : "defects4j" | "proxy_fallback" | "no_d4j_id"
        per_test : list[dict]   # one entry per executed test (passed/failed)
        elapsed_s: float
        project  : str | None
        version  : str | None
        file_path: str | None
    """
    import time as _time
    import defects4j_runner as d4j
    from reward_defects4j import composite_reward, extract_code   # local — same module

    t0 = _time.time()
    parsed = _parse_bug_id(bug_id)
    out = {
        "reward": 0.0,
        "mode": "no_d4j_id",
        "per_test": [],
        "elapsed_s": 0.0,
        "project": None,
        "version": None,
        "file_path": None,
    }
    if parsed is None:
        # Non-D4J bug id (chathuranga/ayeshgk).  Use proxy if allowed.
        if proxy_fallback:
            gold_code = extract_code(label)
            r = composite_reward(pred_code, gold_code)
            out.update(reward=r, mode="proxy_fallback", elapsed_s=_time.time() - t0)
        return out

    project, version_id = parsed
    out["project"] = project
    out["version"] = version_id

    if not d4j.is_available():
        if proxy_fallback:
            LOG.warning("[reward] defects4j CLI not available; using proxy fallback.")
            gold_code = extract_code(label)
            out.update(reward=composite_reward(pred_code, gold_code),
                       mode="proxy_fallback", elapsed_s=_time.time() - t0)
        return out

    runner = runner or d4j.Defects4JRunner()
    # Recover the buggy method from the prompt (the same ```java ... ``` block).
    buggy_code = extract_code(prompt)
    if not buggy_code:
        LOG.warning("[reward] no buggy code in prompt; cannot apply method fix.")
        return out

    try:
        workdir = runner.cache.get_or_create(project, version_id)
    except Exception as e:                                # noqa: BLE001
        LOG.error("[reward] checkout failed for %s-%s: %r", project, version_id, e)
        if proxy_fallback:
            gold_code = extract_code(label)
            out.update(reward=composite_reward(pred_code, gold_code),
                       mode="proxy_fallback", elapsed_s=_time.time() - t0)
        return out

    file_path = _find_source_file(workdir, buggy_code)
    if file_path is None:
        LOG.warning("[reward] could not locate source file for %s-%s.", bug_id)
        if proxy_fallback:
            gold_code = extract_code(label)
            out.update(reward=composite_reward(pred_code, gold_code),
                       mode="proxy_fallback", elapsed_s=_time.time() - t0)
        else:
            out["mode"] = "no_source_file"
        return out
    out["file_path"] = file_path

    # Reset the buggy method into the file (defects4j keeps the buggy
    # source on disk; we may have mutated it last call) and then apply.
    applied = runner.apply_method_fix(workdir, file_path, buggy_code, buggy_code)  # idempotent
    if not applied:
        LOG.warning("[reward] apply_method_fix could not reset buggy; bailing.")
        if proxy_fallback:
            gold_code = extract_code(label)
            out.update(reward=composite_reward(pred_code, gold_code),
                       mode="proxy_fallback", elapsed_s=_time.time() - t0)
        else:
            out["mode"] = "apply_failed"
        return out
    applied = runner.apply_method_fix(workdir, file_path, buggy_code, pred_code)
    if not applied:
        LOG.warning("[reward] prediction does not replace buggy method; fallback to proxy.")
        gold_code = extract_code(label)
        if proxy_fallback:
            out.update(reward=composite_reward(pred_code, gold_code),
                       mode="proxy_fallback", elapsed_s=_time.time() - t0)
        else:
            out["mode"] = "apply_failed"
        return out

    test_result = runner.run_tests(workdir)
    out["per_test"] = [{"name": n, "status": "passed"} for n in test_result.passed] + \
                     [{"name": n, "status": "failed"} for n in test_result.failed]
    out["elapsed_s"] = test_result.elapsed_s
    out["mode"] = "defects4j"  # we did run real tests
    out["compile_errors"] = test_result.compile_errors
    out["all_passed"] = test_result.all_passed
    out["passed"] = len(test_result.passed)
    out["failed"] = len(test_result.failed) + len(test_result.errored)
    out["total_tests"] = out["passed"] + out["failed"]

    if test_result.compile_errors:
        # Did not even compile → zero reward.
        out["reward"] = 0.0
    elif test_result.all_passed:
        # No failures and no errors → full reward.
        out["reward"] = 1.0
    else:
        # Partial: 1 - (failures / total) — soft proxy for "closer to passing".
        total = len(test_result.passed) + len(test_result.failed) + len(test_result.errored)
        if total == 0:
            out["reward"] = 0.0
        else:
            out["reward"] = max(0.0, 1.0 - len(test_result.failed) / total)

    if log_each:
        LOG.info("[reward] %s-%s %s → %.3f  (passed=%d failed=%d compile_err=%s)",
                 project, version_id, file_path, out["reward"],
                 len(test_result.passed), len(test_result.failed),
                 test_result.compile_errors)
    return out


# ---------------------------------------------------------------------------
# Public API (matches OpenRLHF reward_func contract)
# ---------------------------------------------------------------------------
def reward_func(queries: list[str], prompts: list[str], labels: list[str],
                mode: str = "composite") -> dict:
    """OpenRLHF-compatible reward function.

    Inputs:
        queries  — full chat-formatted prompts (prompt + generated response)
        prompts  — the prompt part (before generation)
        labels   — gold fix string (the ```java ... ``` block)

    Returns:
        {
          "rewards":    torch.Tensor[B], the dense reward in [0, 1]
          "scores":     torch.Tensor[B], same (used for dynamic filtering)
          "extra_logs": dict,             for wandb / tensorboard
        }
    """
    import torch
    assert len(queries) == len(prompts) == len(labels), \
        f"lengths differ: {len(queries)}/{len(prompts)}/{len(labels)}"

    rewards, comp_vals, idf_vals, fmt_vals = [], [], [], []
    n_d4j_real = 0
    n_proxy = 0
    for query, _prompt, label in zip(queries, prompts, labels):
        # Extract the generated response (everything after the prompt)
        response = query[len(_prompt):] if query.startswith(_prompt) else query
        pred_code = extract_code(response)
        gold_code = extract_code(label)
        if mode in ("compile", "identifier", "format", "composite"):
            if mode == "compile":
                r = compile_reward(pred_code)
            elif mode == "identifier":
                r = identifier_reward(pred_code, gold_code)
            elif mode == "format":
                r = format_reward(response)
            else:                                              # composite
                r = composite_reward(pred_code, gold_code)
        elif mode == "defects4j":
            # Recover bug_id from the prompt header we put there
            # (see trainer/prepare_defects4j_v2.py:add_d4j_metadata).
            m = re.search(r"#\s*d4j-id:\s*(\S+)", _prompt)
            bug_id = m.group(1) if m else ""
            d = compute_real_reward(pred_code, _prompt, label, bug_id,
                                    proxy_fallback=True)
            r = d["reward"]
            n_d4j_real += int(d["mode"] == "defects4j")
            n_proxy   += int(d["mode"] != "defects4j")
        else:
            raise ValueError(f"unknown mode: {mode}")
        rewards.append(r)
        comp_vals.append(compile_reward(pred_code))
        idf_vals.append(identifier_reward(pred_code, gold_code))
        fmt_vals.append(format_reward(response))

    extra_logs = {
        "reward/compile":   statistics.mean(comp_vals) if comp_vals else 0.0,
        "reward/identifier": statistics.mean(idf_vals) if idf_vals else 0.0,
        "reward/format":    statistics.mean(fmt_vals)  if fmt_vals  else 0.0,
        "reward/mean":      statistics.mean(rewards)    if rewards   else 0.0,
    }
    if mode == "defects4j":
        extra_logs["reward/d4j_real_count"] = n_d4j_real
        extra_logs["reward/proxy_count"]    = n_proxy
        extra_logs["reward/d4j_fraction"]   = (n_d4j_real / max(1, n_d4j_real + n_proxy))

    return {
        "rewards": torch.tensor(rewards, dtype=torch.float32),
        "scores":  torch.tensor(rewards, dtype=torch.float32),
        "extra_logs": extra_logs,
    }


# ---------------------------------------------------------------------------
# CLI sanity check
# ---------------------------------------------------------------------------
def _cli_smoke() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["compile", "identifier", "format", "composite"],
                    default="composite")
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()

    print(f"[reward] mode={args.mode}, limit={args.limit}")
    rows = []
    p = ROOT / "data" / "raw" / "dpo_defects4j_v3_java.jsonl"
    if p.exists():
        import json
        with p.open() as f:
            for i, ln in enumerate(f):
                if i >= args.limit:
                    break
                if not ln.strip():
                    continue
                r = json.loads(ln)
                # Use the gold as both pred and gold (sanity: should give r=1.0)
                prompt = r["input"]
                label  = r["output"]
                out = reward_func([prompt + label], [prompt], [label], mode=args.mode)
                r_main = out["rewards"][0].item()
                r_comp = out["extra_logs"]["reward/compile"]
                r_idf  = out["extra_logs"]["reward/identifier"]
                r_fmt  = out["extra_logs"]["reward/format"]
                print(f"  src={r['source']:12s}  R={r_main:.3f}  "
                      f"compile={r_comp:.2f}  ident={r_idf:.2f}  fmt={r_fmt:.2f}  "
                      f"bug_id={r['bug_id']}")
                rows.append(r_main)
        print(f"\nmean reward on {len(rows)} self-checks: {statistics.mean(rows):.3f}  (expect 1.0)")

    print(f"\n[reward] mode='{args.mode}' on a TRULY BAD output (random unrelated method):")
    bad_pred = "public class A { int x = 999999; void f() { System.out.println(\"hello\"); } }"
    good_label = "```java\npublic int add(int a, int b) { return a + b; }\n```"
    prompt_only = "你是一名 Java 工程师。修复："
    # query = prompt + model_response  (response is just the bad pred)
    out = reward_func([prompt_only + bad_pred], [prompt_only], [good_label], mode=args.mode)
    print(f"  R={out['rewards'][0].item():.3f}  "
          f"compile={out['extra_logs']['reward/compile']:.2f}  "
          f"ident={out['extra_logs']['reward/identifier']:.2f}  "
          f"fmt={out['extra_logs']['reward/format']:.2f}  (expect low)")
    return 0


if __name__ == "__main__":
    sys.exit(_cli_smoke())