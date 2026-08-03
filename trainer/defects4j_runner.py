"""Subprocess wrapper around the ``defects4j`` CLI.

Defects4J is a Java benchmark suite that ships its own CLI for checking out
specific bug versions, applying patches, and running the project's test
suite.  This module is a thin Python wrapper that:

* detects whether ``defects4j`` is on ``PATH`` (``is_available()``),
* checks out a buggy version into a cached ``workdir``
  (``checkout(project, version_id)``),
* applies the model's predicted fix as a method-level replacement
  (``apply_method_fix(workdir, file_path, buggy_method, fixed_method)``),
* runs the project's test suite and parses the result
  (``run_tests(workdir)``),
* cleans up between calls (``cleanup(workdir)``).

Why this exists
---------------
``reward_defects4j.py`` is a *proxy* reward (JavaParser compile + identifier
overlap).  This module is the *real* reward — when defects4j is installed,
the model is graded on actual test pass rate, which is what an SCI paper
needs.

Installation (one-time)
-----------------------
  git clone https://github.com/rjust/defects4j.git /opt/defects4j
  cd /opt/defects4j
  ./init.sh                                         # ~5 min
  export PATH=/opt/defects4j/framework/bin:$PATH
  export DEFECTS4J_HOME=/opt/defects4j

Caveat
------
``defects4j test`` is expensive per bug (10 s - 5 min depending on the
project).  Use the cache to avoid re-checkout across calls; the cache TTL
defaults to 5 minutes (workdirs are deleted after a TTL or on cleanup).
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

LOG = logging.getLogger("defects4j_runner")


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------
def is_available() -> bool:
    """True iff ``defects4j`` CLI is on PATH and ``DEFECTS4J_HOME`` is set.

    We don't try to make this perfectly robust — if the operator forgot to
    source the env, they will see a clear error on the first call.
    """
    if shutil.which("defects4j") is None:
        return False
    if not os.environ.get("DEFECTS4J_HOME"):
        return False
    return True


def version() -> Optional[str]:
    """Defects4J version string, or None if not installed."""
    if not is_available():
        return None
    try:
        out = subprocess.run(
            ["defects4j", "version"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        # `defects4j version` prints "Defects4J version: <X.Y.Z>"
        m = re.search(r"version:\s*(\S+)", out.stdout)
        return m.group(1) if m else out.stdout.strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class TestResult:
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    errored: list[str] = field(default_factory=list)
    compile_errors: bool = False
    elapsed_s: float = 0.0
    raw_stdout: str = ""
    raw_stderr: str = ""
    returncode: int = 0

    @property
    def all_passed(self) -> bool:
        return not self.failed and not self.errored and not self.compile_errors

    @property
    def triggering_failed(self) -> list[str]:
        """Tests known to fail on the buggy version (failure-inducing tests)
        that did NOT pass after our patch.  This is the primary metric for
        an automated program-repair system.
        """
        # Defects4J's export -p tests.trigger gives the list; the reward
        # function uses that list to compute this subset.
        return self.failed  # Set externally by the caller if it knows the trigger list.

    def summary(self) -> str:
        return (f"all_passed={self.all_passed}  "
                f"passed={len(self.passed)}  "
                f"failed={len(self.failed)}  "
                f"errored={len(self.errored)}  "
                f"compile_err={self.compile_errors}  "
                f"elapsed={self.elapsed_s:.1f}s")


# ---------------------------------------------------------------------------
# Checked-out workdir cache
# ---------------------------------------------------------------------------
class _WorkdirCache:
    """Per-(project, version) cached workdir with TTL.

    Defects4J checkout takes ~5-15 s; re-using a cache cuts per-call cost.
    After ``ttl_s`` seconds the workdir is wiped and re-created on next
    ``get_or_create`` to bound disk usage.
    """
    def __init__(self, ttl_s: float = 600.0, base_dir: Optional[str] = None):
        self.ttl_s = ttl_s
        self.base_dir = Path(base_dir or os.environ.get(
            "DEFECTS4J_CACHE_DIR",
            tempfile.gettempdir() + "/d4j_workdirs",
        ))
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[tuple[str, str], tuple[float, Path]] = {}

    def _key_path(self, project: str, version_id: str) -> Path:
        # Defects4J bug IDs are typically "Project-N" or "Project-Nb";
        # we strip the trailing "b" to get the buggy version.
        version_num = re.sub(r"[a-z]+$", "", version_id)
        return self.base_dir / f"{project}-{version_id}" / "checkout"

    def get_or_create(self, project: str, version_id: str) -> Path:
        key = (project, version_id)
        now = time.time()
        if key in self._cache:
            ts, path = self._cache[key]
            if now - ts < self.ttl_s and path.exists():
                return path
            self._evict(key)
        # Cold checkout
        path = self._checkout(project, version_id)
        self._cache[key] = (now, path)
        return path

    def _checkout(self, project: str, version_id: str) -> Path:
        workdir = self._key_path(project, version_id)
        workdir.parent.mkdir(parents=True, exist_ok=True)
        version_num = re.sub(r"[a-z]+$", "", version_id)
        cmd = [
            "defects4j", "checkout",
            "-p", project,
            "-v", f"{version_num}b",                  # buggy version
            "-w", str(workdir),
        ]
        LOG.info("[d4j] %s", " ".join(cmd))
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120)
        return workdir

    def _evict(self, key: tuple[str, str]) -> None:
        project, version_id = key
        path = self._key_path(project, version_id)
        if path.exists():
            shutil.rmtree(path.parent, ignore_errors=True)
        self._cache.pop(key, None)

    def clear(self) -> None:
        """Wipe all cached workdirs (call after training)."""
        for key in list(self._cache.keys()):
            self._evict(key)
        if self.base_dir.exists():
            shutil.rmtree(self.base_dir, ignore_errors=True)
        self.base_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# High-level operations
# ---------------------------------------------------------------------------
class Defects4JRunner:
    """Stateful runner with a built-in workdir cache.

    Usage:

        runner = Defects4JRunner()
        if runner.available:
            r = runner.evaluate(project, version_id, file_path,
                                buggy_method, fixed_method)
            print(r.summary())

    Thread/process safety: a single runner should not be shared across
    processes (the cache maps to disk paths).  In PPO training, create one
    runner per worker and pre-warm the cache.
    """
    def __init__(self, ttl_s: float = 600.0, test_timeout_s: float = 300.0):
        self.cache = _WorkdirCache(ttl_s=ttl_s)
        self.test_timeout_s = test_timeout_s
        self.available = is_available()
        if self.available:
            LOG.info("[d4j] Defects4J %s detected", version())

    # ------- patch application ---------------------------------------------
    @staticmethod
    def _extract_signature(method: str) -> str:
        """Return the method signature: everything up to the first ')' that
        closes the parameter list, whitespace-normalized.
        Handles multi-line signatures: finds the first unbalanced ')'.
        """
        # First, find the opening '(' of the parameter list (after the method name)
        method = method.lstrip()
        # Find a '(' that follows an identifier (the method name)
        paren_idx = -1
        depth = 0
        i = 0
        while i < len(method):
            if method[i] == "(":
                depth += 1
                paren_idx = i
            elif method[i] == ")":
                if depth == 1:
                    return re.sub(r"\s+", " ", method[: i + 1]).strip()
                depth -= 1
            i += 1
        # Fallback: just first line
        head = method.split("\n", 1)[0]
        return re.sub(r"\s+", " ", head).strip()[:200]

    @staticmethod
    def _find_method_span(text: str, signature: str) -> tuple[int, int] | None:
        """Return (open_brace_idx, close_brace_idx) for the method whose
        signature matches in ``text``.  Walks braces from the first '{' to
        its matching '}'.  Returns None if no match.
        """
        sig_norm = re.sub(r"\s+", " ", signature).strip()
        text_norm = re.sub(r"\s+", " ", text)
        # Find candidate positions of the signature
        m = re.search(re.escape(sig_norm) + r"\s*\{", text_norm)
        if not m:
            return None
        # Find the actual '{' in the original text near the match
        # We use the position from normalized text as a hint, then scan
        # the original text for the next '{' after the signature.
        norm_pos = m.end() - 1
        # Walk original text in parallel using a simple approximation:
        # find the same signature in the original text
        sig_re = re.compile(re.escape(sig_norm).replace(r"\ ", r"\s*") + r"\s*\{")
        m_orig = sig_re.search(text)
        if not m_orig:
            return None
        open_idx = m_orig.end() - 1   # position of '{'
        depth = 0
        i = open_idx
        while i < len(text):
            c = text[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return (open_idx, i + 1)   # exclusive end (after '}')
            i += 1
        return None

    @staticmethod
    def _strip_outer_braces(method: str) -> str:
        """Given a method source, return only the BODY (the contents
        between the outermost braces).  Strips the signature and outer braces.
        """
        # Match optional whitespace + ')' + optional 'throws X' + optional '{'
        m = re.search(r"\)\s*(?:throws\s+[A-Za-z0-9_.,\s]+)?\s*\{",
                      method, flags=re.DOTALL)
        if not m:
            return method
        body_start = m.end()      # position right after the outer '{'
        # We're INSIDE the method body; walk forward and find the matching
        # closing brace.  Initial depth = 1 (one open brace already consumed).
        depth = 1
        i = body_start
        while i < len(method):
            c = method[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return method[body_start:i].rstrip() + "\n"
            i += 1
        return method[body_start:].rstrip() + "\n"

    def apply_method_fix(self, workdir: Path, file_path: str,
                        buggy_method: str, fixed_method: str) -> bool:
        """Replace ``buggy_method`` with ``fixed_method`` in ``file_path``.

        Strategy 1: exact substring match (works when dataset snippet is byte-
        identical to source).

        Strategy 2: signature + brace matching (works when indentation /
        comments drift between dataset and source).  We extract the method
        signature from buggy_method, locate the matching method span in the
        file, and replace its body with the body of fixed_method.

        Returns True iff the file was actually modified.
        """
        full = Path(workdir) / file_path
        if not full.exists():
            LOG.error("[d4j] %s does not exist", full)
            return False
        text = full.read_text()

        # Strategy 1: exact substring
        if buggy_method in text:
            new_text = text.replace(buggy_method, fixed_method, 1)
            if new_text != text:
                full.write_text(new_text)
                return True

        # Strategy 2: signature + brace match
        sig = self._extract_signature(buggy_method)
        span = self._find_method_span(text, sig)
        if span is None:
            LOG.error("[d4j] buggy method not found in %s", full)
            return False
        brace_open, brace_close = span
        body = self._strip_outer_braces(fixed_method)
        # Replace body: keep '{' and '}' but insert new body
        new_text = (text[: brace_open + 1]
                    + "\n" + body
                    + text[brace_close - 1:])
        if new_text == text:
            LOG.error("[d4j] brace-match produced identical text in %s", full)
            return False
        full.write_text(new_text)
        return True

    # ------- test execution -------------------------------------------------
    def run_tests(self, workdir: Path) -> TestResult:
        """Run the project's tests, parse the output.

        Defects4J writes a JSON summary to ``<workdir>/target/surefire-reports``
        and a one-line test count to ``failing_tests``/``passing_tests`` in
        the project root.  We parse those (more reliable than stdout).
        """
        t0 = time.time()
        cwd = Path(workdir)
        # D4J uses its own per-project build file ($D4J_BUILD_FILE) and calls
        # `ant -f ...`; the workdir does NOT need a build.xml to exist.  We
        # only sanity-check that the workdir is non-empty (got checkout'd).
        if not cwd.exists() or not any(cwd.iterdir()):
            return TestResult(compile_errors=True, elapsed_s=time.time() - t0,
                              returncode=-1,
                              raw_stderr=f"workdir {cwd} empty or missing")
        cmd = ["defects4j", "test", "-w", str(cwd)]
        try:
            p = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=self.test_timeout_s, check=False,
            )
        except subprocess.TimeoutExpired:
            return TestResult(compile_errors=True, elapsed_s=time.time() - t0,
                              returncode=-2,
                              raw_stderr=f"defects4j test timed out after {self.test_timeout_s}s")

        result = TestResult(
            elapsed_s=time.time() - t0,
            raw_stdout=p.stdout,
            raw_stderr=p.stderr,
            returncode=p.returncode,
        )

        def _to_classmethod(s: str) -> str:
            """Normalize test names: 'method(class)' -> 'class::method'.
            Defects4J has different formats in failing_tests (class::method)
            and all_tests (method(class))."""
            if "::" in s:
                return s
            if "(" in s and s.endswith(")"):
                method, cls = s[:-1].split("(", 1)
                return f"{cls}::{method}"
            return s

        # Defects4J writes:
        #   <workdir>/failing_tests — one entry per failure: a "--- " line
        #     followed by the failure's class::method and full stack trace.
        #     We only want the class::method lines (skip "--- " and stack).
        #   <workdir>/all_tests    — full list (Ant projects only write this,
        #     in "method(class)" format).
        # Maven projects additionally write passing_tests (in class::method).
        failing = cwd / "failing_tests"
        all_t = cwd / "all_tests"
        passing = cwd / "passing_tests"

        failed_set: set[str] = set()
        if failing.exists():
            for ln in failing.read_text().splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                if ln.startswith("--- "):
                    # Test name follows the "--- "
                    name = ln[4:].strip()
                    if name:
                        failed_set.add(name)
                # ignore stack-trace lines

        all_set: set[str] = set()
        if all_t.exists():
            for ln in all_t.read_text().splitlines():
                ln = ln.strip()
                if ln:
                    all_set.add(ln)

        passing_set: set[str] = set()
        if passing.exists():
            for ln in passing.read_text().splitlines():
                ln = ln.strip()
                if ln:
                    passing_set.add(ln)
            if not all_set:
                all_set = passing_set | failed_set

        # Normalize formats so set arithmetic works.
        failed_norm = {_to_classmethod(f) for f in failed_set}
        all_norm = {_to_classmethod(a) for a in all_set}
        passing_norm = {_to_classmethod(p) for p in passing_set}

        # If passing_tests was written, trust it.
        if passing_norm:
            result.passed = sorted(passing_norm)
            result.failed = sorted(failed_norm)
        elif all_norm:
            # Derive passing = all - failing (use normalized).
            result.passed = sorted(all_norm - failed_norm)
            result.failed = sorted(failed_norm)
        elif failed_norm:
            result.failed = sorted(failed_norm)
        else:
            # Nothing on disk — fall back to stdout parsing.
            result = self._parse_from_stdout(result)

        # Heuristic: if any "failing" line mentions compilation, flag it.
        if any("compilation" in f.lower() or "compile" in f.lower()
               for f in result.failed):
            result.compile_errors = True
        return result

    @staticmethod
    def _parse_from_stdout(result: TestResult) -> TestResult:
        """Fallback parser for ``defects4j test`` stdout.

        Format (truncated):
          Running org.apache.commons.math.util.MathUtilsTest
          Tests run: 0, Failures: 0, Errors: 0, Skipped: 0
          ...
          Failing tests: 1
            testFoo: ...
          """
        out = result.raw_stdout
        m = re.search(r"Failing tests:\s+(\d+)", out)
        if m and int(m.group(1)) > 0:
            result.failed = re.findall(r"^\s+(test\w+):", out, flags=re.MULTILINE)
        if "compilation failed" in out.lower() or "error: " in out.lower() and "no tests" in out.lower():
            result.compile_errors = True
        return result

    # ------- end-to-end helper ----------------------------------------------
    def evaluate(self, project: str, version_id: str,
                 file_path: str,
                 buggy_method: str, fixed_method: str) -> TestResult:
        """Checkout → apply → test → return result.  Wraps all three steps."""
        workdir = self.cache.get_or_create(project, version_id)
        # Reset file to the buggy version (defects4j keeps the buggy src on disk;
        # apply_method_fix replaces it in-place).
        applied = self.apply_method_fix(workdir, file_path, buggy_method, fixed_method)
        if not applied:
            return TestResult(compile_errors=True, returncode=-3)
        return self.run_tests(workdir)


# ---------------------------------------------------------------------------
# Pure-Python fallback (no defects4j CLI)
# ---------------------------------------------------------------------------
class ProxyFallback:
    """Stand-in reward when ``defects4j`` is not installed.

    Uses compile + identifier-overlap (the proxies in reward_defects4j.py).
    The user-facing reward function (``compute_real_reward`` in
    reward_defects4j.py) prints a warning on first use and falls through
    here.  This guarantees the training pipeline never crashes on a
    missing CLI — it just degrades to the proxy reward.
    """
    def __init__(self):
        from reward_defects4j import composite_reward  # local import; the file is in the same dir
        self.comp = composite_reward

    def evaluate(self, prediction_code: str, gold_code: str) -> float:
        return self.comp(prediction_code, gold_code)


# ---------------------------------------------------------------------------
# CLI sanity check
# ---------------------------------------------------------------------------
def _cli_smoke() -> int:
    ap = __import__("argparse").ArgumentParser(description=__doc__,
                                               formatter_class=__import__("argparse").RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="Just probe whether defects4j is installed and exit.")
    args = ap.parse_args()

    if args.check:
        if is_available():
            print(f"[d4j] OK — version {version()}")
            return 0
        else:
            print("[d4j] NOT available — install from https://github.com/rjust/defects4j")
            print("       then export PATH=$PATH:/opt/defects4j/framework/bin "
                  "DEFECTS4J_HOME=/opt/defects4j")
            return 1

    print(f"[d4j] available = {is_available()}  version = {version()}")
    if not is_available():
        return 0
    runner = Defects4JRunner()
    # Probe a known bug (Chart-1 is small and quick).
    print("[d4j] probing Chart-1 to confirm end-to-end works...")
    # We have no buggy/fixed methods here without a real dataset; the
    # smoke run only verifies that checkout works.  Use a short timeout.
    try:
        workdir = runner.cache.get_or_create("Chart", "1")
        print(f"[d4j] checkout OK → {workdir}")
    except Exception as e:                                     # noqa: BLE001
        print(f"[d4j] checkout FAILED: {e!r}")
        return 1
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(_cli_smoke())