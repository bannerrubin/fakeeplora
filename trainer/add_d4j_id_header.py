"""One-shot: prefix # d4j-id: <bug_id> to rows with Defects4J-style bug_id.

Reads an existing pairs.jsonl (one record per line, with fields source/bug_id/input/output)
and writes a copy with the d4j-id header prepended to ``input``.  Rows whose
bug_id is not Defects4J-compatible (e.g. ``chathuranga-63521``) are passed
through unchanged.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


D4J_BUG_ID = re.compile(r"^[A-Z][A-Za-z0-9]+-\d+[a-z]?$")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in",  dest="src", required=True, type=Path)
    ap.add_argument("--out", dest="dst", required=True, type=Path)
    ap.add_argument("--inplace", action="store_true",
                    help="Overwrite --in with the patched version.")
    args = ap.parse_args()

    src = args.src
    dst = args.dst if not args.inplace else src
    if dst.exists() and not args.inplace:
        print(f"[d4j-id] ERROR: {dst} already exists; use --inplace to overwrite.",
              file=sys.stderr)
        return 1

    n_total = 0
    n_d4j   = 0
    n_chath = 0
    with src.open() as f_in, dst.open("w", encoding="utf-8") as f_out:
        for ln in f_in:
            ln = ln.strip()
            if not ln:
                continue
            n_total += 1
            r = json.loads(ln)
            bid = r.get("bug_id", "")
            if D4J_BUG_ID.match(bid):
                if not r.get("input", "").startswith("# d4j-id:"):
                    r["input"] = f"# d4j-id: {bid}\n\n" + r["input"]
                n_d4j += 1
            else:
                n_chath += 1
            f_out.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[d4j-id] total={n_total}  d4j_prefixed={n_d4j}  unchanged={n_chath}")
    print(f"[d4j-id] wrote {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())