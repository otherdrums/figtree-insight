from __future__ import annotations
import argparse, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    hints = []
    seen = set()
    for line in Path(args.events).read_text().splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        if ev.get("success"):
            continue
        for t in ev.get("turns", []):
            err = t.get("error") or ""
            resp = t.get("response_text") or ""
            if "compile_error" in err and "getline" in resp and "no getline" not in seen:
                hints.append(
                    "Do not use getline(); it may be unavailable. Use fgets() or getchar() instead."
                )
                seen.add("no getline")
            if "compile_error" in err and len(resp.strip()) == 0 and "empty" not in seen:
                hints.append("Always return complete, non-empty C source in a single ```c block.")
                seen.add("empty")
            if "compile_error" in err and resp.count("{") != resp.count("}"):
                hints.append(
                    "Ensure all braces are balanced and the code is complete (no truncation)."
                )
                seen.add("braces")
    # generic distilled hints
    base = [
        "Use only standard C headers (stdio.h, stdlib.h, string.h, ctype.h).",
        "Keep code compact to avoid truncation; include all closing braces and return 0.",
        "Prefer fgets/getchar over POSIX-only functions.",
    ]
    for b in base:
        if b not in hints:
            hints.append(b)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"global": hints}, indent=2) + "\n")
    print(json.dumps({"out": args.out, "n_hints": len(hints)}))


if __name__ == "__main__":
    main()
