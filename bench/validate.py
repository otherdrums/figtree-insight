from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def validate(tasks_path: str) -> int:
    ok = 0
    total = 0
    for line in Path(tasks_path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        t = json.loads(line)
        total += 1
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "main.c"
            src.write_text(t["gold_solution"])
            out = Path(td) / "main"
            cmd = []
            for c in t["compile_cmd"]:
                if c == "main.c":
                    cmd.append(str(src))
                elif c == "main":
                    cmd.append(str(out))
                else:
                    cmd.append(c)
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                print(f"COMPILE FAIL {t['id']}\n{p.stderr[:800]}")
                continue
            passed = True
            for i, test in enumerate(t["tests"]):
                r = subprocess.run(
                    [str(out)], input=test["stdin"], capture_output=True, text=True, timeout=10
                )
                got = r.stdout.replace("\r\n", "\n")
                want = test["stdout"].replace("\r\n", "\n")
                if got != want:
                    print(f"TEST FAIL {t['id']}[{i}] want={want!r} got={got!r}")
                    passed = False
            if passed:
                print(f"PASS {t['id']}")
                ok += 1
    print(f"ok {ok}/{total}")
    return 0 if ok == total else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    args = ap.parse_args()
    raise SystemExit(validate(args.tasks))


if __name__ == "__main__":
    main()
