"""Offline tests for the jepa pairs-mode (task -> boundary pair prediction).

Standalone-runnable (python tests/test_jepa_pairs.py) and pytest-compatible.
No server, no repo data: synthetic pairs only.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from rudder.learners.jepa import JEPA, _ngram_features, load_pairs, normalize_boundary


def test_normalize_boundary():
    z = np.zeros(8, dtype=np.float32)
    assert np.linalg.norm(normalize_boundary(z)) == 0.0
    v = np.arange(1, 9, dtype=np.float32)
    u = normalize_boundary(v)
    assert abs(float(np.linalg.norm(u)) - 1.0) < 1e-6
    assert np.allclose(u, v / np.linalg.norm(v))


def test_features_deterministic():
    a = _ngram_features("int parse_int(const char *s); return 42;")
    b = _ngram_features("int parse_int(const char *s); return 42;")
    assert torch.equal(a, b)
    c = _ngram_features("different prompt text")
    assert not torch.equal(a, c)


def test_load_pairs():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        np.save(td / "b1.npy", np.array([3.0, 4.0], dtype=np.float32))
        np.save(td / "b2.npy", np.array([1.0, 0.0], dtype=np.float32))
        bmap = {"t1": str(td / "b1.npy"), "ghost": str(td / "b1.npy")}
        (td / "bmap.json").write_text(json.dumps(bmap))
        extra = [{"task_id": "t2", "boundary": str(td / "b2.npy")}]
        (td / "extra.jsonl").write_text("\n".join(json.dumps(e) for e in extra) + "\n")

        tasks = [
            SimpleNamespace(id="t1", prompt="prompt one"),
            SimpleNamespace(id="t2", prompt="prompt two"),
        ]
        args = SimpleNamespace(
            boundaries=str(td / "bmap.json"), pairs_extra=str(td / "extra.jsonl")
        )
        pairs = load_pairs(args, tasks)
        assert [p[0] for p in pairs] == ["t1", "t2"]  # ghost skipped
        assert pairs[0][1] == "prompt one"
        # normalized targets: [3,4]/5 and [1,0]
        assert np.allclose(pairs[0][2], np.array([0.6, 0.8], dtype=np.float32), atol=1e-6)
        assert np.allclose(pairs[1][2], np.array([1.0, 0.0], dtype=np.float32), atol=1e-6)


def test_pairs_overfit():
    """The model must be able to memorize a few (prompt, boundary) pairs."""
    torch.manual_seed(0)
    np.random.seed(0)
    rng = np.random.default_rng(0)
    dim = 16
    prompts = ["task alpha prompt", "task beta prompt", "task gamma prompt"]
    targets = []
    for _ in prompts:
        v = rng.standard_normal(dim).astype(np.float32)
        targets.append(torch.from_numpy(v / np.linalg.norm(v)))

    model = JEPA(out=dim)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    feats = [(_ngram_features(p), y) for p, y in zip(prompts, targets)]
    for epoch in range(150):
        for x, y in feats:
            pred = model(x.unsqueeze(0))
            loss = torch.mean((pred - y) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()

    for x, y in feats:
        with torch.no_grad():
            pr = model(x.unsqueeze(0)).squeeze(0)
        cos = float(torch.dot(pr, y) / (pr.norm() + 1e-9))
        assert cos > 0.9, f"pair cosine {cos:.3f} <= 0.9"


def _main() -> int:
    failures = []
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failures.append((fn.__name__, e))
            print(f"FAIL {fn.__name__}: {e}")
    print(f"{len(tests) - len(failures)}/{len(tests)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_main())
