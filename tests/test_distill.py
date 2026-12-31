"""Offline tests for rudder.learners.distill (context distillation).

Standalone-runnable and pytest-compatible; no server.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rudder.learners.distill import context_prompt, load_teacher, make_distill_reward


def _task(**kw):
    base = dict(
        id="t1",
        prompt="Read two ints and print the sum.",
        gold_solution="x",
        context="House style: hex.",
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_context_prompt_placement():
    t = _task()
    p = context_prompt(t)
    # context must live in the SYSTEM message, verbatim, before the user turn
    assert "House style: hex." in p
    assert p.index("House style: hex.") < p.index("<|im_start|>user")
    # bare prompt (student) has no context
    from rudder.learners.spsa import chat_prompt_for

    assert "House style" not in chat_prompt_for(t)


def test_load_teacher():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "teacher.jsonl"
        p.write_text(
            json.dumps({"task_id": "a", "per_token": [1.0, 2.0]})
            + "\n"
            + json.dumps({"task_id": "b", "per_token": [-0.5]})
            + "\n"
        )
        teacher = load_teacher(str(p))
        assert teacher["a"] == [1.0, 2.0]
        assert teacher["b"] == [-0.5]


class _FakeClient:
    def __init__(self, per):
        self.per = per
        self.applied = 0
        self.cleared = 0

    def logprob(self, *, pairs, steer=None):
        assert len(pairs) == 1
        return {"logprobs": [{"per_token": self.per, "logprob": sum(self.per)}]}

    def apply(self, **kw):
        self.applied += 1

    def clear(self):
        self.cleared += 1


def test_distill_reward_gap_math():
    # teacher [1,2,3,4,5,6,7,8,9,10]; student = teacher - 1 => all gaps -1
    teacher = {"t1": [float(i) for i in range(1, 11)]}
    fn = make_distill_reward(teacher, shape="mean")
    client = _FakeClient([float(i - 1) for i in range(1, 11)])
    r = fn(_task(), client, "m", np.zeros(4, dtype=np.float32), [24])
    assert abs(r - (-1.0)) < 1e-9
    assert client.applied == 1 and client.cleared == 1

    # worst shape: worst 10% of 10 gaps = the single -1 => -1
    fn_w = make_distill_reward(teacher, shape="worst")
    rw = fn_w(_task(), client, "m", np.zeros(4, dtype=np.float32), [24])
    assert abs(rw - (-1.0)) < 1e-9

    # missing teacher entry -> -100
    fn_m = make_distill_reward({}, shape="mean")
    assert fn_m(_task(), client, "m", np.zeros(4, dtype=np.float32), [24]) == -100.0


def test_distill_reward_truncation():
    teacher = {"t1": [1.0, 2.0, 3.0]}
    fn = make_distill_reward(teacher, shape="mean")
    client = _FakeClient([0.0, 0.0, 0.0, 0.0])  # longer student: truncate to teacher len
    r = fn(_task(), client, "m", np.zeros(4, dtype=np.float32), [24])
    assert abs(r - (-2.0)) < 1e-9  # mean of [-1,-2,-3]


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
