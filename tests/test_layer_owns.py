"""Offline tests for --layer-owns per-layer responsibility masks in the joint SPSA learner.

No server, no task files: tasks are SimpleNamespace fakes, rewards are hand-set.
Runnable standalone (`python tests/test_layer_owns.py`, prints PASS/FAIL without
pytest) and under pytest (`python -m pytest tests/ -q`).
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rudder.learners.spsa import (  # noqa: E402
    aggregate_spsa_grad,
    build_layer_masks,
    evaluate,
    evaluate_detail,
    parse_layer_owns,
)


def _tasks(*ids):
    return [SimpleNamespace(id=tid) for tid in ids]


def test_parse_layer_owns():
    owns = parse_layer_owns("hard09_dedupe_sorted:24,hard11_lru2:36", [24, 36])
    assert owns == {"hard09_dedupe_sorted": [24], "hard11_lru2": [36]}
    # one task may claim several layers via repeated entries
    assert parse_layer_owns("t1:12,t1:36,t2:24", [12, 24, 36]) == {"t1": [12, 36], "t2": [24]}
    # duplicate claims are deduped; empty spec yields the all-own default
    assert parse_layer_owns("t1:24,t1:24", [24]) == {"t1": [24]}
    assert parse_layer_owns("", [24]) == {}
    assert parse_layer_owns(None, [24]) == {}


def test_unknown_layer_errors():
    for spec in ("t1:99", "t1:24,t2:99"):
        try:
            parse_layer_owns(spec, [24, 36])
        except SystemExit as exc:
            msg = str(exc)
            assert "99" in msg and "layer" in msg.lower(), msg
        else:
            raise AssertionError(f"expected SystemExit for {spec!r}")


def test_malformed_entries_error():
    for spec in ("t1", ":24", "t1:", "t1:abc"):
        try:
            parse_layer_owns(spec, [24])
        except SystemExit:
            pass
        else:
            raise AssertionError(f"expected SystemExit for {spec!r}")


def test_mask_building():
    # fake dim=4 embeddings over layers [24, 36] -> flat dim 8
    tasks = _tasks("t1", "t2", "t3")
    masks = build_layer_masks({"t1": [24], "t2": [36]}, tasks, [24, 36], dim=4, dim_total=8)
    # slice i of the flat vector corresponds to layers[i]
    assert masks["t1"].tolist() == [1, 1, 1, 1, 0, 0, 0, 0]
    assert masks["t2"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    # unlisted task owns ALL layers (backward-compatible default)
    assert masks["t3"].tolist() == [1, 1, 1, 1, 1, 1, 1, 1]

    # multi-layer ownership follows layer order, not claim order
    m1 = build_layer_masks({"t1": [12, 36]}, _tasks("t1"), [12, 24, 36], dim=2, dim_total=6)
    m2 = build_layer_masks({"t1": [36, 12]}, _tasks("t1"), [12, 24, 36], dim=2, dim_total=6)
    assert m1["t1"].tolist() == [1, 1, 0, 0, 1, 1]
    assert m2["t1"].tolist() == [1, 1, 0, 0, 1, 1]


def test_gradient_aggregation_owned():
    # 2 layers x dim 2, unit-norm d
    d = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    rps = [2.0, 0.0]
    rms = [0.0, 1.0]
    weights = [0.75, 0.25]  # normalized (raw 3:1)
    masks = [
        np.array([1, 1, 0, 0], dtype=np.float32),  # task 1 owns layer 0
        np.array([0, 0, 1, 1], dtype=np.float32),  # task 2 owns layer 1
    ]
    grad = aggregate_spsa_grad(d, delta=1.0, rps=rps, rms=rms, weights=weights, masks=masks)
    # hand: 0.75*(2-0)/(2*1)*d*m1 + 0.25*(0-1)/(2*1)*d*m2
    expected = np.array([0.375, 0.375, -0.0625, -0.0625], dtype=np.float32)
    assert np.allclose(grad, expected), grad
    # task 2's (negative) gradient must not touch task 1's slice (and v.v.)
    assert grad[0] == grad[1] and grad[2] == grad[3]
    assert grad[0] > 0 and grad[2] < 0


def test_default_mask_all_ones_equals_old_formula():
    d = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    tasks = _tasks("t1", "t2")
    masks = build_layer_masks({}, tasks, [24, 36], dim=2, dim_total=4)
    assert (masks["t1"] == 1.0).all() and (masks["t2"] == 1.0).all()

    rps = [2.0, 0.0]
    rms = [0.0, 1.0]
    raw = {"t1": 3.0, "t2": 1.0}
    total = raw["t1"] + raw["t2"]
    weights = [raw["t1"] / total, raw["t2"] / total]

    grad = aggregate_spsa_grad(
        d, delta=1.0, rps=rps, rms=rms, weights=weights, masks=[masks[t.id] for t in tasks]
    )
    # old formula: weighted-mean finite difference times d
    rp_mean = (raw["t1"] * rps[0] + raw["t2"] * rps[1]) / total
    rm_mean = (raw["t1"] * rms[0] + raw["t2"] * rms[1]) / total
    old = (rp_mean - rm_mean) / (2 * 1.0) * d
    assert np.allclose(grad, old), (grad, old)


def test_evaluate_detail_returns_per_task_rewards():
    tasks = _tasks("a", "b")

    def fake_reward(t, client, model, insight, layers):
        return 1.0 if t.id == "a" else 0.0

    # (mean, per_task_list, passed, n) with the per-task list in train order
    mean, per, passed, n = evaluate_detail(tasks, None, None, None, [24], fake_reward, {"a": 1.0})
    assert (n, per, passed) == (2, [1.0, 0.0], 0)
    assert mean == 0.5

    mean3, per3, _, _ = evaluate_detail(
        tasks, None, None, None, [24], fake_reward, {"a": 3.0, "b": 1.0}
    )
    assert mean3 == 0.75 and per3 == [1.0, 0.0]

    # unchanged evaluate() signature/behavior: (mean, passed, n)
    mean2, passed2, n2 = evaluate(tasks, None, None, None, [24], fake_reward)
    assert (mean2, passed2, n2) == (0.5, 0, 2)


def _run_all():
    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run_all())

