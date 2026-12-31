"""Offline tests for rudder.backends.hf (implementation #2 of the engine contract).

Standalone-runnable and pytest-compatible; no server. Downloads a tiny decoder
(sshleifer/tiny-gpt2) once and skips if the network/model is unavailable.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

TINY = "hf-internal-testing/tiny-random-gpt2"

_backend = None
_load_error = None


def _get_backend():
    global _backend, _load_error
    if _backend is None and _load_error is None:
        try:
            from rudder.backends.hf import HFLocalBackend

            _backend = HFLocalBackend(TINY)
        except Exception as e:  # noqa: BLE001 - offline/CI: skip suite
            _load_error = e
    if _backend is None:
        raise RuntimeError(f"tiny model unavailable, skipping suite: {_load_error}")
    return _backend


def test_capabilities():
    b = _get_backend()
    caps = b.capabilities()
    assert caps["backend"] == "hf-local"
    assert caps["n_layer"] >= 2 and caps["n_embd"] >= 1
    assert 1 <= caps["crystal_layer_default"] <= caps["n_layer"]
    assert "steer" not in caps["supports"]  # single-tenant by construction


def test_logprob_shape_and_per_token():
    b = _get_backend()
    r = b.logprob(
        pairs=[
            {"prompt": "The capital of France is", "continuation": " Paris"},
            {"prompt": "The capital of France is", "continuation": " London"},
        ]
    )
    lps = r["logprobs"]
    assert [p["index"] for p in lps] == [0, 1]
    for p in lps:
        assert p["n_scored"] >= 1
        assert len(p["per_token"]) == p["n_scored"]
        assert abs(sum(p["per_token"]) - p["logprob"]) < 1e-4
        assert np.isfinite(p["logprob"])


def test_continuation_boundary_merge():
    # prompt ends mid-word so a BPE merge crosses the boundary; the offset
    # mapping must still attribute the merged token to the continuation
    b = _get_backend()
    r = b.logprob(pairs=[{"prompt": "The cap", "continuation": "ital of France is Paris"}])
    p = r["logprobs"][0]
    assert p["n_scored"] >= 1 and np.isfinite(p["logprob"])


def test_identity_gate():
    b = _get_backend()
    assert b.identity_gate(layers=[1]), "zero vector must be bit-identical to baseline"


def test_nonzero_differs_and_clear_restores():
    b = _get_backend()
    caps = b.capabilities()
    rng = np.random.default_rng(7)
    vec = rng.standard_normal(caps["n_embd"]).astype(np.float32)
    vec *= 0.7 / (np.linalg.norm(vec) + 1e-9)
    anchor = {"prompt": "The capital of France is", "continuation": " Paris"}
    base = b.logprob(pairs=[anchor])["logprobs"][0]["logprob"]
    b.apply(vector=vec, layer=caps["crystal_layer_default"])
    try:
        steered = b.logprob(pairs=[anchor])["logprobs"][0]["logprob"]
        assert abs(steered - base) > 1e-6, "nonzero residual must change the logprob"
    finally:
        b.clear()
    after = b.logprob(pairs=[anchor])["logprobs"][0]["logprob"]
    assert after == base, "clear() must restore bit-baseline"


def test_apply_chain_identity():
    b = _get_backend()
    caps = b.capabilities()
    layers = [1, caps["n_layer"]]  # first + last block
    flat = np.zeros(2 * caps["n_embd"], dtype=np.float32)
    anchor = {"prompt": "The capital of France is", "continuation": " Paris"}
    base = b.logprob(pairs=[anchor])["logprobs"][0]["logprob"]
    b.apply_chain(flat, layers)
    try:
        chained = b.logprob(pairs=[anchor])["logprobs"][0]["logprob"]
        assert chained == base, "zero chain must be bit-identical to baseline"
    finally:
        b.clear()
    assert b.logprob(pairs=[anchor])["logprobs"][0]["logprob"] == base


def test_register_and_apply_by_id():
    b = _get_backend()
    caps = b.capabilities()
    rng = np.random.default_rng(3)
    vec = rng.standard_normal(caps["n_embd"]).astype(np.float32)
    anchor = {"prompt": "The capital of France is", "continuation": " Paris"}
    base = b.logprob(pairs=[anchor])["logprobs"][0]["logprob"]
    b.register(insight_id="t1", vector=vec, layer=1, meta={"src": "test"})
    b.apply(insight_id="t1")
    try:
        assert b.logprob(pairs=[anchor])["logprobs"][0]["logprob"] != base
    finally:
        b.clear()
    assert b.logprob(pairs=[anchor])["logprobs"][0]["logprob"] == base


def test_completion_greedy_deterministic():
    b = _get_backend()
    a = b.completion(prompt="The capital of France is", n_predict=6)
    c = b.completion(prompt="The capital of France is", n_predict=6)
    assert a["content"] == c["content"]
    assert a["n_predict"] >= 1


def test_completion_runs_under_steering():
    b = _get_backend()
    caps = b.capabilities()
    b.apply(vector=np.zeros(caps["n_embd"], dtype=np.float32), layer=1)
    try:
        r = b.completion(prompt="The capital of France is", n_predict=4)
        assert r["n_predict"] >= 1
    finally:
        b.clear()


def test_distill_reward_drop_in():
    """The distill learner must run against the HF backend unmodified
    (drop-in for InsightServerClient): zero residual -> student == teacher."""
    from types import SimpleNamespace

    from rudder.learners.distill import make_distill_reward
    from rudder.learners.spsa import chat_prompt_for, gold_continuation

    b = _get_backend()
    caps = b.capabilities()
    task = SimpleNamespace(id="t1", prompt="Print the sum of 2 and 3.", gold_solution="5")
    prompt = chat_prompt_for(task)
    cont = gold_continuation(task)
    tgt = b.logprob(pairs=[{"prompt": prompt, "continuation": cont}])["logprobs"][0]["per_token"]
    assert len(tgt) >= 1
    fn = make_distill_reward({"t1": tgt}, "mean")
    r = fn(
        task,
        b,
        "model",
        np.zeros(caps["n_embd"], dtype=np.float32),
        [caps["crystal_layer_default"]],
    )
    assert abs(r) < 1e-4, f"zero residual must reproduce the teacher exactly, got {r}"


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
