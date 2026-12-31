"""Offline tests: bench.runner._chat_completion retry semantics.

Transient server conditions (connection errors, timeouts, HTTP 5xx) must be
retried; 4xx must fail immediately. No server.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests

import bench.runner as runner


class _Resp:
    def __init__(self, status):
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            e = requests.HTTPError(f"{self.status_code} client error")
            e.response = self
            raise e

    def json(self):
        return {"choices": [{"message": {"content": "ok"}}]}


class _Post:
    """Fake requests.post: consume a sequence of events (exceptions or status codes),
    the last one repeats. Counts calls."""

    def __init__(self, seq):
        self.seq = list(seq)
        self.calls = 0

    def __call__(self, url, json=None, timeout=None, **kw):
        self.calls += 1
        s = self.seq[0] if len(self.seq) > 1 else self.seq[-1]
        if len(self.seq) > 1:
            self.seq.pop(0)
        if isinstance(s, Exception):
            raise s
        return _Resp(s)


def _run(seq, retries=2):
    orig = runner.requests.post
    post = _Post(seq)
    runner.requests.post = post
    try:
        out = runner._chat_completion(
            "http://x",
            "m",
            [{"role": "user", "content": "hi"}],
            retries=retries,
            retry_delay=0,
        )
        return out, post.calls
    finally:
        runner.requests.post = orig


def test_connection_error_then_success():
    out, calls = _run([requests.ConnectionError("boom"), 200])
    assert out["choices"][0]["message"]["content"] == "ok"
    assert calls == 2


def test_timeout_then_success():
    out, calls = _run([requests.ReadTimeout("slow"), 200])
    assert calls == 2


def test_5xx_retried_then_success():
    out, calls = _run([503, 200])
    assert calls == 2


def test_4xx_not_retried():
    try:
        _run([400])
        raise AssertionError("4xx must raise")
    except requests.HTTPError:
        pass
    # calls counted before the raise propagates
    orig = runner.requests.post
    post = _Post([400])
    runner.requests.post = post
    try:
        try:
            runner._chat_completion(
                "http://x",
                "m",
                [{"role": "user", "content": "hi"}],
                retries=2,
                retry_delay=0,
            )
        except requests.HTTPError:
            pass
        assert post.calls == 1
    finally:
        runner.requests.post = orig


def test_exhausted_retries_raise():
    orig = runner.requests.post
    post = _Post([503, 503, 503])
    runner.requests.post = post
    try:
        try:
            runner._chat_completion(
                "http://x",
                "m",
                [{"role": "user", "content": "hi"}],
                retries=2,
                retry_delay=0,
            )
            raise AssertionError("exhausted retries must raise")
        except requests.HTTPError:
            pass
        assert post.calls == 3
    finally:
        runner.requests.post = orig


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
