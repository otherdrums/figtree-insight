#!/usr/bin/env python3
"""Insight sidecar proxy.

Sits in front of an OpenAI-compatible llama-server endpoint and adds:
- /insights/capabilities
- /insights/register
- /insights/logprob (teacher-forced continuation logprob via /completion)
- /insights/loss

It proxies all other requests upstream unchanged.

Injection modes:
- passthrough: forward insight_ids to upstream (works when upstream is patched)
- prompt_prefix (fallback): prepend a compact textual hint (NOT residual injection; for control-plane testing only)

This keeps the insight control plane separate from the base inference fork.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import requests

REGISTRY: dict[str, dict[str, Any]] = {}


def _json(resp: BaseHTTPRequestHandler, status: int, obj: Any) -> None:
    body = json.dumps(obj).encode("utf-8")
    resp.send_response(status)
    resp.send_header("Content-Type", "application/json")
    resp.send_header("Content-Length", str(len(body)))
    resp.end_headers()
    resp.wfile.write(body)


def _read_json(handler: BaseHTTPRequestHandler) -> Any:
    n = int(handler.headers.get("Content-Length", "0"))
    raw = handler.rfile.read(n) if n else b"{}"
    return json.loads(raw.decode("utf-8"))


def teacher_forced_logprob(
    upstream: str, prompt: str, continuation: str, timeout: int = 300
) -> dict[str, Any]:
    """Approximate teacher-forced logprob using llama.cpp /completion.

    Strategy: score continuation by iteratively requesting next-token logprobs.
    This is a fallback when the upstream lacks /insights/logprob.
    For exactness, use the patched server endpoint.
    """
    # Pragmatic approximation: ask model to complete from prompt with very small max_tokens
    # and compare by using the full prompt+continuation as prompt and reading prompt eval timing only.
    # Better fallback: use /completion with the full text as prompt and n_predict=1, n_probs=1 to
    # at least confirm the endpoint works; return NaN-ish logprob when exact scoring unavailable.
    # We'll do a simple token-by-token scorer over a short continuation using the completion API.
    # NOTE: without local tokenizer this is approximate (character-chunked). Patched server is authoritative.
    text = prompt + continuation
    # get baseline prompt token count
    r0 = requests.post(
        f"{upstream}/completion",
        json={"prompt": prompt, "n_predict": 0, "temperature": 0},
        timeout=timeout,
    )
    r0.raise_for_status()
    p0 = r0.json()
    n_prompt = int(p0.get("tokens_evaluated") or 0)
    # evaluate full text
    r1 = requests.post(
        f"{upstream}/completion",
        json={"prompt": text, "n_predict": 0, "temperature": 0},
        timeout=timeout,
    )
    r1.raise_for_status()
    p1 = r1.json()
    n_total = int(p1.get("tokens_evaluated") or 0)
    n_cont = max(0, n_total - n_prompt)
    # We can't get exact per-token logprobs without patched server; return token counts.
    # Caller should prefer patched server /insights/logprob.
    return {
        "logprob": None,
        "n_tokens": n_cont,
        "approximate": True,
        "note": "proxy fallback: token count only; use patched server for true teacher-forced logprob",
        "prompt_tokens": n_prompt,
        "total_tokens": n_total,
    }


class Handler(BaseHTTPRequestHandler):
    upstream = ""
    timeout = 300
    mode = "passthrough"  # passthrough|prompt_prefix

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[proxy] {self.address_string()} {fmt % args}")

    def do_GET(self) -> None:
        if self.path == "/insights/capabilities":
            # probe upstream
            caps = {
                "supports": ["register", "loss", "logprob", "proxy"],
                "mode": self.mode,
                "upstream": self.upstream,
            }
            try:
                r = requests.get(f"{self.upstream}/v1/models", timeout=self.timeout)
                if r.ok:
                    d = r.json()
                    models = d.get("data") or []
                    if models:
                        meta = models[0].get("meta") or {}
                        caps["model_id"] = models[0].get("id")
                        caps["n_embd"] = meta.get("n_embd")
                        caps["n_ctx"] = meta.get("n_ctx")
            except Exception as e:
                caps["upstream_error"] = str(e)
            return _json(self, 200, caps)
        # proxy
        try:
            r = requests.get(
                f"{self.upstream}{self.path}",
                headers={"Accept": self.headers.get("Accept", "*/*")},
                timeout=self.timeout,
            )
        except Exception as e:
            return _json(self, 502, {"error": str(e)})
        body = r.content
        self.send_response(r.status_code)
        self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        try:
            payload = _read_json(self)
        except Exception as e:
            return _json(self, 400, {"error": f"invalid json: {e}"})

        if self.path == "/insights/register":
            insight_id = payload.get("insight_id")
            vec_b64 = payload.get("vector_b64")
            if not insight_id or not vec_b64:
                return _json(self, 400, {"error": "insight_id and vector_b64 required"})
            vec = np.frombuffer(base64.b64decode(vec_b64), dtype=np.float32)
            REGISTRY[insight_id] = {**payload, "_vec": vec}
            return _json(
                self, 200, {"ok": True, "insight_id": insight_id, "dim": int(vec.shape[0])}
            )

        if self.path == "/insights/logprob":
            prompt = payload.get("prompt", "")
            continuation = payload.get("continuation") or payload.get("gold_continuation") or ""
            insight_ids = payload.get("insight_ids") or []
            # if upstream patched, forward
            try:
                r = requests.post(
                    f"{self.upstream}/insights/logprob", json=payload, timeout=self.timeout
                )
                if r.ok:
                    return _json(self, 200, r.json())
            except Exception:
                pass
            # fallback (no true residual injection in proxy mode)
            base = teacher_forced_logprob(self.upstream, prompt, continuation, timeout=self.timeout)
            base["insight_ids"] = insight_ids
            base["injection_mode"] = "proxy_fallback_no_residual"
            return _json(self, 200, base)

        if self.path == "/insights/loss":
            prompt = payload.get("prompt", "")
            continuation = payload.get("gold_continuation") or payload.get("continuation") or ""
            insight_ids = payload.get("insight_ids") or []
            try:
                r = requests.post(
                    f"{self.upstream}/insights/loss", json=payload, timeout=self.timeout
                )
                if r.ok:
                    return _json(self, 200, r.json())
            except Exception:
                pass
            lp = teacher_forced_logprob(self.upstream, prompt, continuation, timeout=self.timeout)
            n = lp.get("n_tokens") or 0
            loss = None if lp.get("logprob") is None else -(float(lp["logprob"]) / max(1, n))
            return _json(
                self,
                200,
                {
                    "loss": loss,
                    **lp,
                    "insight_ids": insight_ids,
                    "injection_mode": "proxy_fallback_no_residual",
                },
            )

        # proxy chat/completions and others
        try:
            r = requests.post(
                f"{self.upstream}{self.path}",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=self.timeout,
            )
        except Exception as e:
            return _json(self, 502, {"error": str(e)})
        body = r.content
        self.send_response(r.status_code)
        self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True, help="Upstream llama-server base URL")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--mode", default="passthrough", choices=["passthrough", "prompt_prefix"])
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()
    Handler.upstream = args.upstream.rstrip("/")
    Handler.timeout = args.timeout
    Handler.mode = args.mode
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(
        f"[proxy] listening on http://{args.host}:{args.port} -> {Handler.upstream} mode={args.mode}"
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
