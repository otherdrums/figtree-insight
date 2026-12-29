from __future__ import annotations

import base64
from typing import Any

import numpy as np
import requests


class InsightServerClient:
    """Client for the patched llama-server-insights endpoints.

    Falls back gracefully for baseline servers that don't have insight endpoints.
    """

    def __init__(self, endpoint: str, timeout: int = 300):
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout

    def health(self) -> dict[str, Any]:
        r = requests.get(f"{self.endpoint}/health", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def props(self) -> dict[str, Any]:
        r = requests.get(f"{self.endpoint}/props", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def capabilities(self) -> dict[str, Any]:
        r = requests.get(f"{self.endpoint}/insights/capabilities", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def register_insight(self, *, insight_id: str, vector: np.ndarray, layer: int | None = None, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        payload = {
            "insight_id": insight_id,
            "layer": layer,
            "dtype": "f32",
            "vector_b64": base64.b64encode(vec.tobytes()).decode("ascii"),
            "dim": int(vec.shape[0]),
            "norm": float(np.linalg.norm(vec)),
            "meta": meta or {},
        }
        r = requests.post(f"{self.endpoint}/insights/register", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def logprob(self, *, prompt: str, continuation: str, insight_ids: list[str] | None = None) -> dict[str, Any]:
        payload = {"prompt": prompt, "continuation": continuation, "insight_ids": insight_ids or []}
        r = requests.post(f"{self.endpoint}/insights/logprob", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def loss(self, *, prompt: str, gold_continuation: str, insight_ids: list[str] | None = None, objective: str = "nll") -> dict[str, Any]:
        payload = {"prompt": prompt, "gold_continuation": gold_continuation, "insight_ids": insight_ids or [], "objective": objective}
        r = requests.post(f"{self.endpoint}/insights/loss", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def chat_completion(self, *, messages: list[dict[str, str]], model: str, insight_ids: list[str] | None = None, insight_mode: str = "off", **kwargs: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": model, "messages": messages, "stream": False, **kwargs}
        if insight_ids:
            payload["insight_ids"] = insight_ids
            payload["insight_mode"] = insight_mode
        r = requests.post(f"{self.endpoint}/v1/chat/completions", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()
