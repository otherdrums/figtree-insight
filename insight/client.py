from __future__ import annotations

import base64
from typing import Any

import numpy as np
import requests


class InsightServerClient:
    """Client for the patched llama-server-insights endpoints (control-vector residual injection)."""

    def __init__(self, endpoint: str, timeout: int = 300):
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        r = requests.post(f"{self.endpoint}{path}", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def _get(self, path: str) -> dict[str, Any]:
        r = requests.get(f"{self.endpoint}{path}", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def capabilities(self) -> dict[str, Any]:
        return self._get("/insights/capabilities")

    def register(
        self,
        *,
        insight_id: str,
        vector: np.ndarray,
        layer: int | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        return self._post(
            "/insights/register",
            {
                "insight_id": insight_id,
                "layer": layer,
                "vector_b64": base64.b64encode(vec.tobytes()).decode("ascii"),
                "meta": meta or {},
            },
        )

    def apply(
        self, *, insight_id: str | None = None, vector: np.ndarray | None = None, layer: int
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"layer": layer}
        if insight_id is not None:
            payload["insight_id"] = insight_id
        elif vector is not None:
            vec = np.asarray(vector, dtype=np.float32).reshape(-1)
            payload["vector_b64"] = base64.b64encode(vec.tobytes()).decode("ascii")
        else:
            raise ValueError("insight_id or vector required")
        return self._post("/insights/apply", payload)

    def clear(self) -> dict[str, Any]:
        return self._post("/insights/clear", {})

    def logprob(self, *, pairs: list[dict[str, str]]) -> dict[str, Any]:
        """Teacher-forced logprob of continuations given prompts.

        pairs: [{"prompt": str, "continuation": str}, ...]
        Returns {"logprobs": [{"index", "logprob", "n_scored"}, ...]} in request order.
        The server decodes prompt+continuation and sums logsoftmax over the
        continuation tokens under the currently applied boundary.
        """
        return self._post("/insights/logprob", {"pairs": pairs})

    def completion(
        self,
        *,
        prompt: str,
        n_predict: int = 32,
        temperature: float = 0.0,
        seed: int = 0,
        n_probs: int = 0,
    ) -> dict[str, Any]:
        return self._post(
            "/completion",
            {
                "prompt": prompt,
                "n_predict": n_predict,
                "temperature": temperature,
                "seed": seed,
                "n_probs": n_probs,
            },
        )
