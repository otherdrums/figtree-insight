from __future__ import annotations

import base64
from typing import Any

import numpy as np
import requests

from .base import SteeringBackend


class InsightServerClient(SteeringBackend):
    """llama.cpp reference backend: patched llama-server over HTTP.

    Speaks the versioned rudder protocol (see server/PROTOCOL.md):
    /insights/{capabilities,register,apply,clear,logprob}. This is implement-
    ation #1 of the SteeringBackend contract; other engines plug in beside it.
    """

    def __init__(self, endpoint: str, timeout: int = 300, retries: int = 2):
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        # v3 per-sequence steering: requests made between apply() and clear()
        # carry steer=true (inert on v2 servers, required on v3). clear() resets.
        self._steer_session = False

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None):
        """POST/GET with retries on transient failures (server overload behind a
        shared instance: read timeouts, connection errors, and 5xx responses)."""
        import time

        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                if method == "POST":
                    r = requests.post(f"{self.endpoint}{path}", json=payload, timeout=self.timeout)
                else:
                    r = requests.get(f"{self.endpoint}{path}", timeout=self.timeout)
                r.raise_for_status()
                return r.json()
            except requests.HTTPError as e:
                # 5xx = transient server-side condition (overload, ctx-full) -> retry;
                # 4xx = our request is wrong -> never retry
                if e.response is not None and e.response.status_code >= 500:
                    last = e
                else:
                    raise
            except (requests.ReadTimeout, requests.ConnectionError) as e:
                last = e
            if attempt < self.retries:
                time.sleep(10 * (attempt + 1))
        assert last is not None
        raise last

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", path, payload)

    def _get(self, path: str) -> dict[str, Any]:
        return self._request("GET", path)

    SUPPORTED_PATCH_VERSIONS = {2, 3}

    def capabilities(self) -> dict[str, Any]:
        caps = self._get("/insights/capabilities")
        pv = caps.get("patch_version")
        if pv is None:
            import warnings

            warnings.warn(
                "server does not report patch_version (legacy v1 overlay); "
                "treat as untested against this client",
                stacklevel=2,
            )
        elif pv not in self.SUPPORTED_PATCH_VERSIONS:
            raise RuntimeError(
                f"rudder protocol mismatch: server patch_version={pv}, "
                f"this client supports {sorted(self.SUPPORTED_PATCH_VERSIONS)}"
            )
        return caps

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
        self,
        *,
        insight_id: str | None = None,
        vector: np.ndarray | None = None,
        vectors: list[tuple[int, np.ndarray]] | None = None,
        layer: int | None = None,
    ) -> dict[str, Any]:
        """Apply one boundary (insight_id|vector) or a multi-layer chain (vectors).

        vectors: list of (layer, n_embd float32 vector). The server sums them into
        one flat buffer and installs a single control vector spanning the layers —
        the no-cancellation composition path (joint search, single call).
        """
        payload: dict[str, Any] = {}
        if vectors is not None:
            payload["vectors"] = [
                {
                    "layer": int(l),
                    "vector_b64": base64.b64encode(
                        np.asarray(v, dtype=np.float32).reshape(-1).tobytes()
                    ).decode("ascii"),
                }
                for l, v in vectors
            ]
        elif insight_id is not None:
            payload["insight_id"] = insight_id
            if layer is not None:
                payload["layer"] = layer
        elif vector is not None:
            vec = np.asarray(vector, dtype=np.float32).reshape(-1)
            payload["vector_b64"] = base64.b64encode(vec.tobytes()).decode("ascii")
            payload["layer"] = layer
        else:
            raise ValueError("vectors, insight_id, or vector required")
        result = self._post("/insights/apply", payload)
        self._steer_session = True
        return result

    def clear(self) -> dict[str, Any]:
        try:
            return self._post("/insights/clear", {})
        finally:
            self._steer_session = False

    def apply_chain(self, flat: np.ndarray, layers: list[int]) -> dict[str, Any]:
        """Apply a flat (k*n_embd,) vector as per-layer slices — multi-layer chain."""
        flat = np.asarray(flat, dtype=np.float32).reshape(-1)
        if len(layers) == 1:
            return self.apply(vector=flat, layer=layers[0])
        n = flat.size // len(layers)
        assert flat.size == n * len(layers), "flat size must be len(layers) * n_embd"
        return self.apply(vectors=[(l, flat[i * n : (i + 1) * n]) for i, l in enumerate(layers)])

    def logprob(
        self,
        *,
        pairs: list[dict[str, str]],
        steer: bool | None = None,
    ) -> dict[str, Any]:
        """Teacher-forced logprob of continuations given prompts.

        pairs: [{"prompt": str, "continuation": str}, ...]
        Returns {"logprobs": [{"index", "logprob", "n_scored"}, ...]} in request order.
        The server decodes prompt+continuation and sums logsoftmax over the
        continuation tokens under the currently applied boundary (steered when
        `steer` is true: the default mirrors the apply/clear session; v2 servers
        ignore the flag, v3 servers require it for steering to take effect).
        """
        if steer is None:
            steer = self._steer_session
        return self._post("/insights/logprob", {"pairs": pairs, "steer": steer})

    def completion(
        self,
        *,
        prompt: str,
        n_predict: int = 32,
        temperature: float = 0.0,
        seed: int = 0,
        n_probs: int = 0,
        steer: bool | None = None,
    ) -> dict[str, Any]:
        if steer is None:
            steer = self._steer_session
        return self._post(
            "/completion",
            {
                "prompt": prompt,
                "n_predict": n_predict,
                "temperature": temperature,
                "seed": seed,
                "n_probs": n_probs,
                "steer": steer,
            },
        )
