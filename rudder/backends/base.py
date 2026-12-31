"""rudder.backends — the engine contract.

An inference engine becomes rudder-compatible by implementing exactly two
abilities, no more:

  1. STEER — install a residual intervention (one vector, or one jointly-trained
     chain across several layers) into the live decoder and clear it back to
     bit-baseline. The identity property (zero == baseline) is a hard gate.
  2. SCORE — per-token teacher-forced logprob of (prompt, continuation) pairs
     *under the currently installed steering*, tokenized exactly as the model's
     real template tokenizes (parse_special etc.).

Everything above this line — learners, stores, graphs, pools, benches — is
backend-agnostic and only ever calls these two operations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class SteeringBackend(ABC):
    """Minimal steering+scoring contract for a frozen decoder.

    Notes for implementers:
      - Layer numbering is backend-specific; backends normalize to 1-based
        "crystal layer" indices in the range [1, n_layer) and advertise
        `crystal_layer_default` in capabilities().
      - apply_chain() must be all-or-nothing: one installed intervention, or
        the previous one replaced — never a half-applied chain.
      - clear() must restore exact baseline (the identity gate tests this).
    """

    @abstractmethod
    def capabilities(self) -> dict[str, Any]:
        """{n_layer, n_embd, patch_version, supports, crystal_layer_default, ...}"""

    @abstractmethod
    def apply(self, *, vector: np.ndarray, layer: int) -> dict[str, Any]:
        """Install a single residual vector at one layer."""

    @abstractmethod
    def apply_chain(self, flat: np.ndarray, layers: list[int]) -> dict[str, Any]:
        """Install one joint multi-layer chain (flat concatenation of per-layer slices)."""

    @abstractmethod
    def clear(self) -> dict[str, Any]:
        """Uninstall; bit-baseline restored."""

    @abstractmethod
    def logprob(self, *, pairs: list[dict[str, str]]) -> dict[str, Any]:
        """Teacher-forced per-token logprobs for [{prompt, continuation}, ...]."""

    # ---- conveniences built on the contract ----

    def score(self, pairs: list[dict[str, str]]) -> dict[str, Any]:
        """Alias for logprob — the reward channel of the training loop."""
        return self.logprob(pairs=pairs)

    def identity_gate(
        self, *, layers: list[int] | None = None, anchor_pairs: list[dict[str, str]] | None = None
    ) -> bool:
        """Zero-vector == baseline check: score anchors with zero steering/cleared
        and require bit-identical results. The gate every backend must pass."""
        layers = layers or [self.capabilities().get("crystal_layer_default", 24)]
        anchor_pairs = anchor_pairs or [
            {"prompt": "The capital of France is", "continuation": " Paris"},
            {"prompt": "The capital of France is", "continuation": " London"},
        ]
        self.clear()
        base = [round(p["logprob"], 12) for p in self.logprob(pairs=anchor_pairs)["logprobs"]]
        zero = np.zeros(self.capabilities()["n_embd"], dtype=np.float32)
        if len(layers) == 1:
            self.apply(vector=zero, layer=layers[0])
        else:
            self.apply_chain(
                np.zeros(len(layers) * self.capabilities()["n_embd"], dtype=np.float32), layers
            )
        steered = [round(p["logprob"], 12) for p in self.logprob(pairs=anchor_pairs)["logprobs"]]
        self.clear()
        return base == steered

    def isolation_gate(
        self,
        *,
        vector: np.ndarray | None = None,
        layer: int | None = None,
        anchor_pairs: list[dict[str, str]] | None = None,
    ) -> bool:
        """v3 steering-exclusion gate: with a NONZERO vector applied, a steered
        request must differ from baseline; an unsteered request must BLOCK while
        the session is active and equal the bit-identical baseline once the
        session clears. Only meaningful when the backend advertises steering
        support ("steer" in capabilities().supports)."""
        import threading
        import time

        caps = self.capabilities()
        if "steer" not in caps.get("supports", []):
            raise RuntimeError("isolation_gate requires a v3 (steering-supporting) backend")
        layer = layer or caps.get("crystal_layer_default", 24)
        anchor_pairs = anchor_pairs or [
            {"prompt": "The capital of France is", "continuation": " Paris"},
            {"prompt": "The capital of France is", "continuation": " London"},
        ]
        if vector is None:
            rng = np.random.default_rng(7)
            vector = rng.standard_normal(caps["n_embd"]).astype(np.float32)
            vector *= 0.7 / (np.linalg.norm(vector) + 1e-9)

        self.clear()
        base = [round(p["logprob"], 12) for p in self.logprob(pairs=anchor_pairs)["logprobs"]]
        self.apply(vector=np.asarray(vector, dtype=np.float32), layer=layer)
        try:
            steered = [
                round(p["logprob"], 12) for p in self.logprob(pairs=anchor_pairs)["logprobs"]
            ]
            # exclusion proof: an unsteered reader must wait for the session to end
            started = threading.Event()
            out: dict[str, list[float]] = {}

            def unsteered_reader():
                started.set()
                out["v"] = [
                    round(p["logprob"], 12)
                    for p in self.logprob(pairs=anchor_pairs, steer=False)["logprobs"]
                ]

            t = threading.Thread(target=unsteered_reader, daemon=True)
            t.start()
            started.wait(timeout=10)
            time.sleep(2.0)
            blocked = "v" not in out
            self.clear()
            t.join(timeout=60)
        finally:
            self.clear()
        final = [round(p["logprob"], 12) for p in self.logprob(pairs=anchor_pairs)["logprobs"]]
        return steered != base and final == base and blocked and out.get("v") == base
