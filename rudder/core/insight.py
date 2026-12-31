"""rudder.core — the substrate: what an insight IS, how it is stored, shared,
composed, and credited. Deliberately methodology-agnostic: nothing in here
cares whether an insight was produced by SPSA, contrastive search, analytical
direction extraction, distillation, or a completely different system."""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

INSIGHT_KINDS = ("static", "chain", "conditional")  # conditional = experimental


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def config_fingerprint(model_id: str, caps: dict[str, Any], extra: str = "") -> str:
    """Identity of the model *as executed*: model id + the geometry/version facts
    that determine whether a learned direction still means the same thing.

    Insights are pinned to this fingerprint: quant change, engine change, or
    layer-count change all invalidate them until re-validated. (Measured: an
    NCMOE placement change moved the baseline; vectors do NOT transfer across
    configs.)
    """
    facts = {
        "model_id": model_id,
        "n_layer": caps.get("n_layer"),
        "n_embd": caps.get("n_embd"),
        "patch_version": caps.get("patch_version", 0),
        "vendor": caps.get("layout", caps.get("patch", "unknown")),
        "extra": extra,
    }
    blob = json.dumps(facts, sort_keys=True).encode()
    return zlib.crc32(blob).to_bytes(4, "big").hex()


@dataclass
class Insight:
    """One steering artifact: the unit of learning, reuse, and trade.

    kind:
      static      - one vector, one layer            (tensor: (n_embd,))
      chain       - one joint multi-layer chain      (tensor: (k*n_embd,))
      conditional - context -> vector (experimental) (tensor: small model params)

    Provenance (meta.source/meta.method) records who made it and how; the core
    does not care. Utility is earned only from task outcomes recorded against
    this exact (fingerprint, layout) configuration.
    """

    insight_id: str
    kind: str
    model_id: str
    config_hash: str
    layers: list[int]
    tensor_path: str
    coeff: float = 1.0
    tags: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    utility_score: float = 0.0
    use_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    status: str = "active"  # active|candidate|rejected|retired
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)

    def __post_init__(self) -> None:
        if self.kind not in INSIGHT_KINDS:
            raise ValueError(f"kind must be one of {INSIGHT_KINDS}")

    def load_tensor(self) -> np.ndarray:
        return np.load(self.tensor_path).astype(np.float32)

    def apply_via(self, backend) -> dict[str, Any]:
        """Install this insight through any SteeringBackend."""
        t = self.load_tensor() * self.coeff
        if self.kind == "static":
            return backend.apply(vector=t, layer=self.layers[0])
        return backend.apply_chain(t, self.layers)

    def to_record(self) -> dict[str, Any]:
        return asdict(self)
