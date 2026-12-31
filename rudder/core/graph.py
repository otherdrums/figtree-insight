"""figtree-style insight graph: chain residual boundaries without cancellation.

The learning loop so far trains ONE boundary per failing task. The bigger
picture: an unseen task rarely maps to a single stored insight - it maps to a
*composition* of them (a tree path through the graph). This module provides:

  - `compose()`: combine several boundary vectors into one, with several
    anti-cancellation policies (naive sum / norm-scaled sum / Gram-Schmidt
    chain). The composed vector is applied through the exact same single-
    vector channel as a trained boundary: h_L += v.
  - `GraphSpec` + `resolve()`: the figtree-style graph - explicit
    `compose_of` edges from composite tasks to constituent tasks and a
    skill-tag retrieval fallback for tasks the graph has never seen.
  - `GraphStore`: a thin layer on InsightStore that registers composed
    boundaries as graph nodes, records `compose_of` edges, and propagates
    outcomes (utility) back along edges to the constituents - so a
    composition that keeps working accrues credit to every insight in it.

Server-side this is deliberately ZERO changes: composition is a client-side
weighted sum, so the verified server binary stays untouched and every
stock-vs-graph comparison remains apples-to-apples.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .store import InsightStore


# --------------------------------------------------------------------------
# composition
# --------------------------------------------------------------------------


def _aseq(v: Any) -> np.ndarray:
    return np.asarray(v, dtype=np.float32).reshape(-1)


def compose(
    vectors: list[np.ndarray],
    weights: list[float] | None = None,
    *,
    mode: str = "sum",
    target_norm: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Combine boundary vectors into one.

    Policies (all sail through the existing single-vector apply endpoint):
      - "sum":  v = sum_i w_i v_i                       (naive chain)
      - "norm": v = sum_i w_i v_i, rescaled so ||v|| equals the mean of the
                constituent norms (keeps the injection inside the magnitude
                regime the individual boundaries were validated at)
      - "gs":   Gram-Schmidt chain: each later vector has the part that lies
                in the span of the earlier ones removed before summing
                (fight geometric cancellation inside the chain)

    Returns (vector, meta) with the policy used (meta is recorded verbatim on
    the composed graph node).
    """
    vecs = [_aseq(v) for v in vectors]
    if not vecs:
        raise ValueError("compose() needs at least one vector")
    dim = vecs[0].size
    for v in vecs:
        if v.size != dim:
            raise ValueError(f"dim mismatch in composition: {dim} vs {v.size}")

    weights = [1.0] * len(vecs) if weights is None else [float(w) for w in weights]
    if len(weights) != len(vecs):
        raise ValueError("weights length must match vectors length")

    norms = [float(np.linalg.norm(v)) for v in vecs]
    meta = {
        "mode": mode,
        "weights": weights,
        "constituent_norms": [round(n, 4) for n in norms],
        "n_constituents": len(vecs),
    }

    if mode == "gs":
        # sequential orthogonal chain: u_i removes projection onto earlier u's
        us: list[np.ndarray] = []
        for v, w in zip(vecs, weights):
            u = v.astype(np.float64).copy()
            for prev in us:
                pn = float(np.dot(prev, prev))
                if pn > 1e-12:
                    u -= prev * (float(np.dot(v, prev)) / pn)
            us.append(u)
        stack: np.ndarray = us[0] * weights[0]
        for u, w in zip(us[1:], weights[1:]):
            stack += u * w
        out = stack.astype(np.float32)
        meta["gs_overlaps"] = [
            round(abs(float(np.dot(vecs[i], vecs[j])) / (norms[i] * norms[j] + 1e-12)), 4)
            for i in range(len(vecs))
            for j in range(i)
        ]
        return out, meta

    out = vecs[0] * weights[0]
    for v, w in zip(vecs[1:], weights[1:]):
        out = out + v * w
    out = out.astype(np.float32)

    if mode == "norm":
        if target_norm is None:
            target_norm = float(np.mean(norms))
        cur = float(np.linalg.norm(out))
        if cur > 1e-12:
            out = out * (target_norm / cur)
        meta["target_norm"] = round(target_norm, 4)
    return out, meta


# --------------------------------------------------------------------------
# the graph
# --------------------------------------------------------------------------


class GraphSpec:
    """Explicit figtree graph: composite task -> constituents (task ids + weights)
    plus a skill->task map used by the retrieval fallback."""

    def __init__(self, path: str | Path | None):
        self.composites: dict[str, list[dict[str, Any]]] = {}
        self.skills: dict[str, list[str]] = {}
        if path is None:
            return
        raw = json.loads(Path(path).read_text())
        self.composites = {
            str(k): [{"task": str(e["task"]), "w": float(e.get("w", 1.0))} for e in v]
            for k, v in raw.get("composites", {}).items()
        }
        self.skills = {str(k): [str(t) for t in v] for k, v in raw.get("skills", {}).items()}

    def direct(self, task_id: str) -> list[dict[str, Any]]:
        return list(self.composites.get(task_id, []))

    def by_skills(self, tags: list[str]) -> list[dict[str, Any]]:
        """Retrieval fallback: union of tasks for each skill tag, tag order = chain order."""
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for tag in tags:
            for tid in self.skills.get(tag, []):
                if tid not in seen:
                    seen.add(tid)
                    out.append({"task": tid, "w": 1.0, "skill": tag})
        return out

    def resolve(self, task_id: str, tags: list[str]) -> list[dict[str, Any]]:
        edges = self.direct(task_id)
        if not edges:
            edges = self.by_skills(tags)
        return edges


class GraphStore:
    """InsightStore wrapper with graph semantics.

    Node kinds: ``boundary`` (single-task trained), ``composite`` (composed).
    Edge ``compose_of``: src = composite node, dst = constituent boundary node,
    weight = composition coefficient. Outcomes on a composite propagate
    utility to every constituent (credit assignment along the tree path).
    """

    def __init__(self, root: str | Path):
        self.store = InsightStore(root)

    def import_boundaries(
        self,
        map_json_or_dict: str | Path | dict[str, str],
        *,
        model_id: str,
        layer: int,
    ) -> dict[str, str]:
        """One store node per trained per-task boundary (idempotent by task)."""
        mapping = (
            json.loads(Path(map_json_or_dict).read_text())
            if isinstance(map_json_or_dict, (str, Path))
            else map_json_or_dict
        )
        ids: dict[str, str] = {}
        for task_id, path in mapping.items():
            rec = self.store.register_insight(
                vector=np.load(path),
                model_id=model_id,
                layer=layer,
                kind="boundary",
                source="import",
                tags=[task_id],
                meta={"task_id": task_id, "path": str(path)},
                insight_id=f"task:{task_id}",
            )
            ids[task_id] = rec.insight_id
        return ids

    def register_composite(
        self,
        *,
        name: str,
        task_id: str,
        vector: np.ndarray,
        model_id: str,
        layer: int,
        constituent_ids: list[str],
        weights: list[float],
        meta: dict[str, Any],
    ) -> str:
        rec = self.store.register_insight(
            vector=vector,
            model_id=model_id,
            layer=layer,
            kind="composite",
            source="compose",
            tags=[task_id, "composite"],
            meta={"task_id": task_id, **meta},
            insight_id=name,
        )
        for cid, w in zip(constituent_ids, weights):
            self.store.add_edge(
                src_id=rec.insight_id,
                dst_id=cid,
                edge_type="compose_of",
                weight=float(w),
                meta={"task_id": task_id},
            )
        return rec.insight_id

    def record_outcome(self, insight_id: str, *, success: bool) -> None:
        """Utility update on the node, then propagate along compose_of edges."""
        self.store.update_utility(insight_id, success=success)
        for e in self.store.edges_for(insight_id, edge_type="compose_of"):
            if e["src_id"] == insight_id:
                self.store.update_utility(e["dst_id"], success=success)

    def constituents(self, insight_id: str) -> list[tuple[str, float]]:
        return [
            (e["dst_id"], float(e["weight"]))
            for e in self.store.edges_for(insight_id, edge_type="compose_of")
            if e["src_id"] == insight_id
        ]
