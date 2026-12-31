from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jid() -> str:
    return uuid.uuid4().hex[:16]


def _json(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, sort_keys=True)


def _jload(v: str | None, default: Any) -> Any:
    if not v:
        return default
    return json.loads(v)


@dataclass
class InsightRecord:
    insight_id: str
    kind: str
    model_id: str
    layer: int
    dim: int
    tensor_path: str
    norm: float | None = None
    source: str = "train"
    status: str = "active"
    tags: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    utility_score: float = 0.0
    use_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    mean_steps_saved: float = 0.0
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)


@dataclass
class TrajectoryRecord:
    trajectory_id: str
    task_id: str
    run_id: str
    mode: str
    model_id: str
    started_at: str
    ended_at: str
    success: bool
    turns_to_solution: int | None
    loops_to_solution: int | None
    model_calls: int
    tokens_in_total: int
    tokens_out_total: int
    wall_ms_total: int
    compile_ok: bool | None = None
    tests_passed: int | None = None
    tests_total: int | None = None
    failure_mode: str | None = None
    insight_ids: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnRecord:
    turn_id: str
    trajectory_id: str
    turn_idx: int
    loop_idx: int
    prompt_ref: str | None = None
    response_text: str | None = None
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    insight_ids: list[str] = field(default_factory=list)
    residual_snapshot_ref: str | None = None
    token_in: int = 0
    token_out: int = 0
    wall_ms: int = 0
    compile_ok: bool | None = None
    tests_passed: int | None = None
    tests_total: int | None = None
    pivotal: bool = False
    success_after_turn: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


class InsightStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "insights.sqlite"
        self.tensors_dir = self.root / "tensors"
        self.tensors_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self) -> None:
        schema = (Path(__file__).parents[1] / "schemas" / "schema.sql").read_text()
        with self._connect() as conn:
            conn.executescript(schema)

    # --- insights ---
    def register_insight(
        self,
        *,
        vector: np.ndarray,
        model_id: str,
        layer: int,
        kind: str = "boundary",
        source: str = "train",
        tags: list[str] | None = None,
        meta: dict[str, Any] | None = None,
        insight_id: str | None = None,
        status: str = "active",
    ) -> InsightRecord:
        insight_id = insight_id or f"ins_{_jid()}"
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        tensor_path = str(self.tensors_dir / f"{insight_id}.npy")
        np.save(tensor_path, vec)
        rec = InsightRecord(
            insight_id=insight_id,
            kind=kind,
            model_id=model_id,
            layer=layer,
            dim=int(vec.shape[0]),
            tensor_path=tensor_path,
            norm=float(np.linalg.norm(vec)),
            source=source,
            status=status,
            tags=tags or [],
            meta=meta or {},
        )
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO insights
                (insight_id, created_at, updated_at, kind, model_id, layer, dim, tensor_path, norm, source, status,
                 tags_json, meta_json, utility_score, use_count, success_count, failure_count, mean_steps_saved)
                VALUES (:insight_id,:created_at,:updated_at,:kind,:model_id,:layer,:dim,:tensor_path,:norm,:source,:status,
                 :tags_json,:meta_json,:utility_score,:use_count,:success_count,:failure_count,:mean_steps_saved)""",
                {
                    **asdict(rec),
                    "tags_json": _json(rec.tags),
                    "meta_json": _json(rec.meta),
                },
            )
        return rec

    def get_insight(self, insight_id: str) -> InsightRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM insights WHERE insight_id=?", (insight_id,)
            ).fetchone()
        if not row:
            return None
        return self._row_to_insight(row)

    def load_vector(self, insight_id: str) -> np.ndarray:
        rec = self.get_insight(insight_id)
        if not rec:
            raise KeyError(insight_id)
        return np.load(rec.tensor_path)

    def list_insights(
        self, *, status: str | None = "active", kind: str | None = None
    ) -> list[InsightRecord]:
        q = "SELECT * FROM insights WHERE 1=1"
        args: list[Any] = []
        if status:
            q += " AND status=?"
            args.append(status)
        if kind:
            q += " AND kind=?"
            args.append(kind)
        q += " ORDER BY utility_score DESC, updated_at DESC"
        with self._connect() as conn:
            rows = conn.execute(q, args).fetchall()
        return [self._row_to_insight(r) for r in rows]

    def update_utility(self, insight_id: str, *, success: bool, steps_saved: float = 0.0) -> None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM insights WHERE insight_id=?", (insight_id,)
            ).fetchone()
            if not row:
                return
            use_count = int(row["use_count"]) + 1
            success_count = int(row["success_count"]) + (1 if success else 0)
            failure_count = int(row["failure_count"]) + (0 if success else 1)
            # incremental mean of steps_saved over uses where provided
            prev = float(row["mean_steps_saved"])
            mean_steps_saved = prev + ((steps_saved - prev) / use_count)
            utility_score = (success_count / max(1, use_count)) + 0.1 * mean_steps_saved
            conn.execute(
                """UPDATE insights SET use_count=?, success_count=?, failure_count=?, mean_steps_saved=?,
                   utility_score=?, updated_at=? WHERE insight_id=?""",
                (
                    use_count,
                    success_count,
                    failure_count,
                    mean_steps_saved,
                    utility_score,
                    _now(),
                    insight_id,
                ),
            )

    def find_near_duplicates(
        self, vector: np.ndarray, *, threshold: float = 0.97, limit: int = 5
    ) -> list[tuple[InsightRecord, float]]:
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        n = np.linalg.norm(vec) + 1e-9
        out: list[tuple[InsightRecord, float]] = []
        for rec in self.list_insights(status=None):
            try:
                other = np.load(rec.tensor_path).reshape(-1)
            except Exception:
                continue
            if other.shape != vec.shape:
                continue
            sim = float(np.dot(vec, other) / (n * (np.linalg.norm(other) + 1e-9)))
            if sim >= threshold:
                out.append((rec, sim))
        out.sort(key=lambda x: x[1], reverse=True)
        return out[:limit]

    # --- trajectories / turns ---
    def save_trajectory(self, traj: TrajectoryRecord, turns: list[TurnRecord]) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO trajectories
                (trajectory_id, task_id, run_id, mode, model_id, started_at, ended_at, success, turns_to_solution,
                 loops_to_solution, model_calls, tokens_in_total, tokens_out_total, wall_ms_total, compile_ok,
                 tests_passed, tests_total, failure_mode, insight_ids_json, meta_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    traj.trajectory_id,
                    traj.task_id,
                    traj.run_id,
                    traj.mode,
                    traj.model_id,
                    traj.started_at,
                    traj.ended_at,
                    int(traj.success),
                    traj.turns_to_solution,
                    traj.loops_to_solution,
                    traj.model_calls,
                    traj.tokens_in_total,
                    traj.tokens_out_total,
                    traj.wall_ms_total,
                    None if traj.compile_ok is None else int(traj.compile_ok),
                    traj.tests_passed,
                    traj.tests_total,
                    traj.failure_mode,
                    _json(traj.insight_ids),
                    _json(traj.meta),
                ),
            )
            for t in turns:
                conn.execute(
                    """INSERT OR REPLACE INTO turns
                    (turn_id, trajectory_id, turn_idx, loop_idx, prompt_ref, response_text, tool_results_json,
                     insight_ids_json, residual_snapshot_ref, token_in, token_out, wall_ms, compile_ok, tests_passed,
                     tests_total, pivotal, success_after_turn, meta_json)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        t.turn_id,
                        t.trajectory_id,
                        t.turn_idx,
                        t.loop_idx,
                        t.prompt_ref,
                        t.response_text,
                        _json(t.tool_results),
                        _json(t.insight_ids),
                        t.residual_snapshot_ref,
                        t.token_in,
                        t.token_out,
                        t.wall_ms,
                        None if t.compile_ok is None else int(t.compile_ok),
                        t.tests_passed,
                        t.tests_total,
                        int(t.pivotal),
                        int(t.success_after_turn),
                        _json(t.meta),
                    ),
                )

    def get_trajectory(
        self, trajectory_id: str
    ) -> tuple[TrajectoryRecord, list[TurnRecord]] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM trajectories WHERE trajectory_id=?", (trajectory_id,)
            ).fetchone()
            if not row:
                return None
            trows = conn.execute(
                "SELECT * FROM turns WHERE trajectory_id=? ORDER BY turn_idx", (trajectory_id,)
            ).fetchall()
        traj = TrajectoryRecord(
            trajectory_id=row["trajectory_id"],
            task_id=row["task_id"],
            run_id=row["run_id"],
            mode=row["mode"],
            model_id=row["model_id"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            success=bool(row["success"]),
            turns_to_solution=row["turns_to_solution"],
            loops_to_solution=row["loops_to_solution"],
            model_calls=row["model_calls"],
            tokens_in_total=row["tokens_in_total"],
            tokens_out_total=row["tokens_out_total"],
            wall_ms_total=row["wall_ms_total"],
            compile_ok=None if row["compile_ok"] is None else bool(row["compile_ok"]),
            tests_passed=row["tests_passed"],
            tests_total=row["tests_total"],
            failure_mode=row["failure_mode"],
            insight_ids=_jload(row["insight_ids_json"], []),
            meta=_jload(row["meta_json"], {}),
        )
        turns = [
            TurnRecord(
                turn_id=r["turn_id"],
                trajectory_id=r["trajectory_id"],
                turn_idx=r["turn_idx"],
                loop_idx=r["loop_idx"],
                prompt_ref=r["prompt_ref"],
                response_text=r["response_text"],
                tool_results=_jload(r["tool_results_json"], []),
                insight_ids=_jload(r["insight_ids_json"], []),
                residual_snapshot_ref=r["residual_snapshot_ref"],
                token_in=r["token_in"],
                token_out=r["token_out"],
                wall_ms=r["wall_ms"],
                compile_ok=None if r["compile_ok"] is None else bool(r["compile_ok"]),
                tests_passed=r["tests_passed"],
                tests_total=r["tests_total"],
                pivotal=bool(r["pivotal"]),
                success_after_turn=bool(r["success_after_turn"]),
                meta=_jload(r["meta_json"], {}),
            )
            for r in trows
        ]
        return traj, turns

    # --- edges ---
    def add_edge(
        self,
        *,
        src_id: str,
        dst_id: str,
        edge_type: str,
        weight: float = 1.0,
        meta: dict[str, Any] | None = None,
    ) -> str:
        edge_id = f"edge_{_jid()}"
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO edges (edge_id, src_id, dst_id, edge_type, weight, meta_json, created_at) VALUES (?,?,?,?,?,?,?)",
                (edge_id, src_id, dst_id, edge_type, weight, _json(meta or {}), _now()),
            )
        return edge_id

    def edges_for(self, node_id: str, *, edge_type: str | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM edges WHERE (src_id=? OR dst_id=?)"
        args: list[Any] = [node_id, node_id]
        if edge_type:
            q += " AND edge_type=?"
            args.append(edge_type)
        with self._connect() as conn:
            rows = conn.execute(q, args).fetchall()
        return [dict(r) for r in rows]

    # --- failures (the pool's negative-knowledge currency) ---
    def add_failure(
        self,
        *,
        task_id: str,
        response_text: str,
        failure_mode: str | None = None,
        source: str = "baseline",
        site_id: str = "local",
        seed: int | None = None,
    ) -> str:
        import zlib

        fid = (
            f"fail_{zlib.crc32((task_id + '|' + response_text).encode()).to_bytes(4, 'big').hex()}"
        )
        with self._connect() as conn:
            conn.execute(
                """INSERT OR IGNORE INTO failures
                (failure_id, task_id, response_text, failure_mode, source, site_id, seed, created_at)
                VALUES (?,?,?,?,?,?,?,?)""",
                (fid, task_id, response_text, failure_mode, source, site_id, seed, _now()),
            )
        return fid

    def failures_for(self, task_id: str, *, limit: int = 0) -> list[dict[str, Any]]:
        q = "SELECT * FROM failures WHERE task_id=? ORDER BY created_at"
        args: list[Any] = [task_id]
        if limit:
            q += " LIMIT ?"
            args.append(limit)
        with self._connect() as conn:
            rows = conn.execute(q, args).fetchall()
        return [dict(r) for r in rows]

    def failure_count(self, task_id: str | None = None) -> int:
        q = (
            "SELECT COUNT(*) FROM failures"
            if task_id is None
            else "SELECT COUNT(*) FROM failures WHERE task_id=?"
        )
        with self._connect() as conn:
            row = conn.execute(q, () if task_id is None else (task_id,)).fetchone()
        return int(row[0])

    # --- metrics ---
    def log_metric(
        self,
        *,
        run_id: str,
        name: str,
        value: float,
        mode: str,
        task_id: str | None = None,
        unit: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO metrics (metric_id, run_id, task_id, mode, name, value, unit, meta_json, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    f"m_{_jid()}",
                    run_id,
                    task_id,
                    mode,
                    name,
                    float(value),
                    unit,
                    _json(meta or {}),
                    _now(),
                ),
            )

    def _row_to_insight(self, row: sqlite3.Row) -> InsightRecord:
        return InsightRecord(
            insight_id=row["insight_id"],
            kind=row["kind"],
            model_id=row["model_id"],
            layer=row["layer"],
            dim=row["dim"],
            tensor_path=row["tensor_path"],
            norm=row["norm"],
            source=row["source"],
            status=row["status"],
            tags=_jload(row["tags_json"], []),
            meta=_jload(row["meta_json"], {}),
            utility_score=row["utility_score"],
            use_count=row["use_count"],
            success_count=row["success_count"],
            failure_count=row["failure_count"],
            mean_steps_saved=row["mean_steps_saved"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
