"""P2P insight pool: share negative knowledge between task harnesses.

Each harness runs against its own inference server and keeps its own InsightStore.
The pool is a set of exchange directories ("mailboxes"); a harness EXPORTS a
bundle after a run and IMPORTS bundles it hasn't seen yet:

    store_a ──export──▶ mailbox_ab ──import──▶ store_b
    store_b ──export──▶ mailbox_ba ──import──▶ store_a

The deliberate ordering of value (from the graph-v2 measurements): failure
records and utility-scored outcomes are the currency that composes across
tasks; boundary vectors are shipped attached to them, not as the unit of trade.
Every record carries provenance (site_id, source, seed) so a site can trust or
discount what it ingests, and imported items keep their status/utility so the
local promotion rule (promote only on out-of-holdout gain) still applies.

Import is idempotent and content-addressed: failure ids are crc32 of
(task|response), insights update only when the incoming updated_at is newer,
edges are de-duplicated by (src, dst, type).
"""

from __future__ import annotations

import json
import shutil
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .store import InsightStore

VERSION = 1


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _bundle_hash(manifest: dict[str, Any]) -> str:
    return zlib.crc32(json.dumps(manifest, sort_keys=True).encode()).to_bytes(4, "big").hex()


def export_bundle(
    store: InsightStore,
    out: str | Path,
    *,
    site_id: str,
    label: str = "",
    include_failures: bool = True,
    include_insights: bool = True,
    include_edges: bool = True,
) -> tuple[Path, str]:
    """Serialize a snapshot of the local store into a bundle directory."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tensors = out / "tensors"
    tensors.mkdir(exist_ok=True)
    manifest: dict[str, Any] = {
        "version": VERSION,
        "site_id": site_id,
        "label": label,
        "created_at": _now(),
        "counts": {},
    }

    if include_insights:
        rows = []
        for rec in store.list_insights(status=None):
            shutil.copy(rec.tensor_path, tensors / f"{rec.insight_id}.npy")
            rows.append(
                {
                    **rec.__dict__,
                    "tensor": f"tensors/{rec.insight_id}.npy",
                    "pool_site": site_id,
                }
            )
        (out / "insights.jsonl").write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n"
        )
        manifest["counts"]["insights"] = len(rows)

    if include_failures:
        with store._connect() as conn:  # noqa: SLF001
            frows = [
                dict(r)
                for r in conn.execute("SELECT * FROM failures ORDER BY created_at").fetchall()
            ]
        (out / "failures.jsonl").write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in frows) + "\n"
        )
        manifest["counts"]["failures"] = len(frows)

    if include_edges:
        with store._connect() as conn:  # noqa: SLF001
            erows = [
                dict(r) for r in conn.execute("SELECT * FROM edges ORDER BY created_at").fetchall()
            ]
        (out / "edges.jsonl").write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in erows) + "\n"
        )
        manifest["counts"]["edges"] = len(erows)

    manifest["hash"] = _bundle_hash(manifest)
    (out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return out, manifest["hash"]


def import_bundle(store: InsightStore, bundle: str | Path) -> dict[str, int]:
    """Merge a bundle into the local store. Idempotent; keeps provenance."""
    bundle = Path(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    site = manifest.get("site_id", "unknown")
    counts = {"insights": 0, "failures_new": 0, "edges": 0}

    if (bundle / "failures.jsonl").exists():
        for line in open(bundle / "failures.jsonl"):
            if not line.strip():
                continue
            row = json.loads(line)
            store.add_failure(
                task_id=row["task_id"],
                response_text=row["response_text"],
                failure_mode=row.get("failure_mode"),
                source="pool",
                site_id=site,
                seed=row.get("seed"),
            )
            counts["failures_new"] += 1  # INSERT OR IGNORE; recount below may differ

    if (bundle / "insights.jsonl").exists():
        skipped = 0
        for line in open(bundle / "insights.jsonl"):
            if not line.strip():
                continue
            row = json.loads(line)
            iid = row["insight_id"]
            local = store.get_insight(iid)
            if local and local.updated_at >= row.get("updated_at", ""):
                skipped += 1
                continue
            vec_path = bundle / row["tensor"]
            if not vec_path.exists():
                skipped += 1
                continue
            meta = {k: v for k, v in json.loads(row.get("meta_json", "{}")).items()}
            meta["pool_site"] = site
            store.register_insight(
                vector=np.load(vec_path),
                model_id=row["model_id"],
                layer=int(row["layer"]),
                kind=row.get("kind", "boundary"),
                source="pool",
                tags=json.loads(row.get("tags_json", "[]")),
                meta=meta,
                insight_id=iid,
                status=row.get("status", "active"),
            )
            counts["insights"] += 1
        counts["insights_skipped"] = skipped

    if (bundle / "edges.jsonl").exists():
        with store._connect() as conn:  # noqa: SLF001
            for line in open(bundle / "edges.jsonl"):
                if not line.strip():
                    continue
                row = json.loads(line)
                conn.execute(
                    "INSERT OR IGNORE INTO edges (edge_id, src_id, dst_id, edge_type, weight, meta_json, created_at) VALUES (?,?,?,?,?,?,?)",
                    (
                        row["edge_id"],
                        row["src_id"],
                        row["dst_id"],
                        row["edge_type"],
                        float(row.get("weight", 1.0)),
                        row.get("meta_json", "{}"),
                        row.get("created_at", _now()),
                    ),
                )
        counts["edges"] += 1  # recount below may differ

    # honest recount of what actually landed
    with store._connect() as conn:  # noqa: SLF001
        counts["failures"] = int(conn.execute("SELECT COUNT(*) FROM failures").fetchone()[0])
        counts["edges"] = int(conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0])
    counts["insights_total"] = len(store.list_insights(status=None))
    counts["bundle_hash"] = manifest.get("hash", "")
    counts["bundle_site"] = site
    return counts


def sync_mailbox(
    local_store: InsightStore,
    mailbox: str | Path,
    *,
    site_id: str,
    push: bool = False,
    pull: bool = True,
) -> dict[str, Any]:
    """Pull unseen bundles from a mailbox dir; optionally push a fresh one back.

    The mailbox is a directory of bundles (one subdir per bundle hash). A local
    registry file `.seen` records which bundle hashes were already imported, so
    re-sync is cheap and idempotent.
    """
    mailbox = Path(mailbox)
    mailbox.mkdir(parents=True, exist_ok=True)
    seen_file = Path(local_store.root) / "pool_seen"
    seen: set[str] = set()
    if seen_file.exists():
        seen = set(seen_file.read_text().split())

    imported, failed = {}, {}
    if pull:
        for d in sorted(mailbox.iterdir()):
            if not (d / "manifest.json").exists():
                continue
            h = json.loads((d / "manifest.json").read_text()).get("hash", d.name)
            if h in seen:
                continue
            try:
                imported[h] = import_bundle(local_store, d)
                seen.add(h)
            except Exception as e:  # keep the mailbox loop alive
                failed[h] = str(e)

    if push:
        bdir = mailbox / f"bundle-{site_id}-{_now().replace(':', '-')}"
        _, h = export_bundle(local_store, bdir, site_id=site_id, label="push")
        seen.add(h)

    seen_file.write_text("\n".join(sorted(seen)) + "\n")
    return {"imported": imported, "failed": failed, "seen_total": len(seen)}


def pool_status(store: InsightStore) -> dict[str, Any]:
    with store._connect() as conn:  # noqa: SLF001
        nf = int(conn.execute("SELECT COUNT(*) FROM failures").fetchone()[0])
        sites = [r[0] for r in conn.execute("SELECT DISTINCT site_id FROM failures").fetchall()]
        tasks = [r[0] for r in conn.execute("SELECT DISTINCT task_id FROM failures").fetchall()]
    return {
        "failures": nf,
        "sites": sites,
        "tasks": tasks,
        "insights": len(store.list_insights(status=None)),
    }
