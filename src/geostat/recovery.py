"""Read-only recovery inventory for potentially interrupted GeoStat work."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from geostat.ownership import claim_inactive, inspect_owner

SCRATCH_PREFIXES = (".geostat-export-", ".geostat-batch-", ".geostat-monitor-")


def inventory(conn: sqlite3.Connection, root: Path, age_hours: float) -> dict[str, Any]:
    """Inventory old started runs and scratch entries without changing them."""
    if not math.isfinite(age_hours) or age_hours <= 0:
        raise ValueError("--older-than-hours must be a positive finite number")
    cutoff = time.time() - age_hours * 3600
    cutoff_iso = datetime.fromtimestamp(cutoff, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    runs = [
        {
            "id": row["id"],
            "kind": row["kind"],
            "started_at": row["started_at"],
            "scene_id": row["scene_id"],
            "owner": inspect_owner(root, row["id"]),
        }
        for row in conn.execute(
            "SELECT id, kind, started_at, scene_id FROM runs "
            "WHERE status = 'started' AND started_at <= ? ORDER BY started_at, id",
            (cutoff_iso,),
        )
    ]
    scratch: list[dict[str, Any]] = []
    if root.is_dir():
        for path in sorted(root.iterdir()):
            if not path.name.startswith(SCRATCH_PREFIXES) or path.is_symlink() or not path.is_dir():
                continue
            try:
                modified = path.stat().st_mtime
            except FileNotFoundError:
                continue
            if modified > cutoff:
                continue
            owner: dict[str, Any] = {"state": "unknown", "reason": "scratch owner missing"}
            try:
                marker = path / ".geostat-owner.json"
                if not marker.is_symlink():
                    payload = json.loads(marker.read_text(encoding="utf-8"))
                    if isinstance(payload, dict) and isinstance(payload.get("run_id"), str):
                        run_id = payload["run_id"]
                        owner = {"run_id": run_id, **inspect_owner(root, run_id)}
            except (OSError, ValueError, TypeError):
                pass
            scratch.append(
                {
                    "path": str(path.absolute()),
                    "modified_at": datetime.fromtimestamp(modified, UTC).isoformat(),
                    "owner": owner,
                }
            )
    return {
        "older_than_hours": age_hours,
        "cutoff": cutoff_iso,
        "runs": runs,
        "scratch_directories": scratch,
    }


def format_inventory(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False)


def mark_interrupted(
    conn: sqlite3.Connection, root: Path, run_id: str, age_hours: float, *, apply: bool = False
) -> dict[str, Any]:
    """Mark one confirmed inactive run failed under its owner lock and a DB transaction."""
    if not math.isfinite(age_hours) or age_hours <= 0:
        raise ValueError("--older-than-hours must be a positive finite number")
    cutoff = datetime.fromtimestamp(time.time() - age_hours * 3600, UTC).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    with claim_inactive(root, run_id):
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, started_at, finished_at FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"run not found: {run_id}")
            if row["status"] != "started" or row["finished_at"] is not None:
                raise ValueError(f"run is not an unfinished started run: {run_id}")
            try:
                started = datetime.strptime(row["started_at"], "%Y-%m-%dT%H:%M:%SZ").replace(
                    tzinfo=UTC
                )
            except (ValueError, TypeError):
                raise ValueError(f"run has an invalid start time: {run_id}") from None
            if started > datetime.strptime(cutoff, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC):
                raise ValueError(f"run is newer than the requested minimum age: {run_id}")
            result = {"run_id": run_id, "action": "mark_failed", "applied": apply}
            if apply:
                from geostat.provenance import utcnow

                now = utcnow()
                conn.execute(
                    "UPDATE runs SET status='failed', finished_at=?, error=? WHERE id=? AND status='started'",
                    (now, "Recovered interrupted run after ownership verification", run_id),
                )
                conn.execute(
                    "INSERT INTO run_events (run_id, ts, level, message) VALUES (?, ?, ?, ?)",
                    (run_id, now, "warn", "Interrupted run marked failed by recovery"),
                )
                conn.commit()
            else:
                conn.rollback()
            return result
        except BaseException:
            conn.rollback()
            raise
