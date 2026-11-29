"""Read-only recovery inventory for potentially interrupted GeoStat work."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from geostat.ownership import inspect_owner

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
