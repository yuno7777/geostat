"""Run ownership backed by operating-system file locks."""

from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path
from typing import BinaryIO

from geostat import settings


def _lock(file: BinaryIO, *, wait: bool) -> bool:
    if sys.platform == "win32":
        import msvcrt

        file.seek(0)
        try:
            msvcrt.locking(file.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    if sys.platform.startswith("linux"):
        import fcntl

        try:
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            return True
        except BlockingIOError:
            return False
    raise OSError(f"run ownership locks are unsupported on {sys.platform}")


def _unlock(file: BinaryIO) -> None:
    if sys.platform == "win32":
        import msvcrt

        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(file.fileno(), fcntl.LOCK_UN)


def owner_path(root: Path, run_id: str) -> Path:
    return root / ".geostat-owners" / (settings.path_component(run_id, "run ID") + ".lock")


class RunOwnership:
    """An exclusive lock remains held until the run is finished or its process exits."""

    def __init__(self, root: Path, run_id: str) -> None:
        self.path = owner_path(root, run_id)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a+b")
        try:
            if not _lock(self.file, wait=False):
                raise RuntimeError(f"run ownership is already held: {run_id}")
            self.file.seek(0)
            self.file.truncate()
            self.file.write(
                json.dumps(
                    {"run_id": run_id, "host": socket.gethostname(), "pid": os.getpid()}
                ).encode("utf-8")
            )
            self.file.flush()
        except BaseException:
            self.file.close()
            raise

    def close(self) -> None:
        if not self.file.closed:
            try:
                _unlock(self.file)
            finally:
                self.file.close()


def inspect_owner(root: Path, run_id: str) -> dict[str, object]:
    """Report lock state conservatively for local, valid ownership records."""
    try:
        path = owner_path(root, run_id)
        with path.open("rb") as file:
            record = json.load(file)
        if (
            not isinstance(record, dict)
            or record.get("run_id") != run_id
            or not isinstance(record.get("pid"), int)
            or record["pid"] <= 0
            or not isinstance(record.get("host"), str)
        ):
            return {"state": "unknown", "reason": "invalid ownership record"}
        result: dict[str, object] = {"host": record["host"], "pid": record["pid"]}
        if record["host"] != socket.gethostname():
            result.update(state="unknown", reason="owner is on another host")
            return result
        # The write-capable lock handle is needed by Windows byte-range locking.
        with path.open("r+b") as file:
            held = not _lock(file, wait=False)
            if not held:
                _unlock(file)
        result["state"] = "active" if held else "inactive"
        return result
    except (OSError, ValueError, TypeError):
        return {"state": "unknown", "reason": "ownership unavailable"}
