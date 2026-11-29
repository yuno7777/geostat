"""Run ownership backed by operating-system file locks."""

from __future__ import annotations

import json
import os
import socket
import sys
from collections.abc import Iterator
from contextlib import contextmanager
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
            metadata = self.path.with_suffix(".json")
            from geostat.geoio import save_json

            save_json(
                metadata, {"run_id": run_id, "host": socket.gethostname(), "pid": os.getpid()}
            )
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
        if path.is_symlink() or path.with_suffix(".json").is_symlink() or path.parent.is_symlink():
            return {"state": "unknown", "reason": "ownership records cannot be symbolic links"}
        with path.with_suffix(".json").open("rb") as file:
            record = json.load(file)
        if (
            not isinstance(record, dict)
            or record.get("run_id") != run_id
            or type(record.get("pid")) is not int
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


@contextmanager
def claim_inactive(root: Path, run_id: str) -> Iterator[None]:
    """Hold an existing, local ownership lock throughout a recovery transaction."""
    path = owner_path(root, run_id)
    metadata = path.with_suffix(".json")
    if path.is_symlink() or metadata.is_symlink() or path.parent.is_symlink():
        raise ValueError("ownership records cannot be symbolic links")
    try:
        file = path.open("r+b")
    except OSError as exc:
        raise ValueError(f"ownership lock unavailable for {run_id}") from exc
    with file:
        if not _lock(file, wait=False):
            raise ValueError(f"run owner is active or cannot be verified: {run_id}")
        try:
            with metadata.open("rb") as stream:
                record = json.load(stream)
            if (
                not isinstance(record, dict)
                or record.get("run_id") != run_id
                or record.get("host") != socket.gethostname()
                or type(record.get("pid")) is not int
                or record["pid"] <= 0
            ):
                raise ValueError(f"run ownership cannot be verified locally: {run_id}")
            yield
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"run ownership cannot be verified: {run_id}") from exc
        finally:
            _unlock(file)
