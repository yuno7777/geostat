from __future__ import annotations

import json
import os
from contextlib import closing

import pytest

from geostat import cli, db, recovery, settings


def test_inventory_reports_old_work_without_mutating_it(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    root = tmp_path / "artifacts" / "runs"
    data.mkdir()
    root.mkdir(parents=True)
    registry = data / "geostat.sqlite3"
    monkeypatch.setattr(settings, "DB_PATH", registry)
    monkeypatch.setattr(settings, "ARTIFACTS_DIR", root.parent)
    with closing(db.connect(registry)) as conn:
        db.init_db(conn)
        with db.begin_run(conn, "analyze", run_id="old-run", console=False) as run:
            run.finish()
        conn.execute(
            "UPDATE runs SET status='started', started_at='2020-01-01T00:00:00Z' WHERE id='old-run'"
        )
        conn.commit()
    old = root / ".geostat-export-old"
    fresh = root / ".geostat-export-fresh"
    product = root / "analyze-2020"
    for directory in (old, fresh, product):
        directory.mkdir()
        (directory / "keep").write_text("data")
    os.utime(old, (1, 1))
    os.utime(product, (1, 1))

    assert cli.main(["recovery", "--older-than-hours", "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert [r["id"] for r in result["runs"]] == ["old-run"]
    assert [r["path"] for r in result["scratch_directories"]] == [str(old)]
    assert all((directory / "keep").exists() for directory in (old, fresh, product))
    with closing(db.connect(registry)) as conn:
        assert db.get_run(conn, "old-run")["status"] == "started"


@pytest.mark.parametrize("hours", [0, -1, float("nan"), float("inf")])
def test_inventory_rejects_invalid_age(tmp_path, hours):
    with closing(db.connect(tmp_path / "data.sqlite3")) as conn:
        db.init_db(conn)
        with pytest.raises(ValueError, match="positive finite"):
            recovery.inventory(conn, tmp_path, hours)


def test_abruptly_terminated_run_appears_in_inventory(tmp_path):
    import subprocess
    import sys

    registry = tmp_path / "registry.sqlite3"
    with closing(db.connect(registry)) as conn:
        db.init_db(conn)
    script = (
        "import os, sys; from pathlib import Path; from geostat import db; "
        "conn = db.connect(Path(sys.argv[1])); "
        "run = db.RunCtx(conn, 'analyze', run_id='crashed-run', console=False); "
        "conn.execute(\"UPDATE runs SET started_at='2020-01-01T00:00:00Z' WHERE id=?\", (run.run_id,)); "
        "conn.commit(); os._exit(7)"
    )
    result = subprocess.run([sys.executable, "-c", script, str(registry)], timeout=30)
    assert result.returncode == 7
    with closing(db.connect(registry)) as conn:
        report = recovery.inventory(conn, tmp_path, 1)
        assert [run["id"] for run in report["runs"]] == ["crashed-run"]
        assert db.get_run(conn, "crashed-run")["status"] == "started"


def test_ownership_tracks_live_and_exited_process(tmp_path, monkeypatch):
    import subprocess
    import sys

    from geostat import ownership

    root = tmp_path / "runs"
    env = dict(os.environ, GEOSTAT_ARTIFACTS_DIR=str(tmp_path / "artifacts"))
    script = (
        "import sys; from pathlib import Path; from geostat.ownership import RunOwnership; "
        "lock=RunOwnership(Path(sys.argv[1]), 'live-run'); print('ready', flush=True); "
        "sys.stdin.readline()"
    )
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", script, str(root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert process.stdout.readline().strip() == "ready"
        assert ownership.inspect_owner(root, "live-run")["state"] == "active"
    finally:
        process.kill()
        process.communicate(timeout=20)
    assert ownership.inspect_owner(root, "live-run")["state"] == "inactive"
    assert ownership.inspect_owner(root, "never-created")["state"] == "unknown"

    other = ownership.owner_path(root, "other").with_suffix(".json")
    other.write_text(
        json.dumps({"run_id": "other", "host": "different-host", "pid": 1}), encoding="utf-8"
    )
    assert ownership.inspect_owner(root, "other")["state"] == "unknown"


def test_inventory_identifies_owned_scratch(tmp_path):
    from geostat import ownership

    root = tmp_path / "runs"
    root.mkdir()
    scratch = root / ".geostat-export-123"
    scratch.mkdir()
    (scratch / ".geostat-owner.json").write_text(json.dumps({"run_id": "run-1"}), encoding="utf-8")
    lock = ownership.RunOwnership(root, "run-1")
    os.utime(scratch, (1, 1))
    try:
        with closing(db.connect(tmp_path / "registry.sqlite3")) as conn:
            db.init_db(conn)
            item = recovery.inventory(conn, root, 1)["scratch_directories"][0]
            # Same-process POSIX locks use separate open descriptions.
            assert item["owner"]["state"] == "active"
            assert item["owner"]["run_id"] == "run-1"
    finally:
        lock.close()
    with closing(db.connect(tmp_path / "registry.sqlite3")) as conn:
        assert (
            recovery.inventory(conn, root, 1)["scratch_directories"][0]["owner"]["state"]
            == "inactive"
        )
