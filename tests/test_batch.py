from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import Future
from contextlib import closing

import rasterio
import torch

from geostat import batch, cli, db, settings
from geostat.unet import SmallUNet


def test_batch_cli_resumes_rejects_corruption_and_retries(
    tmp_path, synthetic_raster_pair, monkeypatch
):
    data = tmp_path / "scene store"
    artifacts = tmp_path / "output store"
    raw = data / "raw" / settings.DATASET_NAME / settings.DATASET_VERSION
    (raw / "S1Hand").mkdir(parents=True)
    (raw / "LabelHand").mkdir(parents=True)
    for scene in ("Alpha_1", "Beta_2"):
        shutil.copyfile(synthetic_raster_pair[0], raw / "S1Hand" / f"{scene}_S1Hand.tif")
        shutil.copyfile(synthetic_raster_pair[1], raw / "LabelHand" / f"{scene}_LabelHand.tif")

    checkpoint = tmp_path / "fixed weights.pth"
    channels = (2, 4, 8, 16)
    model = SmallUNet(channels=channels)
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    torch.nn.init.constant_(model.head.bias, 1)
    torch.save({"channels": channels, "state_dict": model.state_dict()}, checkpoint)

    db_path = data / "geostat.sqlite3"
    with closing(db.connect(db_path)) as conn:
        db.init_db(conn)
        db.upsert_study_area(conn, "test", "Test")
        for scene in ("Alpha_1", "Beta_2", "Missing_3"):
            db.upsert_scene(conn, scene, "test")
        with db.begin_run(conn, "train", config={"threshold": 0.5}, console=False) as train:
            db.upsert_model(
                conn,
                "batch-test",
                "unet",
                "{}",
                checkpoint_path=str(checkpoint),
                created_by_run=train.run_id,
            )

    summary = tmp_path / "summary.json"
    env = {
        **os.environ,
        "GEOSTAT_DATA_DIR": str(data),
        "GEOSTAT_ARTIFACTS_DIR": str(artifacts),
        "PYTHONIOENCODING": "utf-8",
    }

    def invoke(*args):
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "geostat.cli",
                "analyze-batch",
                "--run",
                train.run_id,
                "--tile-size",
                "64",
                "--summary",
                str(summary),
                *args,
            ],
            env=env,
            capture_output=True,
            encoding="utf-8",
            timeout=120,
        )
        assert summary.is_file(), process.stdout + process.stderr
        report = json.loads(summary.read_text(encoding="utf-8"))
        with closing(db.connect(db_path)) as conn:
            saved = db.get_run(conn, report["batch_id"])
            assert json.loads(saved["metrics_json"]) == report
            assert saved["kind"] == "analyze_batch"
            assert saved["status"] == ("failed" if report["counts"]["failed"] else "completed")
        return process, {item["scene"]: item for item in report["scenes"]}, report

    first, initial, initial_report = invoke("--all", "--jobs", "2", "--retries", "1")
    assert first.returncode == 1, first.stdout + first.stderr
    assert [item["status"] for item in initial.values()] == ["completed", "completed", "failed"]
    assert initial["Missing_3"]["attempts"] == 2
    report = initial_report["diagnostics"]
    assert report["attempts"] == 4 and report["retries"] == 1
    assert report["failures_by_stage"] == {"inputs": 2}
    assert report["output_bytes"] > 0 and report["tiles_per_second"] > 0
    resources = report["concurrent_resources"]
    assert resources["workers_seen"] == 2
    assert resources["max_workers_sampled"] >= 1
    assert resources["sampled_peak_total_worker_resident_mib"] > 0
    assert resources["staging_samples"] >= 1
    assert not list((artifacts / "runs").glob(".geostat-monitor-*"))
    assert report["stage_timings"]["predict"]["samples"] == 2
    assert (
        report["stage_timings"]["predict"]["p95_seconds"]
        >= report["stage_timings"]["predict"]["p50_seconds"]
    )

    second, reused, reused_report = invoke(
        "--scene", "Beta_2", "--scene", "Alpha_1", "--scene", "Beta_2"
    )
    assert second.returncode == 0, second.stdout + second.stderr
    assert list(reused) == ["Beta_2", "Alpha_1"]
    assert reused_report["diagnostics"]["cache_hit_fraction"] == 1.0
    assert reused_report["diagnostics"]["output_bytes"] == 0
    assert reused_report["diagnostics"]["stage_timings"] == {}
    assert all(
        s["status"] == "reused" and s["run_id"] == initial[k]["run_id"] for k, s in reused.items()
    )

    alpha = raw / "S1Hand" / "Alpha_1_S1Hand.tif"
    with rasterio.open(alpha, "r+") as raster:
        pixel = raster.read(1)
        pixel[-1, -1] = -12.5
        raster.write(pixel, 1)
    alpha_old = initial["Alpha_1"]["run_id"]
    beta_old = initial["Beta_2"]["run_id"]
    corrupted = artifacts / "runs" / beta_old / "flood_Beta_2.geojson"
    original = corrupted.read_bytes()
    corrupted.write_bytes(b"X" + original[1:])
    assert corrupted.stat().st_size == len(original)
    third, updated, updated_report = invoke(
        "--scene", "Alpha_1", "--scene", "Beta_2", "--jobs", "2"
    )
    assert third.returncode == 0, third.stdout + third.stderr
    assert [item["status"] for item in updated.values()] == ["completed", "completed"]
    assert updated["Alpha_1"]["run_id"] != alpha_old
    assert updated["Beta_2"]["run_id"] != beta_old
    with closing(db.connect(db_path)) as conn:
        for scene in ("Alpha_1", "Beta_2"):
            row = db.latest_run_kind(conn, "analyze", scene_id=scene)
            assert row["id"] == updated[scene]["run_id"]
            assert row["model_id"] == "batch-test"
            assert json.loads(row["config_json"])["batch_id"] == updated_report["batch_id"]

    monkeypatch.setattr(settings, "DB_PATH", db_path)
    monkeypatch.setattr(settings, "DATA_DIR", data)
    monkeypatch.setattr(settings, "ARTIFACTS_DIR", artifacts)
    monkeypatch.setattr(
        batch,
        "analyze_batch",
        lambda *args, **kwargs: ([batch.SceneResult("Alpha_1", "pending", 0)], True),
    )
    assert (
        cli.main(
            [
                "analyze-batch",
                "--run",
                train.run_id,
                "--scene",
                "Alpha_1",
                "--summary",
                str(summary),
            ]
        )
        == 130
    )
    cancelled_report = json.loads(summary.read_text(encoding="utf-8"))
    with closing(db.connect(db_path)) as conn:
        cancelled_run = db.get_run(conn, cancelled_report["batch_id"])
        assert cancelled_run["status"] == "cancelled"
        assert json.loads(cancelled_run["metrics_json"]) == cancelled_report


def test_batch_interrupt_drains_active_scenes_and_leaves_rest_pending(monkeypatch, tmp_path):
    submitted = []

    class InlineExecutor:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, scene, *args):
            submitted.append(scene)
            future = Future()
            future.set_result(batch.SceneResult(scene, "completed", 1, "first-run"))
            return future

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(batch, "ProcessPoolExecutor", InlineExecutor)
    monkeypatch.setattr(batch, "wait", interrupt)
    model = batch.BatchModel("model", tmp_path / "weights", "digest", 0.5, 64)
    results, cancelled = batch.analyze_batch(["A_1", "B_2"], model, jobs=1)
    assert cancelled
    assert submitted == ["A_1"]
    assert [r.status for r in results] == ["completed", "pending"]

    report = batch.summarize_batch("interrupted", results, cancelled, 2.0)
    assert report["cancelled"]
    assert report["counts"] == {"completed": 1, "reused": 0, "failed": 0, "pending": 1}
    assert report["diagnostics"]["new_exports_per_second"] == 0.5


def test_batch_monitor_sums_workers_and_only_its_scratch(tmp_path, monkeypatch):
    from geostat import diagnostics

    memory = {123: 32 * diagnostics.MIB, 456: 16 * diagnostics.MIB}
    monkeypatch.setattr(diagnostics, "_memory", memory.get)
    monkeypatch.setattr(diagnostics, "BATCH_SAMPLE_SECONDS", 60.0)
    for prefix, size in (
        (diagnostics.export_scratch_prefix("batch-target") + "one", 11),
        (diagnostics.export_scratch_prefix("batch-target") + "two", 23),
        (diagnostics.export_scratch_prefix("batch-other") + "one", 100),
        (diagnostics.export_scratch_prefix(None) + "one", 100),
    ):
        scratch = tmp_path / prefix
        scratch.mkdir()
        (scratch / "raster.tif").write_bytes(b"x" * size)
    report = {}
    with diagnostics.monitor_batch("batch-target", tmp_path, report) as workers:
        for pid in (123, 456, 999):
            (workers / str(pid)).touch()
    assert not workers.exists()
    assert report["workers_seen"] == 3
    assert report["max_workers_sampled"] == 2
    assert report["sampled_peak_total_worker_resident_mib"] == 48
    assert report["sampled_peak_total_staging_bytes"] == 34
