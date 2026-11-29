"""Run independent GeoStat scene exports with resumable SQLite bookkeeping."""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import signal
import sqlite3
import sys
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, as_completed, wait
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Literal

from geostat import db, integrity, settings
from geostat.provenance import sha256_hex


@dataclass(frozen=True)
class BatchModel:
    model_id: str
    checkpoint: Path
    checksum: str
    threshold: float
    tile_size: int


@dataclass(frozen=True)
class Attempt:
    worker_pid: int
    run_id: str | None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    failure_stage: str | None = None
    output_bytes: int = 0
    valid_pixels: int = 0
    tiles: int = 0


@dataclass(frozen=True)
class SceneResult:
    scene: str
    status: Literal["completed", "reused", "failed", "pending"]
    attempts: int
    run_id: str | None = None
    error: str | None = None
    history: tuple[Attempt, ...] = ()


def _start_worker(worker_directory: Path | None = None) -> None:
    # The parent stops dispatching on Ctrl+C. Active workers finish their current scene.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if worker_directory is not None:
        (worker_directory / str(os.getpid())).touch()
    import torch

    torch.set_num_threads(1)


def _fingerprint(scene: str, model: BatchModel) -> str:
    import rasterio
    import torch

    from geostat.inference import _scene_path

    if sha256_hex(model.checkpoint) != model.checksum:
        raise ValueError("checkpoint changed during the batch")
    files: dict[str, list[tuple[str, str]]] = {}
    for layer in ("S1", "Label"):
        path = _scene_path(scene, layer)
        if layer == "Label" and not path.exists():
            continue
        with rasterio.open(path) as source:
            paths = sorted({Path(item).resolve() for item in source.files} | {path.resolve()})
        files[layer] = [(item.name, sha256_hex(item)) for item in paths]

    package = Path(__file__).resolve().parent
    source_hashes = {path.name: sha256_hex(path) for path in sorted(package.glob("*.py"))}
    inputs = {
        "scene": scene,
        "files": files,
        "model_id": model.model_id,
        "weights": model.checksum,
        "threshold": model.threshold,
        "tile_size": model.tile_size,
        "source": source_hashes,
        "torch": str(torch.__version__),
        "gdal": str(rasterio.__gdal_version__),
    }
    return hashlib.sha256(db.dumps(inputs).encode("utf-8")).hexdigest()


def _reusable(row: sqlite3.Row, fingerprint: str) -> bool:
    try:
        config = json.loads(row["config_json"] or "{}")
        paths = json.loads(row["artifact_paths_json"] or "{}")
    except (ValueError, TypeError):
        return False
    return (
        isinstance(config, dict)
        and config.get("input_fingerprint") == fingerprint
        and integrity.verify_manifest(paths)
    )


def _run_scene(
    scene: str, model: BatchModel, retries: int, resume: bool, batch_id: str | None
) -> SceneResult:
    from geostat.inference import export_scene_flood

    history: list[Attempt] = []
    pid = os.getpid()
    with closing(db.connect()) as conn:
        if db.get_scene(conn, scene) is None:
            return SceneResult(scene, "failed", 0, error=f"scene not registered: {scene}")

        for attempt in range(1, retries + 2):
            run_id = None
            phase = "inputs"
            try:
                fingerprint = _fingerprint(scene, model)
                prior = db.latest_run_kind(conn, "analyze", scene_id=scene)
                if resume and prior is not None and _reusable(prior, fingerprint):
                    return SceneResult(
                        scene, "reused", attempt - 1, str(prior["id"]), history=tuple(history)
                    )

                phase = "export"
                with db.begin_run(
                    conn,
                    "analyze",
                    config={
                        "analyze_scene": scene,
                        "weights": str(model.checkpoint),
                        "threshold": model.threshold,
                        "tile_size": model.tile_size,
                        "input_fingerprint": fingerprint,
                        "attempt": attempt,
                        "batch_id": batch_id,
                    },
                    scene_id=scene,
                    model_id=model.model_id,
                    console=False,
                ) as run:
                    run_id = run.run_id
                    output = export_scene_flood(
                        conn,
                        run,
                        scene,
                        model.checkpoint,
                        tile_size=model.tile_size,
                        threshold=model.threshold,
                        _batch_id=batch_id,
                    )
                    phase = "post_export_validation"
                    if _fingerprint(scene, model) != fingerprint:
                        raise ValueError("scene inputs changed during export")
                    output_bytes = sum(
                        Path(path).stat().st_size for path in run.artifact_paths.values()
                    )
                history.append(
                    Attempt(
                        pid,
                        run_id,
                        output["diagnostics"],
                        output_bytes=output_bytes,
                        valid_pixels=output["n_valid_px"],
                        tiles=output["stats"]["tiles"],
                    )
                )
                return SceneResult(scene, "completed", attempt, run_id, history=tuple(history))
            except Exception as exc:
                row = db.get_run(conn, run_id) if run_id is not None else None
                diagnostics = (
                    json.loads(row["metrics_json"] or "{}").get("diagnostics", {})
                    if row is not None
                    else {}
                )
                history.append(
                    Attempt(pid, run_id, diagnostics, diagnostics.get("failed_stage") or phase)
                )
                if attempt > retries:
                    return SceneResult(
                        scene,
                        "failed",
                        attempt,
                        run_id,
                        str(exc) or type(exc).__name__,
                        tuple(history),
                    )
    raise AssertionError("invalid retry count")


def analyze_batch(
    scenes: list[str],
    model: BatchModel,
    *,
    jobs: int,
    retries: int = 0,
    resume: bool = True,
    batch_id: str | None = None,
    worker_directory: Path | None = None,
) -> tuple[list[SceneResult], bool]:
    """Keep at most jobs scenes in flight and report outcomes in input order."""
    if jobs < 1 or retries < 0:
        raise ValueError("jobs must be positive and retries must be nonnegative")
    selected = list(dict.fromkeys(settings.path_component(scene, "scene") for scene in scenes))
    if not selected:
        raise ValueError("no registered scenes selected")
    remaining = iter(selected)
    results: dict[str, SceneResult] = {}
    active: dict[Future[SceneResult], str] = {}
    cancelled = False

    def record(future: Future[SceneResult]) -> None:
        scene = active[future]
        try:
            result = future.result()
        except Exception as exc:
            result = SceneResult(scene, "failed", 0, error=str(exc) or type(exc).__name__)
        results[scene] = result
        active.pop(future)
        detail = f" ({result.error})" if result.error else ""
        print(f"[{len(results)}/{len(selected)}] {scene}: {result.status}{detail}", file=sys.stderr)

    # Spawn consistently on Windows and Linux, without inheriting open GDAL/SQLite handles.
    with ProcessPoolExecutor(
        max_workers=min(jobs, len(selected)),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_start_worker,
        initargs=(worker_directory,),
    ) as pool:
        try:
            while True:
                while len(active) < jobs:
                    scene = next(remaining, None)
                    if scene is None:
                        break
                    future = pool.submit(_run_scene, scene, model, retries, resume, batch_id)
                    active[future] = scene
                if not active:
                    break
                finished, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    record(future)
        except KeyboardInterrupt:
            cancelled = True
            print("Stopping dispatch and waiting for active scenes.", file=sys.stderr)
            for future in as_completed(active):
                record(future)
    return [results.get(scene, SceneResult(scene, "pending", 0)) for scene in selected], cancelled


def summarize_batch(
    batch_id: str, results: list[SceneResult], cancelled: bool, elapsed_seconds: float
) -> dict[str, Any]:
    counts = {
        state: sum(result.status == state for result in results)
        for state in ("completed", "reused", "failed", "pending")
    }
    stage_times: defaultdict[str, list[float]] = defaultdict(list)
    worker_peaks: dict[str, float] = {}
    failures: Counter[str] = Counter()
    attempts = [attempt for result in results for attempt in result.history]
    staging_bytes: int | None = None
    for attempt in attempts:
        if attempt.failure_stage is not None:
            failures[attempt.failure_stage] += 1
        for name, stage in attempt.diagnostics.get("stages", {}).items():
            stage_times[name].append(stage["elapsed_seconds"])
            memory = stage["sampled_peak_resident_mib"]
            if memory is not None:
                worker = str(attempt.worker_pid)
                worker_peaks[worker] = max(worker_peaks.get(worker, 0.0), memory)
            disk = stage["sampled_peak_staging_bytes"]
            if disk is not None:
                staging_bytes = max(staging_bytes or 0, disk)
    for result in results:
        if result.status == "failed" and not result.history:
            failures["before_attempt"] += 1
    stages: dict[str, Any] = {}
    for name, times in stage_times.items():
        times.sort()
        stages[name] = {
            "samples": len(times),
            "p50_seconds": median(times),
            "p95_seconds": times[math.ceil(0.95 * len(times)) - 1],
        }
    processed = counts["completed"] + counts["reused"] + counts["failed"]
    pixels = sum(a.valid_pixels for a in attempts)
    tiles = sum(a.tiles for a in attempts)
    return {
        "batch_id": batch_id,
        "cancelled": cancelled,
        "counts": counts,
        "scenes": [
            {
                "scene": r.scene,
                "status": r.status,
                "attempts": r.attempts,
                "run_id": r.run_id,
                "error": r.error,
                "attempt_run_ids": [a.run_id for a in r.history if a.run_id is not None],
            }
            for r in results
        ],
        "diagnostics": {
            "elapsed_seconds": elapsed_seconds,
            "attempts": sum(r.attempts for r in results),
            "retries": sum(
                r.attempts if r.status == "reused" else max(0, r.attempts - 1) for r in results
            ),
            "cache_hit_fraction": counts["reused"] / processed if processed else None,
            "failures_by_stage": dict(failures),
            "stage_timings": stages,
            "sampled_peak_resident_mib_by_worker": worker_peaks,
            "sampled_peak_staging_bytes_per_attempt": staging_bytes,
            "output_bytes": sum(a.output_bytes for a in attempts),
            "new_exports_per_second": counts["completed"] / elapsed_seconds
            if elapsed_seconds > 0
            else None,
            "valid_pixels_per_second": pixels / elapsed_seconds if elapsed_seconds > 0 else None,
            "tiles_per_second": tiles / elapsed_seconds if elapsed_seconds > 0 else None,
        },
    }
