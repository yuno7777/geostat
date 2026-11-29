"""Sample time and resource use while an export stage runs."""

from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
from typing import Literal, TypedDict

from geostat.process_memory import resident_bytes

SAMPLE_SECONDS = 0.02
MIB = 1024**2


class StageReport(TypedDict):
    status: Literal["completed", "failed"]
    elapsed_seconds: float
    initial_resident_mib: float | None
    sampled_peak_resident_mib: float | None
    sampled_peak_staging_bytes: int | None
    samples: int


def _memory(pid: int | None = None) -> int | None:
    try:
        return resident_bytes(pid)
    except (OSError, ValueError, IndexError, KeyError):
        return None


def _working_bytes(*directories: Path) -> int | None:
    total = 0
    try:
        for directory in directories:
            for path in directory.rglob("*"):
                with suppress(FileNotFoundError):
                    if path.is_file():
                        total += path.stat().st_size
    except OSError:
        return None
    return total


@contextmanager
def measure_stage(report: dict[str, StageReport], name: str, *workdirs: Path) -> Iterator[None]:
    start = perf_counter()
    initial_rss = _memory()
    peak_rss = initial_rss
    peak_disk = _working_bytes(*workdirs)
    samples = 1
    done = Event()

    def sample() -> None:
        nonlocal peak_rss, peak_disk, samples
        memory = _memory()
        disk = _working_bytes(*workdirs)
        if memory is not None:
            peak_rss = max(peak_rss or 0, memory)
        if disk is not None:
            peak_disk = max(peak_disk or 0, disk)
        samples += 1

    def periodically() -> None:
        while not done.wait(SAMPLE_SECONDS):
            sample()

    monitor = Thread(target=periodically, daemon=True)
    monitor.start()
    status: Literal["completed", "failed"] = "failed"
    try:
        yield
        status = "completed"
    finally:
        elapsed = perf_counter() - start
        done.set()
        monitor.join()
        sample()
        report[name] = {
            "status": status,
            "elapsed_seconds": elapsed,
            "initial_resident_mib": None if initial_rss is None else round(initial_rss / MIB, 2),
            "sampled_peak_resident_mib": None if peak_rss is None else round(peak_rss / MIB, 2),
            "sampled_peak_staging_bytes": peak_disk,
            "samples": samples,
        }


def export_scratch_prefix(batch_id: str | None) -> str:
    if batch_id is None:
        return ".geostat-export-"
    from geostat.settings import path_component

    return f".geostat-batch-{path_component(batch_id, 'batch')}-export-"


BATCH_SAMPLE_SECONDS = 0.05


@contextmanager
def monitor_batch(
    batch_id: str, root: Path, report: dict[str, int | float | None]
) -> Iterator[Path]:
    """Measure simultaneous resource use of enrolled workers and batch scratch."""
    prefix = export_scratch_prefix(batch_id)
    peak_memory = peak_disk = None
    max_workers = memory_samples = disk_samples = 0
    seen: set[int] = set()
    done = Event()

    with TemporaryDirectory(prefix=".geostat-monitor-", dir=root) as directory:
        workers = Path(directory)

        def sample() -> None:
            nonlocal peak_memory, peak_disk, max_workers, memory_samples, disk_samples
            pids = {int(path.name) for path in workers.iterdir()}
            seen.update(pids)
            readings = [value for pid in pids if (value := _memory(pid)) is not None]
            if readings:
                peak_memory = max(peak_memory or 0, sum(readings))
                max_workers = max(max_workers, len(readings))
                memory_samples += 1
            disk = _working_bytes(*root.glob(f"{prefix}*"))
            if disk is not None:
                peak_disk = max(peak_disk or 0, disk)
                disk_samples += 1

        def periodically() -> None:
            while not done.wait(BATCH_SAMPLE_SECONDS):
                sample()

        monitor = Thread(target=periodically, daemon=True)
        monitor.start()
        try:
            yield workers
        finally:
            done.set()
            monitor.join()
            sample()
            report.update(
                sample_interval_ms=BATCH_SAMPLE_SECONDS * 1000,
                sampled_peak_total_worker_resident_mib=(
                    round(peak_memory / MIB, 2) if peak_memory is not None else None
                ),
                sampled_peak_total_staging_bytes=peak_disk,
                workers_seen=len(seen),
                max_workers_sampled=max_workers,
                memory_samples=memory_samples,
                staging_samples=disk_samples,
            )
