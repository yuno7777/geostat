"""Compare verified benchmark reports against a runner-specific baseline."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

# Hosted runners vary. These thresholds initially produce advisory warnings.
LIMITS = {
    "seconds": (1.35, 0.10),
    "memory_mib": (1.20, 16.0),
    "staging_bytes": (1.15, 1024**2),
}


def _nonnegative(value: Any) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid measurement: {value!r}")
    return float(value)


def compare(
    profile: dict[str, Any], runner: str, export: dict[str, Any], polygonization: dict[str, Any]
) -> list[str]:
    expected = profile["runners"][runner]
    workloads: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for family, report in (("export", export), ("polygonization", polygonization)):
        platform = "Windows" if runner.startswith("windows") else "Linux"
        if not report["platform"].startswith(platform):
            raise ValueError(f"{family} report platform does not match {runner}")
        for sample in report["runs"]:
            mode = sample.get("mode", "export")
            key = f"{family}/{sample['side']}/{sample['pattern']}/{mode}"
            workloads[key].append(sample)
    if workloads.keys() != expected["cases"].keys():
        raise ValueError("benchmark workloads do not match the baseline case list")

    # Check semantic equivalence and sample coverage before comparing resources.
    for key, samples in workloads.items():
        case = expected["cases"][key]
        if len(samples) != case["repeats"]:
            raise ValueError(f"{key}: incorrect repeat count")
        for sample in samples:
            for field in ("polygons", "valid_pixels", "period"):
                if field in case and sample.get(field) != case[field]:
                    raise ValueError(f"{key}: {field} changed")
            if key.startswith("export/") and sample.get("verified") is not True:
                raise ValueError(f"{key}: product verification missing")
            if key.endswith("/geojson"):
                _nonnegative(sample.get("verification_seconds"))

    if any(doc["gdal"] != expected["gdal"] for doc in (export, polygonization)):
        raise ValueError(f"{runner}: GDAL version changed; remeasure the baseline")

    warnings: list[str] = []
    for key, samples in workloads.items():
        case = expected["cases"][key]
        staging = []
        for sample in samples:
            if key.startswith("export/"):
                measured = [
                    stage["sampled_peak_staging_bytes"]
                    for stage in sample["stages"].values()
                    if stage.get("sampled_peak_staging_bytes") is not None
                ]
                staging.append(max(map(_nonnegative, measured)))
            else:
                staging.append(_nonnegative(sample["sampled_peak_staging_bytes"]))
        current = {
            "seconds": median(_nonnegative(s["elapsed_seconds"]) for s in samples),
            "memory_mib": max(_nonnegative(s["process_peak_mib"]) for s in samples),
            "staging_bytes": max(staging),
        }
        for metric, value in current.items():
            baseline = _nonnegative(case[metric])
            factor, floor = LIMITS[metric]
            limit = max(baseline * factor, baseline + floor)
            if value > limit:
                warnings.append(
                    f"{key} {metric}: {value:g} exceeds {limit:g} (baseline {baseline:g})"
                )
    return warnings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--polygonization", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="fail on performance warnings")
    args = parser.parse_args()
    try:
        profile, export, polygonization = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in (args.baseline, args.export, args.polygonization)
        ]
        warnings = compare(profile, args.runner, export, polygonization)
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
        print(f"Benchmark verification failed: {exc}")
        return 2
    for warning in warnings:
        print(f"::warning::{warning}")
    print(f"{args.runner}: outputs verified; {len(warnings)} performance warning(s)")
    return int(bool(warnings) and args.strict)


if __name__ == "__main__":
    raise SystemExit(main())
