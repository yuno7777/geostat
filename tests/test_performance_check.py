import runpy
from pathlib import Path

import pytest


def test_performance_comparison_gates_output_before_reporting_warnings():
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_performance.py"
    compare = runpy.run_path(str(script))["compare"]
    common = {"repeats": 1, "polygons": 1, "seconds": 1, "memory_mib": 100, "staging_bytes": 0}
    profile = {
        "runners": {
            "ubuntu-latest": {
                "gdal": "3.10.3",
                "cases": {
                    "export/512/patchy/export": {**common, "valid_pixels": 10},
                    "polygonization/8192/holes/geojson": {**common, "period": 32},
                },
            },
        },
    }
    export_sample = {
        "side": 512,
        "pattern": "patchy",
        "verified": True,
        "polygons": 1,
        "valid_pixels": 10,
        "elapsed_seconds": 1.4,
        "process_peak_mib": 101,
        "stages": {"predict": {"sampled_peak_staging_bytes": 1}},
    }
    polygon_sample = {
        "side": 8192,
        "pattern": "holes",
        "mode": "geojson",
        "polygons": 1,
        "period": 32,
        "elapsed_seconds": 1.0,
        "process_peak_mib": 101,
        "sampled_peak_staging_bytes": 1,
        "verification_seconds": 1.0,
    }
    export = {"platform": "Linux-test", "gdal": "3.10.3", "runs": [export_sample]}
    polygon = {"platform": "Linux-test", "gdal": "3.10.3", "runs": [polygon_sample]}
    assert len(compare(profile, "ubuntu-latest", export, polygon)) == 1
    export_sample["elapsed_seconds"] = 1.1
    assert compare(profile, "ubuntu-latest", export, polygon) == []
    export_sample["valid_pixels"] = 11
    with pytest.raises(ValueError, match="valid_pixels changed"):
        compare(profile, "ubuntu-latest", export, polygon)
    export_sample["valid_pixels"] = 10
    polygon_sample["verification_seconds"] = None
    with pytest.raises(ValueError, match="invalid measurement"):
        compare(profile, "ubuntu-latest", export, polygon)
