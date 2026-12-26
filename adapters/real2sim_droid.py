"""Convert Pro2004-a11/real2sim-droid output into the benchmark record format.

This adapter never downloads DROID data. Run the external repository first, then pass its
runs/<episode> directory to convert_run.
"""
from __future__ import annotations
import json
from pathlib import Path

def convert_run(run_dir: str | Path, out: str | Path) -> dict:
    run = Path(run_dir)
    metrics = run / "compare" / "metrics.json"
    if not metrics.exists():
        raise FileNotFoundError(f"missing {metrics}. Run the external pipeline first.")
    raw = json.loads(metrics.read_text(encoding="utf-8"))
    result = {
        "schema": "real2sim-benchmark/external-adapter/0.1",
        "method": "Pro2004-a11/real2sim-droid",
        "status": "EXTERNAL_ADAPTER_RESULT",
        "source_run": str(run),
        "external_metrics": raw,
        "official_photo_score": "NOT_SCORED",
        "reason": "The external metrics file is preserved. Official photo scoring still requires the benchmark task manifest and hidden reference frames.",
    }
    Path(out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
