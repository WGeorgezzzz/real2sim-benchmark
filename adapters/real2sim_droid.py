"""Convert Pro2004-a11/real2sim-droid output into the real2sim-benchmark v1.0 contract.

This adapter never downloads DROID data. Run the external repository first, then pass its
runs/<episode> directory to `convert_run` or `export_droid_benchmark_bundle` (which emits
SHA-256 manifests, binary masks from `label >= 10`, hidden depth/mask/planes, and exact
Polymetis flange FK replay trajectories).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .droid_episode import export_droid_benchmark_bundle, make_task


def convert_run(run_dir: str | Path, out: str | Path) -> dict[str, Any]:
    run = Path(run_dir)
    metrics = run / "compare" / "metrics.json"
    if not metrics.exists():
        raise FileNotFoundError(f"missing {metrics}. Run the external pipeline first.")
    raw = json.loads(metrics.read_text(encoding="utf-8"))
    result = {
        "schema": "real2sim-benchmark/external-adapter/1.0",
        "method": "Pro2004-a11/real2sim-droid",
        "status": "EXTERNAL_ADAPTER_RESULT",
        "source_run": str(run),
        "external_metrics": raw,
        "official_photo_score": "NOT_SCORED",
        "reason": "The external metrics file is preserved. Use export_droid_benchmark_bundle + r2s-score for official held-out v1.0 scoring.",
    }
    Path(out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


__all__ = ["convert_run", "export_droid_benchmark_bundle", "make_task"]
