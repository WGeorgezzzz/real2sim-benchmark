"""Create a benchmark task manifest from a completed DROID episode run.

The adapter keeps the DROID input and the reconstruction output separate. It does not mark a task
scored unless a hidden frame directory and a prediction directory are supplied.
"""
from __future__ import annotations
import json
from pathlib import Path

def make_task(run_root: str | Path, out: str | Path, *, hidden_dir: str | Path | None = None) -> dict:
    run = Path(run_root)
    cameras = run / "ingest" / "cameras.json"
    traj = run / "ingest" / "trajectory.json"
    if not cameras.exists() or not traj.exists():
        raise FileNotFoundError("DROID ingest outputs are required")
    task = {
        "task_id": run.name,
        "visible_dir": str(run / "ingest"),
        "hidden_dir": str(hidden_dir) if hidden_dir else None,
        "tracks": ["photo", "geometry", "replay"],
        "source": {"cameras": str(cameras), "trajectory": str(traj)},
        "photo": {"reference_dir": str(Path(hidden_dir) / "photo") if hidden_dir else None, "prediction_dir": "photo"},
        "geometry": {"reference_mask_dir": str(Path(hidden_dir) / "masks") if hidden_dir else None, "prediction_mask_dir": "geometry/masks"},
        "replay": {"reference_trajectory": str(Path(hidden_dir) / "trajectory.json") if hidden_dir else None, "prediction_trajectory": "replay/trajectory.json", "key": "eef_xyz"},
        "status": "READY_FOR_HIDDEN_REFERENCE" if hidden_dir else "VISIBLE_ONLY_NOT_SCORED",
    }
    Path(out).write_text(json.dumps(task, indent=2, ensure_ascii=False), encoding="utf-8")
    return task
