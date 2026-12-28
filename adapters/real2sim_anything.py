"""Adapter converting `ucwxb/Real2Sim-Anything` demo runs into real2sim-benchmark v1.0 format.

Reads `delivery/` (source camera videos + calibration/recorded controls), `replay/` (rendered
camera videos + `robot_trajectory.npz`), and `grade/eval_record.json`, splits frames strictly
with `heldout_stride` into disjoint `visible/` and `hidden/` directories, and writes SHA-256
manifests for `r2s-score`.

By default, rendered frames are written at their native resolution (`allow_resize=False`) so
`scorer.py` honestly reports any `shape_mismatches` instead of masking resolution drift.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_video_frames(video_path: Path, max_frames: int = 300) -> list:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    frames = []
    try:
        while len(frames) < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
    finally:
        cap.release()
    return frames


def export_real2sim_anything_to_benchmark(
    run_dir: str | Path,
    task_out_dir: str | Path,
    pred_out_dir: str | Path,
    *,
    heldout_stride: int = 5,
    method_name: str = "ucwxb/Real2Sim-Anything",
    allow_resize: bool = False,
    threshold_profile: str = "gold_v1",
) -> dict[str, Any]:
    """Export a completed `Real2Sim-Anything` run directory into a `r2s-score` v1.0 bundle."""
    import cv2
    import numpy as np

    rdir = Path(run_dir).resolve()
    t_dir = Path(task_out_dir).resolve()
    p_dir = Path(pred_out_dir).resolve()
    delivery = rdir / "delivery"
    replay = rdir / "replay"
    grade_p = rdir / "grade" / "eval_record.json"
    if not delivery.is_dir():
        raise FileNotFoundError(f"Missing delivery/ under {rdir}")

    vis_photo_dir = t_dir / "visible" / "photo"
    hid_photo_dir = t_dir / "hidden" / "photo"
    hid_replay_dir = t_dir / "hidden" / "replay"
    pred_photo_dir = p_dir / "photo"
    pred_replay_dir = p_dir / "replay"
    for d in (vis_photo_dir, hid_photo_dir, hid_replay_dir, pred_photo_dir, pred_replay_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Locate source videos in delivery/ and rendered videos in replay/
    src_videos: dict[str, Path] = {}
    for vp in sorted(delivery.rglob("*.mp4")):
        if vp.stem not in src_videos and "solution" not in vp.parts:
            src_videos[vp.stem] = vp
    for vp in sorted((delivery / "solution").rglob("*.mp4")) if (delivery / "solution").is_dir() else []:
        if vp.stem not in src_videos:
            src_videos[vp.stem] = vp

    rep_videos: dict[str, Path] = {}
    if replay.is_dir():
        for vp in sorted(replay.glob("*.mp4")):
            rep_videos[vp.stem] = vp

    stride = max(2, int(heldout_stride))
    vis_count = 0
    held_count = 0
    resized_frames_count = 0
    native_shape_mismatches = 0
    pred_files: list[dict[str, Any]] = []

    def _track(path: Path) -> None:
        pred_files.append(
            {
                "path": path.relative_to(p_dir).as_posix(),
                "sha256": _sha256_file(path),
                "size_bytes": int(path.stat().st_size),
            }
        )

    matched_cams = sorted(set(src_videos) & set(rep_videos))
    for cam in matched_cams:
        s_frames = _extract_video_frames(src_videos[cam])
        r_frames = _extract_video_frames(rep_videos[cam])
        n = min(len(s_frames), len(r_frames))
        for i in range(n):
            tag = f"{cam}_{i:04d}.png"
            sf, rf = s_frames[i], r_frames[i]
            if rf.shape[:2] != sf.shape[:2]:
                if allow_resize:
                    rf = cv2.resize(rf, (sf.shape[1], sf.shape[0]), interpolation=cv2.INTER_LINEAR)
                    resized_frames_count += 1
                else:
                    native_shape_mismatches += 1
            if (i % stride) == 0:
                cv2.imwrite(str(hid_photo_dir / tag), sf)
                held_count += 1
            else:
                cv2.imwrite(str(vis_photo_dir / tag), sf)
                vis_count += 1
            pred_img_p = pred_photo_dir / tag
            cv2.imwrite(str(pred_img_p), rf)
            _track(pred_img_p)

    # Extract trajectory if `robot_trajectory.npz` exists
    grade_doc = json.loads(grade_p.read_text(encoding="utf-8")) if grade_p.is_file() else {}
    tracks = ["photo"]
    npz_p = replay / "robot_trajectory.npz"
    if npz_p.is_file():
        data = np.load(npz_p, allow_pickle=True)
        pred_traj: dict[str, Any] = {}
        for k in ("eef_xyz", "ee_pos", "object_poses"):
            if k in data:
                arr = data[k]
                if k == "object_poses" and arr.ndim == 3 and arr.shape[2] >= 3:
                    pred_traj["object_xyz"] = arr[:, 0, :3].astype(float).tolist()
                elif arr.ndim == 2 and arr.shape[1] >= 3:
                    pred_traj["eef_xyz"] = arr[:, :3].astype(float).tolist()
        if "eef_xyz" in pred_traj:
            pt_p = pred_replay_dir / "trajectory.json"
            pt_p.write_text(json.dumps(pred_traj, indent=2) + "\n", encoding="utf-8")
            _track(pt_p)

    task_id = f"real2sim-anything-{rdir.name}"
    task_doc: dict[str, Any] = {
        "schema": "real2sim-benchmark/task/1.0",
        "task_id": task_id,
        "visible_dir": "visible",
        "hidden_dir": "hidden",
        "require_heldout": True,
        "require_manifest": True,
        "threshold_profile": threshold_profile,
        "heldout_stride": stride,
        "tracks": tracks,
        "photo": {
            "reference_dir": "hidden/photo",
            "prediction_dir": "photo",
            "visible_reference_dir": "visible/photo",
            "visible_prediction_dir": "photo",
        },
        "counts": {
            "matched_cameras": matched_cams,
            "source_cameras": sorted(src_videos.keys()),
            "replay_cameras": sorted(rep_videos.keys()),
            "visible_frames": vis_count,
            "heldout_frames": held_count,
            "native_shape_mismatches": native_shape_mismatches,
        },
    }
    task_json_p = t_dir / "task.json"
    task_json_p.write_text(json.dumps(task_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    pred_meta: dict[str, Any] = {
        "schema": "real2sim-benchmark/prediction/1.0",
        "task_id": task_id,
        "method": method_name,
        "source_run": str(rdir),
        "allow_resize": bool(allow_resize),
        "resized_frames_count": resized_frames_count,
        "native_shape_mismatches": native_shape_mismatches,
        "grade_eval_record": grade_doc,
        "files": pred_files,
    }
    pred_json_p = p_dir / "prediction.json"
    pred_json_p.write_text(json.dumps(pred_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "task_json": str(task_json_p),
        "prediction_dir": str(p_dir),
        "counts": task_doc["counts"],
        "resized_frames_count": resized_frames_count,
        "file_count": len(pred_files),
    }
