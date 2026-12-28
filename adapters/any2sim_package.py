"""Adapter converting Any2Sim evaluation outputs / SceneProgram packages to real2sim-benchmark v1.0 format.

Strictly separates visible input views (`is_heldout=False`) from sealed held-out views
(`is_heldout=True`). Never silently falls back to `visible/photo` or disables `require_heldout`:
visible-only exports are allowed ONLY when `allow_visible_only_diagnostic=True` is explicitly
passed and `held_count == 0`, in which case `threshold_profile="diagnostic_only"` and
`split_mode="visible_only_diagnostic"` are stamped into `task.json`.

Because Any2Sim scene packages are 100% embodiment-free, `replay` and `policy` tracks are
explicitly left `NOT_SCORED` while recording `rp_simkit` 6-probe results and settle failure buckets.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _resolve_cam_path(raw_path: str | None, pkg_dir: Path) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_file():
        return p
    if not p.is_absolute():
        cand = pkg_dir / p
        if cand.is_file():
            return cand
    return None


def _extract_support_plane(scene_prog: dict[str, Any]) -> dict[str, Any] | None:
    z_val = scene_prog.get("support_plane_z_m")
    if z_val is None:
        surfaces = scene_prog.get("support_surfaces") or []
        if isinstance(surfaces, list) and surfaces and isinstance(surfaces[0], dict):
            z_val = surfaces[0].get("height_m")
    if z_val is None:
        return None
    normal = scene_prog.get("support_normal_world")
    if not isinstance(normal, (list, tuple)) or len(normal) != 3:
        normal = [0.0, 0.0, 1.0]
    return {
        "support_z_m": float(z_val),
        "normal": [float(normal[0]), float(normal[1]), float(normal[2])],
        "source": "scene_program.json",
    }


def _extract_failure_buckets(eval_doc: dict[str, Any], pkg_dir: Path) -> dict[str, Any] | None:
    buckets: dict[str, Any] = {}
    for k in ("max_settle_shift_mm", "max_settle_tilt_deg", "probe_summary"):
        if eval_doc.get(k) is not None:
            buckets[k] = eval_doc[k]

    probe_path = pkg_dir.parent / "probe_report.json"
    if probe_path.is_file():
        try:
            pr = json.loads(probe_path.read_text(encoding="utf-8"))
            probes = pr.get("probes") or {}
            settle = probes.get("gravity_settle_3s") or {}
            if "max_settle_shift_mm" not in buckets and settle.get("max_drift_mm") is not None:
                buckets["max_settle_shift_mm"] = float(settle["max_drift_mm"])
            if "max_settle_tilt_deg" not in buckets and settle.get("max_tilt_deg") is not None:
                buckets["max_settle_tilt_deg"] = float(settle["max_tilt_deg"])
            if "probe_summary" not in buckets and isinstance(probes, dict) and probes:
                buckets["probe_summary"] = {k: v.get("ok") for k, v in probes.items() if isinstance(v, dict)}
        except Exception:
            pass

    return buckets if buckets else None


def export_any2sim_eval_to_benchmark(
    eval_json_or_pkg_dir: str | Path,
    task_out_dir: str | Path,
    pred_out_dir: str | Path,
    *,
    method_name: str = "Any2Sim-v2.0",
    require_heldout: bool | None = None,
    allow_visible_only_diagnostic: bool = False,
    threshold_profile: str = "embodiment_free",
) -> dict[str, Any]:
    """Export an Any2Sim `*_eval.json` report or `package/` directory into a `r2s-score` v1.0 bundle."""
    src = Path(eval_json_or_pkg_dir).resolve()
    t_dir = Path(task_out_dir).resolve()
    p_dir = Path(pred_out_dir).resolve()
    t_dir.mkdir(parents=True, exist_ok=True)
    p_dir.mkdir(parents=True, exist_ok=True)

    eval_doc: dict[str, Any] = {}
    if src.is_file():
        eval_doc = json.loads(src.read_text(encoding="utf-8"))
        cand_pkg = Path(eval_doc["pkg_dir"]).resolve() if eval_doc.get("pkg_dir") else None
        if cand_pkg is not None and (cand_pkg / "scene_program.json").is_file():
            pkg_dir = cand_pkg
        else:
            pkg_dir = src.parent / "package"
    else:
        pkg_dir = src
        for cand_name in ("droid_any2sim_eval.json", "eval.json", "probe_report.json"):
            cp = pkg_dir.parent / cand_name
            if cp.is_file():
                eval_doc = json.loads(cp.read_text(encoding="utf-8"))
                break

    sp_path = pkg_dir / "scene_program.json"
    if not sp_path.is_file():
        raise FileNotFoundError(f"Missing scene_program.json in {pkg_dir}")
    scene_prog = json.loads(sp_path.read_text(encoding="utf-8"))
    scene_id = str(scene_prog.get("scene_id") or eval_doc.get("scene_id") or pkg_dir.parent.name)
    eval_cams_sp = pkg_dir / "scene_program_with_eval_cams.json"
    if eval_cams_sp.is_file():
        cameras = json.loads(eval_cams_sp.read_text(encoding="utf-8")).get("cameras", [])
    else:
        cameras = scene_prog.get("cameras", [])

    # Index same-camera comparison records by frame_id
    comp_by_fid: dict[str, dict[str, Any]] = {}
    for c in eval_doc.get("same_camera_comparisons") or []:
        if c.get("frame_id"):
            comp_by_fid[str(c["frame_id"])] = c

    vis_photo_dir = t_dir / "visible" / "photo"
    hid_photo_dir = t_dir / "hidden" / "photo"
    hid_mask_dir = t_dir / "hidden" / "masks"
    hid_depth_dir = t_dir / "hidden" / "depth"
    pred_photo_dir = p_dir / "photo"
    pred_geom_dir = p_dir / "geometry"
    pred_mask_dir = pred_geom_dir / "masks"
    pred_depth_dir = pred_geom_dir / "depth"
    pred_replay_dir = p_dir / "replay"

    for d in (
        vis_photo_dir,
        hid_photo_dir,
        hid_mask_dir,
        hid_depth_dir,
        pred_photo_dir,
        pred_mask_dir,
        pred_depth_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    pred_files: list[dict[str, Any]] = []

    def _track(path: Path) -> None:
        pred_files.append(
            {
                "path": path.relative_to(p_dir).as_posix(),
                "sha256": _sha256_file(path),
                "size_bytes": int(path.stat().st_size),
            }
        )

    vis_count = 0
    held_count = 0
    depth_count = 0
    pred_mask_count = 0
    pred_depth_count = 0
    renders_dir = pkg_dir.parent / "renders"

    for cam in cameras:
        fid = str(cam.get("frame_id", ""))
        if not fid:
            continue
        is_heldout = bool(cam.get("is_heldout", False))
        img_p = _resolve_cam_path(cam.get("image_path"), pkg_dir)
        ext = img_p.suffix.lower() if img_p is not None else ".png"
        if img_p is not None:
            if is_heldout:
                _copy_if_exists(img_p, hid_photo_dir / f"{fid}{ext}")
                held_count += 1
            else:
                _copy_if_exists(img_p, vis_photo_dir / f"{fid}{ext}")
                vis_count += 1

        if is_heldout:
            d_p = _resolve_cam_path(cam.get("depth_path"), pkg_dir)
            if d_p is not None:
                _copy_if_exists(d_p, hid_depth_dir / f"{fid}{d_p.suffix.lower()}")
                depth_count += 1

        comp = comp_by_fid.get(fid)
        sim_src: Path | None = None
        pm_src: Path | None = None
        pd_src: Path | None = None
        if comp:
            sim_raw = comp.get("sim_png_path")
            if sim_raw and Path(sim_raw).is_file():
                sim_src = Path(sim_raw)
            pm_raw = comp.get("pred_mask_png_path")
            if pm_raw and Path(pm_raw).is_file():
                pm_src = Path(pm_raw)
            pd_raw = comp.get("pred_depth_path")
            if pd_raw and Path(pd_raw).is_file():
                pd_src = Path(pd_raw)

        if sim_src is None:
            cand_sim = renders_dir / f"same_cam_sim_{fid}.png"
            if cand_sim.is_file():
                sim_src = cand_sim
        if pm_src is None:
            cand_pm = renders_dir / f"same_cam_mask_{fid}.png"
            if cand_pm.is_file():
                pm_src = cand_pm
        if pd_src is None:
            cand_pd = renders_dir / f"same_cam_depth_{fid}.npy"
            if cand_pd.is_file():
                pd_src = cand_pd

        if sim_src is not None:
            dst_sim = pred_photo_dir / f"{fid}.png"
            _copy_if_exists(sim_src, dst_sim)
            _track(dst_sim)
        if pm_src is not None:
            dst_pm = pred_mask_dir / f"{fid}.png"
            _copy_if_exists(pm_src, dst_pm)
            _track(dst_pm)
            pred_mask_count += 1
        if pd_src is not None:
            dst_pd = pred_depth_dir / f"{fid}{pd_src.suffix.lower()}"
            _copy_if_exists(pd_src, dst_pd)
            _track(dst_pd)
            pred_depth_count += 1

    # Export predicted support plane if present in scene_program.json
    planes_doc = _extract_support_plane(scene_prog)
    has_pred_planes = False
    if planes_doc is not None:
        pred_geom_dir.mkdir(parents=True, exist_ok=True)
        planes_p = pred_geom_dir / "planes.json"
        planes_p.write_text(json.dumps(planes_doc, indent=2) + "\n", encoding="utf-8")
        _track(planes_p)
        has_pred_planes = True

    # Export failure buckets / settle diagnostics into replay/trajectory.json when present
    failure_buckets = _extract_failure_buckets(eval_doc, pkg_dir)
    has_replay_buckets = False
    if failure_buckets is not None:
        pred_replay_dir.mkdir(parents=True, exist_ok=True)
        traj_doc: dict[str, Any] = {
            "eef_xyz": [],
            "embodiment_free": True,
            **failure_buckets,
        }
        traj_p = pred_replay_dir / "trajectory.json"
        traj_p.write_text(json.dumps(traj_doc, indent=2) + "\n", encoding="utf-8")
        _track(traj_p)
        has_replay_buckets = True

    # Copy scene_program.json digest reference for provenance
    if sp_path.is_file():
        dst_sp = p_dir / "scene_program.json"
        _copy_if_exists(sp_path, dst_sp)
        _track(dst_sp)

    # Strict held-out enforcement: never silently fall back to visible/photo
    visible_only_diag = bool(allow_visible_only_diagnostic and held_count == 0)
    if visible_only_diag:
        use_require_heldout = False
        photo_ref_dir = "visible/photo"
        eff_profile = "diagnostic_only"
        split_mode = "visible_only_diagnostic"
    else:
        use_require_heldout = True if require_heldout is None else bool(require_heldout)
        photo_ref_dir = "hidden/photo"
        eff_profile = threshold_profile
        split_mode = "heldout" if held_count > 0 else "heldout_missing"

    task_doc: dict[str, Any] = {
        "schema": "real2sim-benchmark/task/1.0",
        "task_id": scene_id,
        "visible_dir": "visible",
        "hidden_dir": "hidden",
        "require_heldout": use_require_heldout,
        "require_manifest": True,
        "threshold_profile": eff_profile,
        "split_mode": split_mode,
        "tracks": ["photo", "geometry"],
        "photo": {
            "reference_dir": photo_ref_dir,
            "prediction_dir": "photo",
            "visible_reference_dir": "visible/photo",
            "visible_prediction_dir": "photo",
        },
        "geometry": {
            "reference_mask_dir": "hidden/masks",
            "prediction_mask_dir": "geometry/masks",
            "reference_depth_dir": "hidden/depth",
            "prediction_depth_dir": "geometry/depth",
            "prediction_planes": "geometry/planes.json",
            "depth_scale_m": float(cameras[0].get("depth_scale_m", 0.001)) if cameras else 0.001,
            "prediction_depth_scale_m": 1.0,
        },
        "replay_status_note": "embodiment_free_scene_package",
        "probe_summary": eval_doc.get("probe_summary") or {},
        "counts": {
            "visible_frames": vis_count,
            "heldout_frames": held_count,
            "heldout_depth_frames": depth_count,
            "pred_mask_frames": pred_mask_count,
            "pred_depth_frames": pred_depth_count,
            "has_pred_planes": has_pred_planes,
            "has_replay_buckets": has_replay_buckets,
        },
    }
    task_json_p = t_dir / "task.json"
    task_json_p.write_text(json.dumps(task_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    pred_meta: dict[str, Any] = {
        "schema": "real2sim-benchmark/prediction/1.0",
        "task_id": scene_id,
        "method": method_name,
        "source_pkg_dir": str(pkg_dir),
        "embodiment_free": True,
        "split_mode": split_mode,
        "replay_note": "embodiment_free_scene_package (replay and policy tracks NOT_SCORED)",
        "probe_summary": eval_doc.get("probe_summary") or {},
        "failure_buckets": failure_buckets or {},
        "acceptance_gate": eval_doc.get("acceptance_gate") or {},
        "files": pred_files,
    }
    pred_json_p = p_dir / "prediction.json"
    pred_json_p.write_text(json.dumps(pred_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "task_json": str(task_json_p),
        "prediction_dir": str(p_dir),
        "counts": task_doc["counts"],
        "split_mode": split_mode,
        "threshold_profile": eff_profile,
        "file_count": len(pred_files),
    }
