from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from .integrity import (
    check_split_leakage,
    sha256_file,
    validate_prediction_schema,
    validate_task_schema,
    verify_prediction_manifest,
)
from .metrics import (
    aggregate,
    chamfer_and_fscore,
    contact_metrics,
    depth_metrics,
    load_point_cloud,
    lpips_score,
    mask_iou,
    masked_psnr,
    masked_ssim,
    plane_error,
    policy_metrics,
    pose_errors,
    psnr,
    read_depth_m,
    read_image,
    read_mask,
    reprojection_error_px,
    ssim,
    temporal_consistency_error,
)
from .physics_probe import run_mujoco_scene_probe
from .profiles import resolve_thresholds

IMAGE_EXTS = (".png", ".jpg", ".jpeg")
DEPTH_EXTS = (".npy", ".npz", ".png")
POINT_EXTS = (".npy", ".npz", ".ply", ".obj", ".stl")
_CAM_STEP_RE = re.compile(r"^(.*?)_(\d+)$")

__all__ = [
    "load_json",
    "sha256_file",
    "verify_prediction_files",
    "score_photo",
    "score_geometry",
    "score_replay",
    "score_policy",
    "score_task",
]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_prediction_files(prediction_dir: Path, pred_meta: dict[str, Any]) -> dict[str, Any]:
    return verify_prediction_manifest(prediction_dir, pred_meta, require_manifest=False)


def _resolve_rel_or_abs(base_dir: Path, raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    return p if p.is_absolute() else (base_dir / p)


def _record_pred_file(prediction_dir: Path, file_path: Path | None, scored_relpaths: set[str] | None) -> None:
    if file_path is None or scored_relpaths is None:
        return
    try:
        rel = file_path.resolve().relative_to(prediction_dir.resolve()).as_posix()
        scored_relpaths.add(rel)
    except ValueError:
        return


def _list_images(folder: Path | None) -> list[Path]:
    if folder is None or not folder.is_dir():
        return []
    out: list[Path] = []
    for ext in IMAGE_EXTS:
        out.extend(sorted(folder.glob(f"*{ext}")))
    return sorted(out, key=lambda p: p.name)


def _find_matching_file(folder: Path | None, stem_or_name: Path, exts: tuple[str, ...]) -> Path | None:
    if folder is None or not folder.is_dir():
        return None
    exact = folder / stem_or_name.name
    if exact.is_file():
        return exact
    for ext in exts:
        cand = folder / f"{stem_or_name.stem}{ext}"
        if cand.is_file():
            return cand
    return None


def _list_depths(folder: Path | None) -> list[Path]:
    if folder is None or not folder.is_dir():
        return []
    out: list[Path] = []
    for ext in DEPTH_EXTS:
        out.extend(sorted(folder.glob(f"*{ext}")))
    return sorted(out, key=lambda p: p.name)


def _find_point_file(folder: Path, explicit: str | None = None, default_stem: str = "points") -> Path | None:
    if explicit:
        cand = _resolve_rel_or_abs(folder, explicit)
        return cand if (cand is not None and cand.is_file()) else None
    for ext in POINT_EXTS:
        cand = folder / f"{default_stem}{ext}"
        if cand.is_file():
            return cand
    return None


def _parse_cam_step(stem: str) -> tuple[str, int]:
    m = _CAM_STEP_RE.match(stem)
    if m:
        return m.group(1), int(m.group(2))
    return stem, 0


def _score_photo_folder(
    ref_dir: Path | None,
    pred_dir: Path | None,
    *,
    prediction_dir: Path | None = None,
    scored_relpaths: set[str] | None = None,
    mask_dir: Path | None = None,
    compute_lpips: bool = True,
) -> dict[str, Any]:
    refs = _list_images(ref_dir)
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    shape_mismatches: list[str] = []
    cam_groups: dict[str, list[tuple[int, np.ndarray, np.ndarray, float, float | None, float | None]]] = {}

    fg_psnrs: list[float] = []
    bg_psnrs: list[float] = []
    fg_ssims: list[float] = []
    bg_ssims: list[float] = []

    for ref in refs:
        pred = _find_matching_file(pred_dir, ref, IMAGE_EXTS)
        if pred is None:
            missing.append(ref.name)
            continue
        if prediction_dir is not None:
            _record_pred_file(prediction_dir, pred, scored_relpaths)
        a, b = read_image(ref), read_image(pred)
        if a.shape != b.shape:
            shape_mismatches.append(f"{ref.name}:{a.shape}vs{b.shape}")
            continue
        p_val = psnr(a, b)
        s_val = ssim(a, b)
        l_val = lpips_score(a, b) if compute_lpips else None

        row: dict[str, Any] = {
            "frame": ref.name,
            "pred_frame": pred.name,
            "psnr_db": p_val,
            "ssim": s_val,
            "lpips": l_val,
        }

        mask_path = _find_matching_file(mask_dir, ref, IMAGE_EXTS)
        if mask_path is not None:
            fg = read_mask(mask_path)
            if fg.shape == a.shape[:2]:
                bg = ~fg
                fg_p = masked_psnr(a, b, fg)
                bg_p = masked_psnr(a, b, bg)
                fg_s = masked_ssim(a, b, fg)
                bg_s = masked_ssim(a, b, bg)
                if fg_p is not None:
                    fg_psnrs.append(fg_p)
                    row["fg_psnr_db"] = fg_p
                if bg_p is not None:
                    bg_psnrs.append(bg_p)
                    row["bg_psnr_db"] = bg_p
                if fg_s is not None:
                    fg_ssims.append(fg_s)
                    row["fg_ssim"] = fg_s
                if bg_s is not None:
                    bg_ssims.append(bg_s)
                    row["bg_ssim"] = bg_s

        rows.append(row)
        cam, step = _parse_cam_step(ref.stem)
        cam_groups.setdefault(cam, []).append((step, a, b, p_val, s_val, l_val))

    by_camera: dict[str, dict[str, Any]] = {}
    tce_vals: list[float] = []
    for cam, items in sorted(cam_groups.items()):
        items.sort(key=lambda x: x[0])
        real_seq = [it[1] for it in items]
        pred_seq = [it[2] for it in items]
        tce = temporal_consistency_error(real_seq, pred_seq)
        if tce is not None:
            tce_vals.append(tce)
        by_camera[cam] = {
            "count": len(items),
            "psnr_db": aggregate([it[3] for it in items]),
            "ssim": aggregate([it[4] for it in items if it[4] is not None]),
            "lpips": aggregate([it[5] for it in items if it[5] is not None]),
            "temporal_consistency_error": tce,
        }

    return {
        "reference_count": len(refs),
        "covered_count": len(rows),
        "missing": missing,
        "shape_mismatches": shape_mismatches,
        "frames": rows,
        "psnr_db": aggregate([r["psnr_db"] for r in rows]),
        "ssim": aggregate([r["ssim"] for r in rows if r["ssim"] is not None]),
        "lpips": aggregate([r["lpips"] for r in rows if r["lpips"] is not None]),
        "fg_psnr_db": aggregate(fg_psnrs),
        "bg_psnr_db": aggregate(bg_psnrs),
        "fg_ssim": aggregate(fg_ssims),
        "bg_ssim": aggregate(bg_ssims),
        "temporal_consistency_error": float(np.mean(tce_vals)) if tce_vals else None,
        "by_camera": by_camera,
    }


def score_photo(
    task_dir: Path,
    prediction_dir: Path,
    task: dict[str, Any],
    *,
    thresholds: dict[str, Any] | None = None,
    scored_relpaths: set[str] | None = None,
    compute_lpips: bool = True,
) -> dict[str, Any]:
    cfg = task.get("photo", {})
    ref_dir = _resolve_rel_or_abs(task_dir, cfg.get("reference_dir", "hidden/photo"))
    pred_dir = _resolve_rel_or_abs(prediction_dir, cfg.get("prediction_dir", "photo"))
    mask_raw = cfg.get("mask_dir") or task.get("geometry", {}).get("reference_mask_dir", "hidden/masks")
    mask_dir = _resolve_rel_or_abs(task_dir, mask_raw)
    require_heldout = bool(task.get("require_heldout", False))
    require_lpips = bool(task.get("require_lpips", False))
    th = thresholds or {}

    result = _score_photo_folder(
        ref_dir,
        pred_dir,
        prediction_dir=prediction_dir,
        scored_relpaths=scored_relpaths,
        mask_dir=mask_dir,
        compute_lpips=compute_lpips,
    )

    vis_ref_raw = cfg.get("visible_reference_dir")
    if vis_ref_raw:
        vis_ref_dir = _resolve_rel_or_abs(task_dir, vis_ref_raw)
        vis_pred_raw = cfg.get("visible_prediction_dir") or cfg.get("prediction_dir", "photo")
        vis_pred_dir = _resolve_rel_or_abs(prediction_dir, vis_pred_raw)
        if _list_images(vis_ref_dir):
            vis_res = _score_photo_folder(
                vis_ref_dir,
                vis_pred_dir,
                prediction_dir=prediction_dir,
                scored_relpaths=scored_relpaths,
                mask_dir=None,
                compute_lpips=compute_lpips,
            )
            result["visible_summary"] = {
                "reference_count": vis_res["reference_count"],
                "covered_count": vis_res["covered_count"],
                "missing": vis_res["missing"],
                "shape_mismatches": vis_res["shape_mismatches"],
                "psnr_db": vis_res["psnr_db"],
                "ssim": vis_res["ssim"],
                "lpips": vis_res["lpips"],
            }

    threshold_failures: list[str] = []
    if result["covered_count"] > 0:
        if "min_psnr_db" in th and result["psnr_db"]["mean"] is not None:
            if result["psnr_db"]["mean"] < float(th["min_psnr_db"]):
                threshold_failures.append(
                    f"photo.psnr_db {result['psnr_db']['mean']:.3f} < {float(th['min_psnr_db']):.3f}"
                )
        if th.get("require_ssim") and result["ssim"]["count"] == 0:
            threshold_failures.append("photo.ssim required but unavailable")
        if "min_ssim" in th and result["ssim"]["mean"] is not None:
            if result["ssim"]["mean"] < float(th["min_ssim"]):
                threshold_failures.append(
                    f"photo.ssim {result['ssim']['mean']:.4f} < {float(th['min_ssim']):.4f}"
                )
        if require_lpips and result["lpips"]["count"] == 0:
            threshold_failures.append("photo.lpips required but unavailable")
        if "max_lpips" in th and result["lpips"]["mean"] is not None:
            if result["lpips"]["mean"] > float(th["max_lpips"]):
                threshold_failures.append(
                    f"photo.lpips {result['lpips']['mean']:.4f} > {float(th['max_lpips']):.4f}"
                )

    result["threshold_failures"] = threshold_failures
    result["thresholds"] = dict(th)

    if result["reference_count"] == 0:
        result["status"] = "NOT_SCORED"
        result["reason"] = "empty_heldout_reference" if require_heldout else "no_reference_frames"
    elif result["covered_count"] == 0:
        result["status"] = "FAIL" if threshold_failures else "NOT_SCORED"
    elif threshold_failures:
        result["status"] = "FAIL"
    elif not result["missing"] and not result["shape_mismatches"]:
        result["status"] = "PASS"
    else:
        result["status"] = "PARTIAL"
    return result


def score_geometry(
    task_dir: Path,
    prediction_dir: Path,
    task: dict[str, Any],
    *,
    thresholds: dict[str, Any] | None = None,
    scored_relpaths: set[str] | None = None,
) -> dict[str, Any]:
    cfg = task.get("geometry", {})
    require_heldout = bool(task.get("require_heldout", False))
    th = thresholds or {}

    ref_mask_dir = _resolve_rel_or_abs(task_dir, cfg.get("reference_mask_dir", "hidden/masks"))
    pred_mask_dir = _resolve_rel_or_abs(prediction_dir, cfg.get("prediction_mask_dir", "geometry/masks"))
    ref_depth_dir = _resolve_rel_or_abs(task_dir, cfg.get("reference_depth_dir", "hidden/depth"))
    pred_depth_dir = _resolve_rel_or_abs(prediction_dir, cfg.get("prediction_depth_dir", "geometry/depth"))
    depth_scale_m = float(cfg.get("depth_scale_m", 0.001))
    pred_depth_scale_m = float(cfg.get("prediction_depth_scale_m", depth_scale_m))

    mask_refs = _list_images(ref_mask_dir)
    mask_rows: list[dict[str, Any]] = []
    mask_missing: list[str] = []
    mask_shape_mismatches: list[str] = []
    for ref in mask_refs:
        pred = _find_matching_file(pred_mask_dir, ref, IMAGE_EXTS)
        if pred is None:
            mask_missing.append(ref.name)
            continue
        _record_pred_file(prediction_dir, pred, scored_relpaths)
        rm, pm = read_mask(ref), read_mask(pred)
        if rm.shape != pm.shape:
            mask_shape_mismatches.append(f"{ref.name}:{rm.shape}vs{pm.shape}")
            continue
        mask_rows.append({"frame": ref.name, "pred_frame": pred.name, "mask_iou": mask_iou(rm, pm)})

    depth_refs = _list_depths(ref_depth_dir)
    max_depth_m = float(cfg.get("max_depth_m", 10.0))
    depth_rows: list[dict[str, Any]] = []
    depth_missing: list[str] = []
    depth_shape_mismatches: list[str] = []
    for ref in depth_refs:
        pred = _find_matching_file(pred_depth_dir, ref, DEPTH_EXTS)
        if pred is None:
            depth_missing.append(ref.name)
            continue
        _record_pred_file(prediction_dir, pred, scored_relpaths)
        rd = read_depth_m(ref, depth_scale_m=depth_scale_m)
        pd = read_depth_m(pred, depth_scale_m=pred_depth_scale_m)
        if rd.shape != pd.shape:
            depth_shape_mismatches.append(f"{ref.name}:{rd.shape}vs{pd.shape}")
            continue
        ref_valid = np.isfinite(rd) & (rd > 0.0) & (rd <= max_depth_m)
        valid_finite = ref_valid & np.isfinite(pd) & (pd > 0.0)
        if not np.any(valid_finite):
            depth_missing.append(f"{ref.name}:no_valid_pixels")
            continue
        far_excluded = ref_valid & ((~np.isfinite(pd)) | (pd > max_depth_m))
        far_frac = float(np.count_nonzero(far_excluded) / max(1, np.count_nonzero(ref_valid)))
        unclipped_dm = depth_metrics(rd, pd, valid=valid_finite)

        valid_in_range = valid_finite & (pd <= max_depth_m)
        if not np.any(valid_in_range):
            depth_missing.append(f"{ref.name}:all_pred_beyond_max_depth")
            continue
        dm = depth_metrics(rd, pd, valid=valid_in_range)

        fg_mae_val: float | None = None
        mask_ref_p = _find_matching_file(ref_mask_dir, ref, IMAGE_EXTS)
        if mask_ref_p is not None and mask_ref_p.is_file():
            rm_d = read_mask(mask_ref_p)
            if rm_d.shape == rd.shape:
                fg_valid = valid_in_range & rm_d
                if np.any(fg_valid):
                    fg_mae_val = depth_metrics(rd, pd, valid=fg_valid)["mae_mm"]

        depth_rows.append(
            {
                "frame": ref.name,
                "pred_frame": pred.name,
                "depth_mae_mm": dm["mae_mm"],
                "rmse_mm": dm["rmse_mm"],
                "abs_rel": dm["abs_rel"],
                "delta_1_05": dm["delta_1_05"],
                "valid_pixel_count": dm["valid_pixel_count"],
                "max_depth_m": max_depth_m,
                "far_plane_excluded_fraction": far_frac,
                "unclipped_mae_mm": unclipped_dm["mae_mm"],
                "fg_depth_mae_mm": fg_mae_val,
            }
        )

    mask_agg = aggregate([r["mask_iou"] for r in mask_rows])
    depth_mae_agg = aggregate([r["depth_mae_mm"] for r in depth_rows])
    unclipped_mae_agg = aggregate([r["unclipped_mae_mm"] for r in depth_rows])
    far_excl_agg = aggregate([r["far_plane_excluded_fraction"] for r in depth_rows])
    fg_depth_mae_agg = aggregate([r["fg_depth_mae_mm"] for r in depth_rows if r["fg_depth_mae_mm"] is not None])

    out: dict[str, Any] = {
        "reference_count": len(mask_refs),
        "covered_count": len(mask_rows),
        "missing": mask_missing,
        "shape_mismatches": mask_shape_mismatches,
        "mask_iou": mask_agg,
        "worst_view_mask_iou": mask_agg["min"],
        "frames": mask_rows,
        "depth_reference_count": len(depth_refs),
        "depth_covered_count": len(depth_rows),
        "depth_missing": depth_missing,
        "depth_shape_mismatches": depth_shape_mismatches,
        "depth_max_m": max_depth_m,
        "depth_mae_mm": depth_mae_agg,
        "unclipped_depth_mae_mm": unclipped_mae_agg,
        "far_plane_excluded_fraction": far_excl_agg,
        "fg_depth_mae_mm": fg_depth_mae_agg,
        "depth": {
            "max_depth_m": max_depth_m,
            "mae_mm": depth_mae_agg,
            "unclipped_mae_mm": unclipped_mae_agg,
            "far_plane_excluded_fraction": far_excl_agg,
            "fg_mae_mm": fg_depth_mae_agg,
            "rmse_mm": aggregate([r["rmse_mm"] for r in depth_rows]),
            "abs_rel": aggregate([r["abs_rel"] for r in depth_rows]),
            "delta_1_05": aggregate([r["delta_1_05"] for r in depth_rows]),
        },
        "depth_frames": depth_rows,
    }

    has_optional_ref = False
    optional_missing = False

    # Optional Chamfer / F-score
    ref_pts_path = _find_point_file(task_dir / "hidden" / "geometry", cfg.get("reference_points"))
    if ref_pts_path is not None:
        has_optional_ref = True
        pred_pts_path = _find_point_file(prediction_dir / "geometry", cfg.get("prediction_points"))
        if pred_pts_path is not None:
            _record_pred_file(prediction_dir, pred_pts_path, scored_relpaths)
            try:
                n_samples = int(cfg.get("point_samples", 2048))
                r_pts = load_point_cloud(ref_pts_path, n_samples=n_samples)
                p_pts = load_point_cloud(pred_pts_path, n_samples=n_samples)
                out["chamfer"] = chamfer_and_fscore(r_pts, p_pts)
            except Exception as exc:
                out["chamfer"] = {"error": str(exc)}
                optional_missing = True
        else:
            out["chamfer"] = {"missing": True}
            optional_missing = True

    # Optional support plane error
    ref_plane_path = _resolve_rel_or_abs(task_dir, cfg.get("reference_planes", "hidden/geometry/planes.json"))
    if ref_plane_path is not None and ref_plane_path.is_file():
        has_optional_ref = True
        pred_plane_path = _resolve_rel_or_abs(prediction_dir, cfg.get("prediction_planes", "geometry/planes.json"))
        if pred_plane_path is not None and pred_plane_path.is_file():
            _record_pred_file(prediction_dir, pred_plane_path, scored_relpaths)
            try:
                out["planes"] = plane_error(load_json(ref_plane_path), load_json(pred_plane_path))
            except Exception as exc:
                out["planes"] = {"error": str(exc)}
                optional_missing = True
        else:
            out["planes"] = {"missing": True}
            optional_missing = True

    # Optional 6D object poses
    ref_pose_path = _resolve_rel_or_abs(task_dir, cfg.get("reference_poses", "hidden/geometry/poses.json"))
    if ref_pose_path is not None and ref_pose_path.is_file():
        has_optional_ref = True
        pred_pose_path = _resolve_rel_or_abs(prediction_dir, cfg.get("prediction_poses", "geometry/poses.json"))
        if pred_pose_path is not None and pred_pose_path.is_file():
            _record_pred_file(prediction_dir, pred_pose_path, scored_relpaths)
            try:
                out["poses"] = pose_errors(load_json(ref_pose_path), load_json(pred_pose_path))
            except Exception as exc:
                out["poses"] = {"error": str(exc)}
                optional_missing = True
        else:
            out["poses"] = {"missing": True}
            optional_missing = True

    # Optional 2D reprojection error
    ref_reproj_path = _resolve_rel_or_abs(
        task_dir, cfg.get("reference_reprojection", "hidden/geometry/reprojection.json")
    )
    if ref_reproj_path is not None and ref_reproj_path.is_file():
        has_optional_ref = True
        pred_reproj_path = _resolve_rel_or_abs(
            prediction_dir, cfg.get("prediction_reprojection", "geometry/reprojection.json")
        )
        if pred_reproj_path is not None and pred_reproj_path.is_file():
            _record_pred_file(prediction_dir, pred_reproj_path, scored_relpaths)
            try:
                out["reprojection"] = reprojection_error_px(load_json(ref_reproj_path), load_json(pred_reproj_path))
            except Exception as exc:
                out["reprojection"] = {"error": str(exc)}
                optional_missing = True
        else:
            out["reprojection"] = {"missing": True}
            optional_missing = True

    threshold_failures: list[str] = []
    if "min_mask_iou" in th and mask_agg["mean"] is not None:
        if mask_agg["mean"] < float(th["min_mask_iou"]):
            threshold_failures.append(
                f"geometry.mask_iou {mask_agg['mean']:.4f} < {float(th['min_mask_iou']):.4f}"
            )
    if "min_worst_mask_iou" in th and mask_agg["min"] is not None:
        if mask_agg["min"] < float(th["min_worst_mask_iou"]):
            threshold_failures.append(
                f"geometry.worst_mask_iou {mask_agg['min']:.4f} < {float(th['min_worst_mask_iou']):.4f}"
            )
    if "max_depth_mae_mm" in th and depth_mae_agg["mean"] is not None:
        if depth_mae_agg["mean"] > float(th["max_depth_mae_mm"]):
            threshold_failures.append(
                f"geometry.depth_mae_mm {depth_mae_agg['mean']:.2f} > {float(th['max_depth_mae_mm']):.2f}"
            )
    chamfer = out.get("chamfer")
    if isinstance(chamfer, dict) and chamfer.get("chamfer_l1_mm") is not None and "max_chamfer_mm" in th:
        if float(chamfer["chamfer_l1_mm"]) > float(th["max_chamfer_mm"]):
            threshold_failures.append(
                f"geometry.chamfer_l1_mm {float(chamfer['chamfer_l1_mm']):.2f} > {float(th['max_chamfer_mm']):.2f}"
            )
    planes = out.get("planes")
    if isinstance(planes, dict):
        if "max_plane_height_err_mm" in th and planes.get("height_err_mm") is not None:
            if float(planes["height_err_mm"]) > float(th["max_plane_height_err_mm"]):
                threshold_failures.append(
                    f"geometry.plane_height_err_mm {float(planes['height_err_mm']):.2f} > {float(th['max_plane_height_err_mm']):.2f}"
                )
        if "max_plane_normal_err_deg" in th and planes.get("normal_err_deg") is not None:
            if float(planes["normal_err_deg"]) > float(th["max_plane_normal_err_deg"]):
                threshold_failures.append(
                    f"geometry.plane_normal_err_deg {float(planes['normal_err_deg']):.2f} > {float(th['max_plane_normal_err_deg']):.2f}"
                )
    poses = out.get("poses")
    if isinstance(poses, dict):
        te_mean = poses.get("trans_err_mm", {}).get("mean") if isinstance(poses.get("trans_err_mm"), dict) else None
        re_mean = poses.get("rot_err_deg", {}).get("mean") if isinstance(poses.get("rot_err_deg"), dict) else None
        if "max_pose_trans_err_mm" in th and te_mean is not None:
            if float(te_mean) > float(th["max_pose_trans_err_mm"]):
                threshold_failures.append(
                    f"geometry.pose_trans_err_mm {float(te_mean):.2f} > {float(th['max_pose_trans_err_mm']):.2f}"
                )
        if "max_pose_rot_err_deg" in th and re_mean is not None:
            if float(re_mean) > float(th["max_pose_rot_err_deg"]):
                threshold_failures.append(
                    f"geometry.pose_rot_err_deg {float(re_mean):.2f} > {float(th['max_pose_rot_err_deg']):.2f}"
                )
    reproj = out.get("reprojection")
    if isinstance(reproj, dict) and reproj.get("mean_px") is not None and "max_reproj_err_px" in th:
        if float(reproj["mean_px"]) > float(th["max_reproj_err_px"]):
            threshold_failures.append(
                f"geometry.reproj_err_px {float(reproj['mean_px']):.2f} > {float(th['max_reproj_err_px']):.2f}"
            )

    out["threshold_failures"] = threshold_failures
    out["thresholds"] = dict(th)

    has_any_ref = bool(mask_refs or depth_refs or has_optional_ref)
    if not has_any_ref:
        out["status"] = "NOT_SCORED"
        out["reason"] = "empty_heldout_reference" if require_heldout else "no_geometry_references"
        return out

    if threshold_failures:
        out["status"] = "FAIL"
        return out

    has_any_scored = bool(
        mask_rows
        or depth_rows
        or (isinstance(chamfer, dict) and "chamfer_l1_mm" in chamfer)
        or (isinstance(planes, dict) and "height_err_mm" in planes)
        or (isinstance(poses, dict) and poses.get("matched_count", 0) > 0)
        or (isinstance(reproj, dict) and reproj.get("count", 0) > 0)
    )
    all_masks_ok = (not mask_missing) and (not mask_shape_mismatches)
    all_depths_ok = (not depth_missing) and (not depth_shape_mismatches)
    if all_masks_ok and all_depths_ok and not optional_missing and has_any_scored:
        out["status"] = "PASS"
    elif has_any_scored:
        out["status"] = "PARTIAL"
    else:
        out["status"] = "NOT_SCORED"
    return out


def _trajectory_stats(rr: list[Any], pp: list[Any]) -> tuple[int, float | None, float | None, float | None]:
    n = min(len(rr), len(pp))
    if n == 0:
        return 0, None, None, None
    errors: list[float] = []
    for i in range(n):
        ri, pi = rr[i], pp[i]
        if not isinstance(ri, (list, tuple)) or not isinstance(pi, (list, tuple)):
            continue
        if len(ri) != len(pi) or len(ri) == 0:
            continue
        errors.append(math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(ri, pi))))
    if not errors:
        return 0, None, None, None
    return (
        len(errors),
        float(math.sqrt(sum(e * e for e in errors) / len(errors))),
        float(max(errors)),
        float(errors[-1]),
    )


def score_replay(
    task_dir: Path,
    prediction_dir: Path,
    task: dict[str, Any],
    *,
    thresholds: dict[str, Any] | None = None,
    scored_relpaths: set[str] | None = None,
    profile_name: str | None = None,
) -> dict[str, Any]:
    cfg = task.get("replay", {})
    th = thresholds or {}
    ref_path = _resolve_rel_or_abs(task_dir, cfg.get("reference_trajectory", "hidden/replay/trajectory.json"))
    pred_path = _resolve_rel_or_abs(prediction_dir, cfg.get("prediction_trajectory", "replay/trajectory.json"))

    ref = load_json(ref_path) if (ref_path is not None and ref_path.is_file()) else None
    pred = None
    if pred_path is not None and pred_path.is_file():
        _record_pred_file(prediction_dir, pred_path, scored_relpaths)
        pred = load_json(pred_path)

    scene_xml_raw = cfg.get("prediction_scene_xml", "physics/scene.xml")
    scene_xml_path = _resolve_rel_or_abs(prediction_dir, scene_xml_raw)
    physics_probe: dict[str, Any] | None = None
    if scene_xml_path is not None and scene_xml_path.is_file():
        _record_pred_file(prediction_dir, scene_xml_path, scored_relpaths)
        settle_s = float(cfg.get("settle_seconds", 3.0))
        physics_probe = run_mujoco_scene_probe(scene_xml_path, settle_seconds=settle_s)

    if (ref is None or pred is None) and physics_probe is None:
        return {"status": "NOT_SCORED", "reason": "trajectory reference or prediction missing"}

    key = cfg.get("key", "eef_xyz")
    out: dict[str, Any] = {"key": key}
    failure_buckets: dict[str, Any] = {}

    covered = 0
    rr_len = 0
    pp_len = 0
    if ref is not None and pred is not None:
        rr, pp = ref.get(key, []), pred.get(key, [])
        rr_len, pp_len = len(rr), len(pp)
        covered, rmse_m, max_err_m, _ = _trajectory_stats(rr, pp)
        out["reference_count"] = rr_len
        out["covered_count"] = covered
        if covered > 0 and rmse_m is not None and max_err_m is not None:
            out["rmse_m"] = rmse_m
            out["max_error_m"] = max_err_m
            out["eef_rmse_mm"] = rmse_m * 1000.0
            out["eef_max_error_mm"] = max_err_m * 1000.0
        else:
            out["eef_xyz_missing"] = True

        if "object_xyz" in ref and "object_xyz" in pred:
            ocov, ormse, omax, ofinal = _trajectory_stats(ref["object_xyz"], pred["object_xyz"])
            if ocov > 0 and ormse is not None and omax is not None and ofinal is not None:
                out["object_xyz"] = {
                    "reference_count": len(ref["object_xyz"]),
                    "covered_count": ocov,
                    "rmse_m": ormse,
                    "max_error_m": omax,
                    "final_error_m": ofinal,
                    "rmse_mm": ormse * 1000.0,
                    "max_error_mm": omax * 1000.0,
                    "final_error_mm": ofinal * 1000.0,
                }
                out["object_rmse_mm"] = ormse * 1000.0
                out["final_object_err_mm"] = ofinal * 1000.0

        if "contact_events" in ref and "contact_events" in pred:
            cm = contact_metrics(ref["contact_events"], pred["contact_events"])
            out["contact_metrics"] = cm
            out["first_contact_step_error"] = cm["first_contact_step_error"]
            out["contact_order_agreement"] = cm["contact_order_agreement"]

        if "grasp_hold_fraction" in pred and pred["grasp_hold_fraction"] is not None:
            out["grasp_hold_fraction"] = float(pred["grasp_hold_fraction"])
        if "release_error_m" in pred and pred["release_error_m"] is not None:
            rel_m = float(pred["release_error_m"])
            out["release_error_m"] = rel_m
            out["release_error_mm"] = rel_m * 1000.0
        elif "release_error_mm" in pred and pred["release_error_mm"] is not None:
            rel_mm = float(pred["release_error_mm"])
            out["release_error_mm"] = rel_mm
            out["release_error_m"] = rel_mm / 1000.0
        if "counterfactual_5cm_hold_fraction" in pred and pred["counterfactual_5cm_hold_fraction"] is not None:
            out["counterfactual_5cm_hold_fraction"] = float(pred["counterfactual_5cm_hold_fraction"])

        for bkey in (
            "floating_objects",
            "initial_penetration_mm",
            "max_initial_penetration_mm",
            "max_settle_shift_mm",
            "max_settle_tilt_deg",
            "unreachable_actions",
            "residual_background_flag",
        ):
            if bkey in pred and pred[bkey] is not None:
                failure_buckets[bkey] = pred[bkey]

        if "max_initial_penetration_mm" in failure_buckets and "initial_penetration_mm" not in failure_buckets:
            failure_buckets["initial_penetration_mm"] = failure_buckets["max_initial_penetration_mm"]
        if "initial_penetration_mm" in failure_buckets and "max_initial_penetration_mm" not in failure_buckets:
            failure_buckets["max_initial_penetration_mm"] = failure_buckets["initial_penetration_mm"]

    if physics_probe is not None:
        out["physics_probe"] = physics_probe
        if physics_probe.get("available"):
            if physics_probe.get("max_settle_shift_mm") is not None:
                failure_buckets["max_settle_shift_mm"] = physics_probe["max_settle_shift_mm"]
            if physics_probe.get("max_settle_tilt_deg") is not None:
                failure_buckets["max_settle_tilt_deg"] = physics_probe["max_settle_tilt_deg"]
            if physics_probe.get("max_initial_penetration_mm") is not None:
                failure_buckets["max_initial_penetration_mm"] = physics_probe["max_initial_penetration_mm"]
                failure_buckets["initial_penetration_mm"] = physics_probe["max_initial_penetration_mm"]
            failure_buckets["floating_objects"] = physics_probe.get("floating_objects", 0)

    out["failure_buckets"] = failure_buckets
    for top_bkey in ("max_settle_shift_mm", "max_settle_tilt_deg", "max_initial_penetration_mm", "floating_objects"):
        if top_bkey in failure_buckets:
            out[top_bkey] = failure_buckets[top_bkey]

    has_any_physics_metric = any(
        k in failure_buckets
        for k in ("max_settle_shift_mm", "max_settle_tilt_deg", "max_initial_penetration_mm", "floating_objects")
    )
    if covered == 0 and not has_any_physics_metric and physics_probe is None:
        return {"status": "NOT_SCORED", "reason": f"no valid samples for {key}"}

    threshold_failures: list[str] = []
    if physics_probe is not None and physics_probe.get("available"):
        if physics_probe.get("error"):
            threshold_failures.append(f"replay.physics_probe_error: {physics_probe['error']}")
        elif physics_probe.get("all_finite") is False:
            threshold_failures.append("replay.physics_probe_non_finite_state")

    def _check_max(th_key: str, val: Any, label: str) -> None:
        if th_key in th and val is not None and float(val) > float(th[th_key]):
            threshold_failures.append(f"{label} {float(val):.3f} > {float(th[th_key]):.3f}")

    def _check_min(th_key: str, val: Any, label: str) -> None:
        if th_key in th and val is not None and float(val) < float(th[th_key]):
            threshold_failures.append(f"{label} {float(val):.3f} < {float(th[th_key]):.3f}")

    _check_max("max_eef_rmse_mm", out.get("eef_rmse_mm"), "replay.eef_rmse_mm")
    _check_max("max_object_rmse_mm", out.get("object_rmse_mm"), "replay.object_rmse_mm")
    _check_max("max_final_object_err_mm", out.get("final_object_err_mm"), "replay.final_object_err_mm")
    _check_min("min_grasp_hold_fraction", out.get("grasp_hold_fraction"), "replay.grasp_hold_fraction")
    _check_max("max_release_err_mm", out.get("release_error_mm"), "replay.release_error_mm")
    _check_max(
        "max_counterfactual_hold_fraction",
        out.get("counterfactual_5cm_hold_fraction"),
        "replay.counterfactual_5cm_hold_fraction",
    )
    _check_max(
        "max_first_contact_step_err",
        out.get("first_contact_step_error"),
        "replay.first_contact_step_error",
    )
    _check_min(
        "min_contact_order_agreement",
        out.get("contact_order_agreement"),
        "replay.contact_order_agreement",
    )
    _check_max("max_settle_shift_mm", out.get("max_settle_shift_mm"), "replay.max_settle_shift_mm")
    _check_max("max_settle_tilt_deg", out.get("max_settle_tilt_deg"), "replay.max_settle_tilt_deg")
    _check_max(
        "max_initial_penetration_mm",
        out.get("max_initial_penetration_mm"),
        "replay.max_initial_penetration_mm",
    )

    out["threshold_failures"] = threshold_failures
    out["thresholds"] = dict(th)

    if threshold_failures:
        out["status"] = "FAIL"
    elif covered > 0 and covered == rr_len == pp_len:
        out["status"] = "PASS"
    elif profile_name == "embodiment_free" and has_any_physics_metric:
        out["status"] = "PASS"
    elif covered > 0 or has_any_physics_metric:
        out["status"] = "PARTIAL"
    else:
        out["status"] = "NOT_SCORED"
    return out


def _extract_rate(entry: Any, *, side: str | None = None) -> float | None:
    if isinstance(entry, (int, float)):
        return float(entry)
    if isinstance(entry, list) and entry:
        return float(sum(float(x) for x in entry) / len(entry))
    if isinstance(entry, dict):
        list_keys: tuple[str, ...]
        rate_keys: tuple[str, ...]
        if side == "real":
            list_keys = ("real_success", "trials", "success", "results")
            rate_keys = ("real_rate", "rate", "success_rate")
        elif side == "sim":
            list_keys = ("sim_success", "trials", "success", "results")
            rate_keys = ("sim_rate", "rate", "success_rate")
        else:
            list_keys = ("trials", "success", "results", "real_success", "sim_success")
            rate_keys = ("rate", "success_rate", "real_rate", "sim_rate")
        for k in list_keys:
            vals = entry.get(k)
            if isinstance(vals, list) and vals:
                return float(sum(float(x) for x in vals) / len(vals))
        for k in rate_keys:
            if k in entry and entry[k] is not None:
                return float(entry[k])
    return None


def _index_policy_entries(doc: dict[str, Any]) -> dict[str, Any] | None:
    raw = doc.get("policies")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, list):
        out: dict[str, Any] = {}
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                continue
            pid = item.get("policy_id") or item.get("id") or f"policy_{idx}"
            out[str(pid)] = item
        return out if out else None
    return None


def _extract_perturbed_rate(entry: Any) -> float | None:
    if isinstance(entry, dict):
        for k in ("perturbed_trials", "perturbed_success"):
            vals = entry.get(k)
            if isinstance(vals, list) and vals:
                return float(sum(float(x) for x in vals) / len(vals))
        for k in ("perturbed_rate", "perturbed_success_rate"):
            if k in entry and entry[k] is not None:
                return float(entry[k])
    return None


def _parse_policy_rates(
    ref_doc: dict[str, Any],
    pred_doc: dict[str, Any],
) -> tuple[list[float], list[float], list[float] | None]:
    # Strict zero-trust: real rates ONLY come from ref_doc (hidden/policy/real_eval.json)
    r_pol = _index_policy_entries(ref_doc)
    p_pol = _index_policy_entries(pred_doc)
    if r_pol is not None and p_pol is not None:
        real_rates: list[float] = []
        sim_rates: list[float] = []
        pert_rates: list[float | None] = []
        for pid in sorted(r_pol.keys()):
            if pid not in p_pol:
                continue
            rr = _extract_rate(r_pol[pid], side="real")
            sr = _extract_rate(p_pol[pid], side="sim")
            if rr is None or sr is None:
                continue
            real_rates.append(rr)
            sim_rates.append(sr)
            pert_rates.append(_extract_perturbed_rate(p_pol[pid]))
        pert_out = [float(x) for x in pert_rates] if pert_rates and all(x is not None for x in pert_rates) else None
        return real_rates, sim_rates, pert_out

    real_raw = ref_doc.get("real_rates")
    if real_raw is None:
        real_raw = ref_doc.get("rates")
    if real_raw is None and isinstance(ref_doc.get("real_success"), list) and ref_doc["real_success"]:
        real_raw = [float(sum(float(x) for x in ref_doc["real_success"]) / len(ref_doc["real_success"]))]

    sim_raw = pred_doc.get("sim_rates")
    if sim_raw is None:
        sim_raw = pred_doc.get("rates")
    if sim_raw is None and isinstance(pred_doc.get("sim_success"), list) and pred_doc["sim_success"]:
        sim_raw = [float(sum(float(x) for x in pred_doc["sim_success"]) / len(pred_doc["sim_success"]))]

    pert_raw = pred_doc.get("perturbed_sim_rates")
    if not isinstance(real_raw, list) or not isinstance(sim_raw, list):
        return [], [], None

    n = min(len(real_raw), len(sim_raw))
    real_rates = [float(x) for x in real_raw[:n]]
    sim_rates = [float(x) for x in sim_raw[:n]]
    pert_out = [float(x) for x in pert_raw[:n]] if isinstance(pert_raw, list) and len(pert_raw) >= n else None
    return real_rates, sim_rates, pert_out


def score_policy(
    task_dir: Path,
    prediction_dir: Path,
    task: dict[str, Any],
    *,
    thresholds: dict[str, Any] | None = None,
    scored_relpaths: set[str] | None = None,
) -> dict[str, Any]:
    cfg = task.get("policy", {})
    th = thresholds or {}

    # STRICT ZERO-TRUST: hidden reference file is mandatory.
    ref_path = _resolve_rel_or_abs(task_dir, cfg.get("reference_file", "hidden/policy/real_eval.json"))
    if ref_path is None or not ref_path.is_file():
        return {"status": "NOT_SCORED", "reason": "hidden_real_policy_reference_missing"}

    pred_path = _resolve_rel_or_abs(prediction_dir, cfg.get("prediction_file", "policy.json"))
    if pred_path is None or not pred_path.is_file():
        return {"status": "NOT_SCORED", "reason": "prediction_policy_missing"}

    _record_pred_file(prediction_dir, pred_path, scored_relpaths)
    ref_doc = load_json(ref_path)
    pred_doc = load_json(pred_path)

    real_rates, sim_rates, pert_rates = _parse_policy_rates(ref_doc, pred_doc)
    if not real_rates or not sim_rates:
        return {"status": "NOT_SCORED", "reason": "no_aligned_policy_evaluations"}

    pm = policy_metrics(real_rates, sim_rates, perturbed_sim_rates=pert_rates)
    out: dict[str, Any] = dict(pm)
    out["absolute_rate_error"] = pm["mean_abs_rate_error"]

    threshold_failures: list[str] = []
    if "max_abs_rate_error" in th and pm["mean_abs_rate_error"] is not None:
        if pm["mean_abs_rate_error"] > float(th["max_abs_rate_error"]):
            threshold_failures.append(
                f"policy.mean_abs_rate_error {pm['mean_abs_rate_error']:.4f} > {float(th['max_abs_rate_error']):.4f}"
            )
    if "min_pairwise_ranking_agreement" in th and pm["pairwise_ranking_agreement"] is not None:
        if pm["pairwise_ranking_agreement"] < float(th["min_pairwise_ranking_agreement"]):
            threshold_failures.append(
                f"policy.pairwise_ranking_agreement {pm['pairwise_ranking_agreement']:.4f} < {float(th['min_pairwise_ranking_agreement']):.4f}"
            )
    if "min_spearman_rho" in th and pm["spearman_rho"] is not None:
        if pm["spearman_rho"] < float(th["min_spearman_rho"]):
            threshold_failures.append(
                f"policy.spearman_rho {pm['spearman_rho']:.4f} < {float(th['min_spearman_rho']):.4f}"
            )
    if "max_perturbation_ranking_flips" in th and pm["perturbation_ranking_flips"] is not None:
        if pm["perturbation_ranking_flips"] > int(th["max_perturbation_ranking_flips"]):
            threshold_failures.append(
                f"policy.perturbation_ranking_flips {pm['perturbation_ranking_flips']} > {int(th['max_perturbation_ranking_flips'])}"
            )

    out["threshold_failures"] = threshold_failures
    out["thresholds"] = dict(th)
    out["status"] = "FAIL" if threshold_failures else "PASS"
    return out


def score_task(
    task_path: str | Path,
    prediction_dir: str | Path,
    *,
    profile: str | None = None,
    compute_lpips: bool = True,
) -> dict[str, Any]:
    task_p = Path(task_path)
    pred_dir = Path(prediction_dir)
    task = load_json(task_p)
    pred_meta = load_json(pred_dir / "prediction.json")
    task_dir = task_p.parent

    schema_check = validate_task_schema(task)
    pred_schema_check = validate_prediction_schema(pred_meta)
    if (
        isinstance(task, dict)
        and isinstance(pred_meta, dict)
        and pred_meta.get("task_id") is not None
        and task.get("task_id") is not None
        and str(pred_meta.get("task_id")) != str(task.get("task_id"))
    ):
        pred_schema_check["ok"] = False
        pred_schema_check["errors"].append(
            f"task_id mismatch: prediction={pred_meta.get('task_id')!r} != task={task.get('task_id')!r}"
        )

    leakage_check = check_split_leakage(task_dir, task)
    profile_name, resolved_thresholds = resolve_thresholds(task, profile_override=profile)

    require_manifest = bool(task.get("require_manifest", True))
    require_heldout = bool(task.get("require_heldout", False))
    scored_relpaths: set[str] = set()

    tracks: dict[str, dict[str, Any]] = {}
    track_list = task.get("tracks", [])
    if "photo" in track_list:
        tracks["photo"] = score_photo(
            task_dir,
            pred_dir,
            task,
            thresholds=resolved_thresholds["photo"],
            scored_relpaths=scored_relpaths,
            compute_lpips=compute_lpips,
        )
    if "geometry" in track_list:
        tracks["geometry"] = score_geometry(
            task_dir,
            pred_dir,
            task,
            thresholds=resolved_thresholds["geometry"],
            scored_relpaths=scored_relpaths,
        )
    if "replay" in track_list:
        tracks["replay"] = score_replay(
            task_dir,
            pred_dir,
            task,
            thresholds=resolved_thresholds["replay"],
            scored_relpaths=scored_relpaths,
            profile_name=profile_name,
        )
    if "policy" in track_list:
        tracks["policy"] = score_policy(
            task_dir,
            pred_dir,
            task,
            thresholds=resolved_thresholds["policy"],
            scored_relpaths=scored_relpaths,
        )

    manifest_check = verify_prediction_manifest(
        pred_dir,
        pred_meta,
        require_manifest=require_manifest,
        scored_relpaths=scored_relpaths,
    )

    failure_reasons: list[str] = []
    if not schema_check["ok"]:
        failure_reasons.extend(f"task_schema: {e}" for e in schema_check["errors"])
    if not pred_schema_check["ok"]:
        failure_reasons.extend(f"prediction_schema: {e}" for e in pred_schema_check["errors"])
    if not leakage_check["ok"]:
        failure_reasons.extend(f"leakage: {e}" for e in leakage_check["errors"])
    if not manifest_check["ok"]:
        failure_reasons.extend(f"manifest: {e}" for e in manifest_check["errors"])
        for mm in manifest_check["mismatches"]:
            failure_reasons.append(f"manifest_mismatch: {mm.get('path')} ({mm.get('reason')})")

    for tname, tval in tracks.items():
        for tf in tval.get("threshold_failures", []):
            failure_reasons.append(f"{tname}: {tf}")

    statuses = [v.get("status") for v in tracks.values()]
    integrity_ok = (
        bool(schema_check["ok"])
        and bool(pred_schema_check["ok"])
        and bool(leakage_check["ok"])
        and bool(manifest_check["ok"])
    )

    if not integrity_ok:
        top_status = "FAIL"
    elif any(s == "FAIL" for s in statuses):
        top_status = "FAIL"
    elif statuses and all(s == "PASS" for s in statuses):
        top_status = "PASS"
    elif any(s in {"PASS", "PARTIAL"} for s in statuses):
        top_status = "PARTIAL"
    else:
        top_status = "NOT_SCORED"

    return {
        "schema": "real2sim-benchmark/result/1.0",
        "task_id": str(task.get("task_id", "")),
        "method": str(pred_meta.get("method", "unknown")),
        "profile": profile_name,
        "status": top_status,
        "require_heldout": require_heldout,
        "require_manifest": require_manifest,
        "thresholds": resolved_thresholds,
        "schema_check": schema_check,
        "prediction_schema_check": pred_schema_check,
        "leakage_check": leakage_check,
        "manifest_check": manifest_check,
        "tracks": tracks,
        "failure_reasons": failure_reasons,
    }
