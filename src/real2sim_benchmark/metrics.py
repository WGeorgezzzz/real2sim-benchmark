from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_LPIPS_MODEL: Any = None
_LPIPS_DEVICE: str | None = None
_LPIPS_UNAVAILABLE: bool = False


def read_image(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def read_mask(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8) > 127


def read_depth_m(path: str | Path, depth_scale_m: float = 0.001) -> np.ndarray:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".npy":
        return np.load(p).astype(np.float32)
    if ext == ".npz":
        with np.load(p) as data:
            if "depth" in data:
                depth = np.asarray(data["depth"], dtype=np.float32)
            else:
                first_key = list(data.files)[0]
                depth = np.asarray(data[first_key], dtype=np.float32)
            if "valid" in data:
                valid = np.asarray(data["valid"], dtype=bool)
                depth = depth.copy()
                depth[~valid] = np.nan
            return depth
    arr = np.asarray(Image.open(p), dtype=np.float32)
    return arr * float(depth_scale_m)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    return 100.0 if mse == 0.0 else float(10.0 * math.log10(1.0 / mse))


def masked_psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float | None:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    m = np.asarray(mask, dtype=bool)
    if m.shape != a.shape[:2]:
        raise ValueError(f"mask shape mismatch {m.shape} vs {a.shape[:2]}")
    if not np.any(m):
        return None
    diff = a[m] - b[m]
    mse = float(np.mean(diff * diff))
    return 100.0 if mse == 0.0 else float(10.0 * math.log10(1.0 / mse))


def _safe_ssim_win_size(h: int, w: int) -> int | None:
    win = min(7, h, w)
    if win < 3:
        return None
    if win % 2 == 0:
        win -= 1
    return win if win >= 3 else None


def ssim(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        return None
    win = _safe_ssim_win_size(int(a.shape[0]), int(a.shape[1]))
    if win is None:
        return None
    channel_axis = 2 if a.ndim == 3 else None
    return float(structural_similarity(a, b, channel_axis=channel_axis, data_range=1.0, win_size=win))


def masked_ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float | None:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    m = np.asarray(mask, dtype=bool)
    if m.shape != a.shape[:2]:
        raise ValueError(f"mask shape mismatch {m.shape} vs {a.shape[:2]}")
    if not np.any(m):
        return None
    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        return None
    win = _safe_ssim_win_size(int(a.shape[0]), int(a.shape[1]))
    if win is None:
        return None
    channel_axis = 2 if a.ndim == 3 else None
    _, ssim_map = structural_similarity(
        a,
        b,
        channel_axis=channel_axis,
        data_range=1.0,
        win_size=win,
        full=True,
    )
    if ssim_map.ndim == 3:
        spatial_map = np.mean(ssim_map, axis=2)
    else:
        spatial_map = ssim_map
    return float(np.mean(spatial_map[m]))


def lpips_score(a: np.ndarray, b: np.ndarray) -> float | None:
    global _LPIPS_MODEL, _LPIPS_DEVICE, _LPIPS_UNAVAILABLE
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    if _LPIPS_UNAVAILABLE:
        return None
    try:
        import lpips  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]
    except ImportError:
        _LPIPS_UNAVAILABLE = True
        return None

    if _LPIPS_MODEL is None:
        _LPIPS_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        _LPIPS_MODEL = lpips.LPIPS(net="alex").to(_LPIPS_DEVICE)
        _LPIPS_MODEL.eval()

    ta = torch.from_numpy(np.asarray(a, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    tb = torch.from_numpy(np.asarray(b, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    with torch.no_grad():
        val = _LPIPS_MODEL(ta.to(_LPIPS_DEVICE), tb.to(_LPIPS_DEVICE))
    return float(val.item())


def temporal_consistency_error(real_seq: list[np.ndarray], pred_seq: list[np.ndarray]) -> float | None:
    n = min(len(real_seq), len(pred_seq))
    if n < 2:
        return None
    errs: list[float] = []
    for t in range(1, n):
        r0, r1 = real_seq[t - 1], real_seq[t]
        p0, p1 = pred_seq[t - 1], pred_seq[t]
        if r0.shape != r1.shape or p0.shape != p1.shape or r0.shape != p0.shape:
            continue
        dr = np.asarray(r1, dtype=np.float32) - np.asarray(r0, dtype=np.float32)
        dp = np.asarray(p1, dtype=np.float32) - np.asarray(p0, dtype=np.float32)
        errs.append(float(np.mean(np.abs(dr - dp))))
    if not errs:
        return None
    return float(np.mean(errs))


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a).astype(bool)
    bb = np.asarray(b).astype(bool)
    union = np.logical_or(aa, bb).sum()
    return 1.0 if union == 0 else float(np.logical_and(aa, bb).sum() / union)


def depth_metrics(ref_m: np.ndarray, pred_m: np.ndarray, valid: np.ndarray | None = None) -> dict[str, Any]:
    aa = np.asarray(ref_m, dtype=np.float64)
    bb = np.asarray(pred_m, dtype=np.float64)
    if aa.shape != bb.shape:
        raise ValueError(f"depth shape mismatch {aa.shape} vs {bb.shape}")
    m = np.isfinite(aa) & np.isfinite(bb) & (aa > 0.0) & (bb > 0.0)
    if valid is not None:
        m &= np.asarray(valid, dtype=bool)
    if not np.any(m):
        raise ValueError("no valid depth pixels")
    ref_v = aa[m]
    pred_v = bb[m]
    diff = pred_v - ref_v
    mae_mm = float(np.mean(np.abs(diff)) * 1000.0)
    rmse_mm = float(np.sqrt(np.mean(diff * diff)) * 1000.0)
    abs_rel = float(np.mean(np.abs(diff) / ref_v))
    ratio = np.maximum(ref_v / pred_v, pred_v / ref_v)
    delta_1_05 = float(np.mean(ratio < 1.05))
    return {
        "mae_mm": mae_mm,
        "rmse_mm": rmse_mm,
        "abs_rel": abs_rel,
        "delta_1_05": delta_1_05,
        "valid_pixel_count": int(ref_v.size),
    }


def depth_mae_mm(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None) -> float:
    aa, bb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    m = np.isfinite(aa) & np.isfinite(bb)
    if valid is not None:
        m &= np.asarray(valid).astype(bool)
    if not m.any():
        raise ValueError("no valid depth pixels")
    return float(np.mean(np.abs(aa[m] - bb[m])) * 1000.0)


def _sample_trimesh_deterministic(mesh: Any, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64) if hasattr(mesh, "faces") else np.empty((0, 3), dtype=np.int64)
    if faces.size == 0:
        if vertices.shape[0] <= n_samples:
            return vertices
        idx = rng.choice(vertices.shape[0], size=n_samples, replace=False)
        return vertices[idx]
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area = float(np.sum(areas))
    if total_area <= 0.0:
        idx = rng.choice(vertices.shape[0], size=min(n_samples, vertices.shape[0]), replace=False)
        return vertices[idx]
    probs = areas / total_area
    face_idx = rng.choice(len(faces), size=n_samples, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    w0 = (1.0 - r1)[:, None]
    w1 = (r1 * (1.0 - r2))[:, None]
    w2 = (r1 * r2)[:, None]
    return w0 * v0[face_idx] + w1 * v1[face_idx] + w2 * v2[face_idx]


def load_point_cloud(path: str | Path, n_samples: int = 2048) -> np.ndarray:
    p = Path(path)
    ext = p.suffix.lower()
    rng = np.random.default_rng(0)

    if ext == ".npy":
        pts = np.asarray(np.load(p), dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Expected (N, 3) array in {p}, got {pts.shape}")
        if pts.shape[0] > n_samples:
            pts = pts[rng.choice(pts.shape[0], size=n_samples, replace=False)]
        return pts

    if ext == ".npz":
        with np.load(p) as data:
            if "points" in data:
                pts = np.asarray(data["points"], dtype=np.float64)
            elif "xyz" in data:
                pts = np.asarray(data["xyz"], dtype=np.float64)
            else:
                pts = None
                for k in data.files:
                    arr = np.asarray(data[k])
                    if arr.ndim == 2 and arr.shape[1] == 3:
                        pts = arr.astype(np.float64)
                        break
                if pts is None:
                    raise ValueError(f"No (N, 3) point cloud array found in {p}")
        if pts.shape[0] > n_samples:
            pts = pts[rng.choice(pts.shape[0], size=n_samples, replace=False)]
        return pts

    if ext in (".ply", ".obj", ".stl"):
        import trimesh

        loaded = trimesh.load(str(p), force=None)
        if isinstance(loaded, trimesh.PointCloud):
            pts = np.asarray(loaded.vertices, dtype=np.float64)
            if pts.shape[0] > n_samples:
                pts = pts[rng.choice(pts.shape[0], size=n_samples, replace=False)]
            return pts
        if isinstance(loaded, trimesh.Scene):
            if hasattr(loaded, "to_geometry"):
                geom = loaded.to_geometry()
            else:
                meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
                if not meshes:
                    raise ValueError(f"No geometry found in scene {p}")
                geom = trimesh.util.concatenate(meshes)
            if isinstance(geom, trimesh.PointCloud):
                pts = np.asarray(geom.vertices, dtype=np.float64)
                if pts.shape[0] > n_samples:
                    pts = pts[rng.choice(pts.shape[0], size=n_samples, replace=False)]
                return pts
            return _sample_trimesh_deterministic(geom, n_samples, rng)
        return _sample_trimesh_deterministic(loaded, n_samples, rng)

    raise ValueError(f"Unsupported point cloud/mesh extension: {ext}")


def _fmt_thresh_mm(t: float) -> str:
    ft = float(t)
    return str(int(ft)) if ft.is_integer() else str(ft).replace(".", "p")


def chamfer_and_fscore(
    pts_ref: np.ndarray,
    pts_pred: np.ndarray,
    thresholds_mm: tuple[float, ...] = (10.0, 20.0),
) -> dict[str, Any]:
    from scipy.spatial import cKDTree

    ref = np.asarray(pts_ref, dtype=np.float64)
    pred = np.asarray(pts_pred, dtype=np.float64)
    if ref.size == 0 or pred.size == 0:
        raise ValueError("empty point cloud")
    tree_ref = cKDTree(ref)
    tree_pred = cKDTree(pred)
    d_rp, _ = tree_pred.query(ref, k=1)
    d_pr, _ = tree_ref.query(pred, k=1)

    chamfer_l1_mm = float(0.5 * (np.mean(d_rp) + np.mean(d_pr)) * 1000.0)
    chamfer_l2_mm = float(np.sqrt(0.5 * (np.mean(d_rp * d_rp) + np.mean(d_pr * d_pr))) * 1000.0)

    out: dict[str, Any] = {
        "ref_points": int(ref.shape[0]),
        "pred_points": int(pred.shape[0]),
        "chamfer_l1_mm": chamfer_l1_mm,
        "chamfer_l2_mm": chamfer_l2_mm,
    }
    for t_mm in thresholds_mm:
        t_m = float(t_mm) / 1000.0
        recall = float(np.mean(d_rp <= t_m))
        precision = float(np.mean(d_pr <= t_m))
        denom = precision + recall
        fscore = 0.0 if denom == 0.0 else float(2.0 * precision * recall / denom)
        out[f"fscore_{_fmt_thresh_mm(t_mm)}mm"] = fscore
    return out


def _extract_plane_height_m(plane: dict[str, Any]) -> float:
    for key in ("support_z_m", "z", "offset"):
        if key in plane and plane[key] is not None:
            return float(plane[key])
    raise ValueError(f"Plane dict missing height key (support_z_m/z/offset): {plane}")


def plane_error(ref_plane: dict[str, Any], pred_plane: dict[str, Any]) -> dict[str, float]:
    rz = _extract_plane_height_m(ref_plane)
    pz = _extract_plane_height_m(pred_plane)
    height_err_mm = float(abs(pz - rz) * 1000.0)

    rn = np.asarray(ref_plane.get("normal", [0.0, 0.0, 1.0]), dtype=np.float64)
    pn = np.asarray(pred_plane.get("normal", [0.0, 0.0, 1.0]), dtype=np.float64)
    rn_norm = float(np.linalg.norm(rn))
    pn_norm = float(np.linalg.norm(pn))
    if rn_norm == 0.0 or pn_norm == 0.0:
        normal_err_deg = float("nan")
    else:
        dot = float(np.clip(abs(np.dot(rn / rn_norm, pn / pn_norm)), 0.0, 1.0))
        normal_err_deg = float(math.degrees(math.acos(dot)))
    return {
        "height_err_mm": height_err_mm,
        "normal_err_deg": normal_err_deg,
    }


def _normalize_pose_map(poses: dict[str, Any] | list[Any]) -> dict[str, dict[str, Any]]:
    if isinstance(poses, dict):
        if "objects" in poses and isinstance(poses["objects"], (dict, list)):
            return _normalize_pose_map(poses["objects"])
        if "poses" in poses and isinstance(poses["poses"], (dict, list)):
            return _normalize_pose_map(poses["poses"])
        return {str(k): v for k, v in poses.items() if isinstance(v, dict)}
    out: dict[str, dict[str, Any]] = {}
    if isinstance(poses, list):
        for item in poses:
            if not isinstance(item, dict):
                continue
            oid = item.get("id") or item.get("object_id") or item.get("name")
            if oid is not None:
                out[str(oid)] = item
    return out


def _extract_pos_m(pose: dict[str, Any]) -> np.ndarray | None:
    for key in ("pos", "position", "trans", "translation", "t"):
        if key in pose and pose[key] is not None:
            arr = np.asarray(pose[key], dtype=np.float64)
            if arr.shape == (3,):
                return arr
    return None


def _rot_mat_from_pose(pose: dict[str, Any]) -> np.ndarray | None:
    for key in ("rot_mat", "rotation", "R"):
        if key in pose and pose[key] is not None:
            arr = np.asarray(pose[key], dtype=np.float64)
            if arr.shape == (3, 3):
                return arr
    for key in ("quat_wxyz", "quat"):
        if key in pose and pose[key] is not None:
            q = np.asarray(pose[key], dtype=np.float64)
            if q.shape == (4,):
                n = float(np.linalg.norm(q))
                if n == 0.0:
                    return None
                w, x, y, z = q / n
                return np.array(
                    [
                        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
                    ],
                    dtype=np.float64,
                )
    return None


def _rot_err_deg(r_ref: np.ndarray, r_pred: np.ndarray) -> float:
    rel = r_ref.T @ r_pred
    cos_theta = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(math.degrees(math.acos(cos_theta)))


def pose_errors(ref_poses: dict[str, Any] | list[Any], pred_poses: dict[str, Any] | list[Any]) -> dict[str, Any]:
    rmap = _normalize_pose_map(ref_poses)
    pmap = _normalize_pose_map(pred_poses)
    trans_errs: list[float] = []
    rot_errs: list[float] = []
    per_object: dict[str, dict[str, float | None]] = {}
    matched = 0
    for oid, rpose in rmap.items():
        if oid not in pmap:
            continue
        ppose = pmap[oid]
        rp = _extract_pos_m(rpose)
        pp = _extract_pos_m(ppose)
        if rp is None or pp is None:
            continue
        matched += 1
        te = float(np.linalg.norm(pp - rp) * 1000.0)
        trans_errs.append(te)
        rr = _rot_mat_from_pose(rpose)
        pr = _rot_mat_from_pose(ppose)
        re_deg: float | None = None
        if rr is not None and pr is not None:
            re_deg = _rot_err_deg(rr, pr)
            rot_errs.append(re_deg)
        per_object[oid] = {"trans_err_mm": te, "rot_err_deg": re_deg}

    ref_count = len(rmap)
    return {
        "matched_count": matched,
        "reference_count": ref_count,
        "matched_ratio": 0.0 if ref_count == 0 else float(matched / ref_count),
        "trans_err_mm": aggregate(trans_errs),
        "rot_err_deg": aggregate(rot_errs),
        "per_object": per_object,
    }


def reprojection_error_px(
    ref_2d: dict[str, Any] | list[Any] | np.ndarray,
    pred_2d: dict[str, Any] | list[Any] | np.ndarray,
) -> dict[str, Any]:
    if isinstance(ref_2d, dict) and isinstance(pred_2d, dict):
        if "points" in ref_2d and "points" in pred_2d:
            return reprojection_error_px(ref_2d["points"], pred_2d["points"])
        keys = sorted(set(ref_2d.keys()) & set(pred_2d.keys()))
        if not keys:
            return {"count": 0, "mean_px": None, "p95_px": None, "max_px": None}
        ra = np.asarray([ref_2d[k] for k in keys], dtype=np.float64)
        pa = np.asarray([pred_2d[k] for k in keys], dtype=np.float64)
    else:
        ra = np.asarray(ref_2d, dtype=np.float64)
        pa = np.asarray(pred_2d, dtype=np.float64)
        if ra.ndim != 2 or pa.ndim != 2 or ra.shape != pa.shape or ra.shape[1] != 2:
            raise ValueError(f"Expected matching (N, 2) 2D keypoints, got {ra.shape} vs {pa.shape}")
    if ra.shape[0] == 0:
        return {"count": 0, "mean_px": None, "p95_px": None, "max_px": None}
    errs = np.linalg.norm(pa - ra, axis=1)
    return {
        "count": int(errs.size),
        "mean_px": float(np.mean(errs)),
        "p95_px": float(np.percentile(errs, 95)),
        "max_px": float(np.max(errs)),
    }


def _extract_contact_events(contacts: Any) -> tuple[int | None, list[str]]:
    if isinstance(contacts, list):
        raw_events = contacts
        first_override = None
    elif isinstance(contacts, dict):
        raw_events = contacts.get("contact_events")
        if raw_events is None:
            raw_events = contacts.get("events")
        if raw_events is None:
            raw_events = contacts.get("contact_order")
        first_override = contacts.get("first_contact_step")
        if raw_events is None:
            raw_events = []
    else:
        return None, []

    labels: list[str] = []
    first_step: int | None = int(first_override) if first_override is not None else None
    for ev in raw_events:
        if isinstance(ev, str):
            labels.append(ev)
        elif isinstance(ev, dict):
            step = ev.get("step")
            if step is not None and first_step is None:
                first_step = int(step)
            if "label" in ev and ev["label"] is not None:
                labels.append(str(ev["label"]))
            elif "object" in ev and ev["object"] is not None:
                labels.append(str(ev["object"]))
            elif "pair" in ev and ev["pair"] is not None:
                p = ev["pair"]
                labels.append("|".join(sorted(str(x) for x in p)) if isinstance(p, (list, tuple)) else str(p))
            elif "bodies" in ev and isinstance(ev["bodies"], (list, tuple)):
                labels.append("|".join(sorted(str(x) for x in ev["bodies"])))
            elif "body" in ev and ev["body"] is not None:
                labels.append(str(ev["body"]))
    return first_step, labels


def _lcs_len(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        ai = a[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, n + 1):
            if ai == b[j - 1]:
                row[j] = prev[j - 1] + 1
            else:
                row[j] = prev[j] if prev[j] >= row[j - 1] else row[j - 1]
    return dp[m][n]


def contact_metrics(ref_contacts: Any, pred_contacts: Any) -> dict[str, Any]:
    r_first, r_labels = _extract_contact_events(ref_contacts)
    p_first, p_labels = _extract_contact_events(pred_contacts)
    first_err: int | None = None
    if r_first is not None and p_first is not None:
        first_err = int(abs(p_first - r_first))

    order_agree: float | None = None
    max_len = max(len(r_labels), len(p_labels))
    if max_len > 0:
        order_agree = float(_lcs_len(r_labels, p_labels) / max_len)
    return {
        "first_contact_step_error": first_err,
        "contact_order_agreement": order_agree,
    }


def _safe_float_or_none(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def policy_metrics(
    real_rates: list[float],
    sim_rates: list[float],
    perturbed_sim_rates: list[float] | None = None,
) -> dict[str, Any]:
    rr = [float(x) for x in real_rates]
    sr = [float(x) for x in sim_rates]
    n = min(len(rr), len(sr))
    rr = rr[:n]
    sr = sr[:n]
    if n == 0:
        return {
            "n_policies": 0,
            "real_rates": [],
            "sim_rates": [],
            "real_mean_rate": None,
            "sim_mean_rate": None,
            "mean_abs_rate_error": None,
            "max_abs_rate_error": None,
            "pearson_r": None,
            "spearman_rho": None,
            "kendall_tau": None,
            "pairwise_ranking_agree": 0,
            "pairwise_ranking_total": 0,
            "pairwise_ranking_agreement": None,
            "perturbation_ranking_flips": None,
        }

    ra = np.asarray(rr, dtype=np.float64)
    sa = np.asarray(sr, dtype=np.float64)
    abs_err = np.abs(ra - sa)

    pearson_r: float | None = None
    spearman_rho: float | None = None
    kendall_tau: float | None = None
    if n >= 2 and float(np.std(ra)) > 0.0 and float(np.std(sa)) > 0.0:
        from scipy import stats

        pearson_r = _safe_float_or_none(stats.pearsonr(ra, sa).statistic)
        spearman_rho = _safe_float_or_none(stats.spearmanr(ra, sa).statistic)
        kendall_tau = _safe_float_or_none(stats.kendalltau(ra, sa).statistic)

    agree = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            dr = rr[i] - rr[j]
            if dr == 0.0:
                continue
            total += 1
            ds = sr[i] - sr[j]
            if dr * ds > 0.0:
                agree += 1
    agreement: float | None = None if total == 0 else float(agree / total)

    flips: int | None = None
    if perturbed_sim_rates is not None and len(perturbed_sim_rates) >= n:
        pr = [float(x) for x in perturbed_sim_rates[:n]]
        flip_count = 0
        for i in range(n):
            for j in range(i + 1, n):
                ds = sr[i] - sr[j]
                dp = pr[i] - pr[j]
                if ds != 0.0 and dp != 0.0 and ds * dp < 0.0:
                    flip_count += 1
        flips = flip_count

    return {
        "n_policies": n,
        "real_rates": rr,
        "sim_rates": sr,
        "real_mean_rate": float(np.mean(ra)),
        "sim_mean_rate": float(np.mean(sa)),
        "mean_abs_rate_error": float(np.mean(abs_err)),
        "max_abs_rate_error": float(np.max(abs_err)),
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "kendall_tau": kendall_tau,
        "pairwise_ranking_agree": agree,
        "pairwise_ranking_total": total,
        "pairwise_ranking_agreement": agreement,
        "perturbation_ranking_flips": flips,
    }


def aggregate(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "p05": None,
            "p95": None,
        }
    a = np.asarray(values, dtype=np.float64)
    return {
        "count": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "min": float(a.min()),
        "max": float(a.max()),
        "p05": float(np.percentile(a, 5)),
        "p95": float(np.percentile(a, 95)),
    }
