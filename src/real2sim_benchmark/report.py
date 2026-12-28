from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

# Default visual reference thresholds for gold_v1 charts (overridden by profiles.py if available).
_DEFAULT_CHART_THRESHOLDS: dict[str, float] = {
    "psnr_min_db": 18.0,
    "ssim_min": 0.70,
    "depth_mae_mm": 50.0,
    "plane_height_err_mm": 20.0,
    "eef_rmse_mm": 30.0,
    "max_settle_shift_mm": 25.0,
}

_STATUS_COLORS: dict[str, tuple[str, str, str]] = {
    # status -> (fill, text, border)
    "PASS": ("#E6F4EA", "#137333", "#A8DAB5"),
    "FAIL": ("#FCE8E6", "#B3261E", "#F2B8B5"),
    "PARTIAL": ("#FEF7E0", "#9A6700", "#F5D98A"),
    "NOT_SCORED": ("#EEF1F4", "#4A5568", "#CFD6DF"),
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _as_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _agg_field(obj: Any, key: str = "mean") -> float | None:
    if isinstance(obj, dict):
        return _as_float(obj.get(key))
    if key == "mean":
        return _as_float(obj)
    return None


def _fmt_num(val: float | None, decimals: int = 2, suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "N/S"
    return f"{val:.{decimals}f}{suffix}"


def _fmt_ratio(covered: int | None, total: int | None) -> str:
    if covered is None or total is None:
        return "N/S"
    return f"{covered}/{total}"


def _extract_failures(track: dict[str, Any]) -> list[str]:
    out: list[str] = []
    raw = track.get("threshold_failures")
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                metric = item.get("metric") or item.get("name") or item.get("key") or "metric"
                msg = item.get("message") or item.get("reason")
                if msg:
                    out.append(f"{metric}: {msg}")
                else:
                    actual = item.get("actual")
                    limit = item.get("threshold", item.get("limit"))
                    out.append(f"{metric} ({actual} vs {limit})")
    elif isinstance(raw, dict):
        for k, v in raw.items():
            out.append(f"{k}: {v}")
    reason = track.get("reason")
    if reason and not out:
        out.append(str(reason))
    return out


def _resolve_thresholds(profile_name: str | None) -> dict[str, float]:
    out = dict(_DEFAULT_CHART_THRESHOLDS)
    if not profile_name:
        return out
    try:
        from . import profiles as profiles_mod  # type: ignore[import-not-found]
    except Exception:
        return out
    prof: dict[str, Any] | None = None
    get_fn = getattr(profiles_mod, "get_profile", None)
    if callable(get_fn):
        try:
            cand = get_fn(profile_name)
            if isinstance(cand, dict):
                prof = cand
        except Exception:
            prof = None
    if prof is None:
        table = getattr(profiles_mod, "PROFILES", None) or getattr(profiles_mod, "THRESHOLD_PROFILES", None)
        if isinstance(table, dict) and isinstance(table.get(profile_name), dict):
            prof = table[profile_name]
    if not isinstance(prof, dict):
        return out

    def _pick(section: str, keys: tuple[str, ...]) -> float | None:
        sec = prof.get(section)
        if isinstance(sec, dict):
            for k in keys:
                v = _as_float(sec.get(k))
                if v is not None:
                    return v
        for k in keys:
            v = _as_float(prof.get(k))
            if v is not None:
                return v
        return None

    mapping = [
        ("psnr_min_db", "photo", ("psnr_min_db", "psnr_mean_min_db", "min_psnr_db")),
        ("ssim_min", "photo", ("ssim_min", "ssim_mean_min", "min_ssim")),
        ("depth_mae_mm", "geometry", ("depth_mae_mm_max", "max_depth_mae_mm", "depth_mae_mm")),
        ("plane_height_err_mm", "geometry", ("plane_height_err_mm_max", "max_plane_height_err_mm", "plane_height_err_mm")),
        ("eef_rmse_mm", "replay", ("eef_rmse_mm_max", "max_eef_rmse_mm", "eef_rmse_mm")),
        ("max_settle_shift_mm", "replay", ("max_settle_shift_mm", "settle_shift_mm_max", "max_settle_shift_mm_max")),
    ]
    for dst, sec, keys in mapping:
        v = _pick(sec, keys)
        if v is not None:
            out[dst] = v
    return out


def _extract_by_camera(photo: dict[str, Any]) -> dict[str, dict[str, float | int | None]]:
    out: dict[str, dict[str, float | int | None]] = {}
    by_cam = photo.get("by_camera")
    if isinstance(by_cam, dict) and by_cam:
        for cam, stats in sorted(by_cam.items()):
            if not isinstance(stats, dict):
                continue
            psnr_obj = stats.get("psnr_db")
            ssim_obj = stats.get("ssim")
            out[str(cam)] = {
                "psnr_mean": _agg_field(psnr_obj, "mean"),
                "psnr_min": _agg_field(psnr_obj, "min"),
                "psnr_max": _agg_field(psnr_obj, "max"),
                "ssim_mean": _agg_field(ssim_obj, "mean"),
                "ssim_min": _agg_field(ssim_obj, "min"),
                "ssim_max": _agg_field(ssim_obj, "max"),
                "count": _as_int(stats.get("count") or (psnr_obj.get("count") if isinstance(psnr_obj, dict) else None)),
            }
    if not out:
        psnr_obj = photo.get("psnr_db")
        ssim_obj = photo.get("ssim")
        if _agg_field(psnr_obj, "mean") is not None or _agg_field(ssim_obj, "mean") is not None:
            out["all"] = {
                "psnr_mean": _agg_field(psnr_obj, "mean"),
                "psnr_min": _agg_field(psnr_obj, "min"),
                "psnr_max": _agg_field(psnr_obj, "max"),
                "ssim_mean": _agg_field(ssim_obj, "mean"),
                "ssim_min": _agg_field(ssim_obj, "min"),
                "ssim_max": _agg_field(ssim_obj, "max"),
                "count": _as_int(photo.get("covered_count")),
            }
    return out


def _extract_row(result_path: Path, data: dict[str, Any]) -> dict[str, Any]:
    tracks = data.get("tracks") if isinstance(data.get("tracks"), dict) else {}
    photo = tracks.get("photo") if isinstance(tracks.get("photo"), dict) else {}
    geom = tracks.get("geometry") if isinstance(tracks.get("geometry"), dict) else {}
    replay = tracks.get("replay") if isinstance(tracks.get("replay"), dict) else {}
    policy = tracks.get("policy") if isinstance(tracks.get("policy"), dict) else {}

    schema_check = data.get("schema_check") if isinstance(data.get("schema_check"), dict) else {}
    manifest_check = data.get("manifest_check") if isinstance(data.get("manifest_check"), dict) else {}
    leakage_check = data.get("leakage_check") if isinstance(data.get("leakage_check"), dict) else {}

    chamfer = geom.get("chamfer") if isinstance(geom.get("chamfer"), dict) else {}
    planes = geom.get("planes") if isinstance(geom.get("planes"), dict) else {}
    poses = geom.get("poses") if isinstance(geom.get("poses"), dict) else {}

    # Replay unit conversion fallbacks for legacy v0.2 JSONs.
    eef_rmse_mm = _as_float(replay.get("eef_rmse_mm"))
    if eef_rmse_mm is None:
        rmse_m = _as_float(replay.get("rmse_m"))
        if rmse_m is not None:
            eef_rmse_mm = rmse_m * 1000.0

    object_rmse_mm = _as_float(replay.get("object_rmse_mm"))
    if object_rmse_mm is None and isinstance(replay.get("object_xyz"), dict):
        o_m = _as_float(replay["object_xyz"].get("rmse_m"))
        if o_m is not None:
            object_rmse_mm = o_m * 1000.0

    final_obj_mm = _as_float(replay.get("final_object_err_mm"))
    if final_obj_mm is None:
        fm = _as_float(replay.get("final_object_err_m"))
        if fm is not None:
            final_obj_mm = fm * 1000.0

    release_err_mm = _as_float(replay.get("release_error_mm"))
    if release_err_mm is None:
        rm = _as_float(replay.get("release_error_m"))
        if rm is not None:
            release_err_mm = rm * 1000.0

    # Policy fallbacks for legacy v0.2 JSONs.
    real_rate = _as_float(policy.get("real_mean_rate"))
    if real_rate is None:
        real_rate = _as_float(policy.get("real_rate"))
    sim_rate = _as_float(policy.get("sim_mean_rate"))
    if sim_rate is None:
        sim_rate = _as_float(policy.get("sim_rate"))
    abs_rate_err = _as_float(policy.get("mean_abs_rate_error"))
    if abs_rate_err is None:
        abs_rate_err = _as_float(policy.get("absolute_rate_error"))

    # Leakage overlap count (defensive).
    leakage_overlaps: int | None = None
    for k in ("overlap_count", "duplicate_count"):
        if k in leakage_check:
            leakage_overlaps = _as_int(leakage_check.get(k))
            break
    if leakage_overlaps is None:
        for k in ("overlaps", "duplicates", "matches"):
            if isinstance(leakage_check.get(k), list):
                leakage_overlaps = len(leakage_check[k])
                break

    manifest_mismatches = manifest_check.get("mismatches")
    mismatch_count = len(manifest_mismatches) if isinstance(manifest_mismatches, list) else 0

    raw_reasons = data.get("failure_reasons")
    failure_reasons = [str(r) for r in raw_reasons] if isinstance(raw_reasons, list) else []

    track_failures: dict[str, list[str]] = {}
    for tname, tobj in (("photo", photo), ("geometry", geom), ("replay", replay), ("policy", policy)):
        if tobj:
            tf = _extract_failures(tobj)
            if tf:
                track_failures[tname] = tf

    return {
        "source_path": str(result_path),
        "schema": str(data.get("schema") or "unknown"),
        "task_id": str(data.get("task_id") or "unknown"),
        "method": str(data.get("method") or result_path.parent.name or "unknown"),
        "profile": str(data.get("profile")) if data.get("profile") else None,
        "status": str(data.get("status") or "NOT_SCORED"),
        "require_heldout": bool(data.get("require_heldout", False)),
        "require_manifest": bool(data.get("require_manifest", False)),
        "schema_ok": schema_check.get("ok") if "ok" in schema_check else None,
        "manifest_ok": manifest_check.get("ok") if "ok" in manifest_check else None,
        "manifest_checked": _as_int(manifest_check.get("checked_count")),
        "manifest_expected": _as_int(manifest_check.get("expected_count")),
        "manifest_mismatch_count": mismatch_count,
        "leakage_ok": leakage_check.get("ok") if "ok" in leakage_check else None,
        "leakage_overlap_count": leakage_overlaps,
        "failure_reasons": failure_reasons,
        "track_failures": track_failures,
        "photo": {
            "status": str(photo.get("status") or "NOT_SCORED"),
            "reference_count": _as_int(photo.get("reference_count")),
            "covered_count": _as_int(photo.get("covered_count")),
            "psnr_mean": _agg_field(photo.get("psnr_db"), "mean"),
            "psnr_min": _agg_field(photo.get("psnr_db"), "min"),
            "psnr_max": _agg_field(photo.get("psnr_db"), "max"),
            "ssim_mean": _agg_field(photo.get("ssim"), "mean"),
            "lpips_mean": _agg_field(photo.get("lpips"), "mean"),
            "temporal_consistency_error": _as_float(photo.get("temporal_consistency_error")),
            "fg_psnr_mean": _agg_field(photo.get("fg_psnr_db"), "mean"),
            "bg_psnr_mean": _agg_field(photo.get("bg_psnr_db"), "mean"),
            "by_camera": _extract_by_camera(photo),
        },
        "geometry": {
            "status": str(geom.get("status") or "NOT_SCORED"),
            "reference_count": _as_int(geom.get("reference_count")),
            "covered_count": _as_int(geom.get("covered_count")),
            "depth_reference_count": _as_int(geom.get("depth_reference_count")),
            "depth_covered_count": _as_int(geom.get("depth_covered_count")),
            "mask_iou_mean": _agg_field(geom.get("mask_iou"), "mean"),
            "depth_mae_mm": _agg_field(geom.get("depth_mae_mm"), "mean"),
            "depth_rmse_mm": _agg_field(geom.get("depth_rmse_mm"), "mean"),
            "depth_abs_rel": _agg_field(geom.get("depth_abs_rel"), "mean"),
            "depth_delta_1_05": _agg_field(geom.get("depth_delta_1_05"), "mean"),
            "chamfer_l1_mm": _as_float(chamfer.get("chamfer_l1_mm")),
            "fscore_10mm": _as_float(chamfer.get("fscore_10mm")),
            "plane_height_err_mm": _as_float(planes.get("height_err_mm")),
            "plane_normal_err_deg": _as_float(planes.get("normal_err_deg")),
            "pose_trans_err_mm": _as_float(poses.get("trans_err_mm")),
            "pose_rot_err_deg": _as_float(poses.get("rot_err_deg")),
            "pose_matched_ratio": _as_float(poses.get("matched_ratio")),
        },
        "replay": {
            "status": str(replay.get("status") or "NOT_SCORED"),
            "reference_count": _as_int(replay.get("reference_count")),
            "covered_count": _as_int(replay.get("covered_count")),
            "eef_rmse_mm": eef_rmse_mm,
            "object_rmse_mm": object_rmse_mm,
            "final_object_err_mm": final_obj_mm,
            "grasp_hold_fraction": _as_float(replay.get("grasp_hold_fraction")),
            "release_error_mm": release_err_mm,
            "counterfactual_5cm_hold_fraction": _as_float(replay.get("counterfactual_5cm_hold_fraction")),
            "first_contact_step_error": _as_float(replay.get("first_contact_step_error")),
            "contact_order_agreement": _as_float(replay.get("contact_order_agreement")),
            "max_settle_shift_mm": _as_float(replay.get("max_settle_shift_mm")),
            "max_settle_tilt_deg": _as_float(replay.get("max_settle_tilt_deg")),
            "max_initial_penetration_mm": _as_float(replay.get("max_initial_penetration_mm")),
            "floating_objects": replay.get("floating_objects"),
        },
        "policy": {
            "status": str(policy.get("status") or "NOT_SCORED"),
            "real_mean_rate": real_rate,
            "sim_mean_rate": sim_rate,
            "mean_abs_rate_error": abs_rate_err,
            "pairwise_ranking_agreement": _as_float(policy.get("pairwise_ranking_agreement")),
            "pairwise_ranking_agree": _as_int(policy.get("pairwise_ranking_agree")),
            "pairwise_ranking_total": _as_int(policy.get("pairwise_ranking_total")),
            "spearman_rho": _as_float(policy.get("spearman_rho")),
            "kendall_tau": _as_float(policy.get("kendall_tau")),
            "pearson_r": _as_float(policy.get("pearson_r")),
            "perturbation_ranking_flips": _as_int(policy.get("perturbation_ranking_flips")),
        },
    }


def _render_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# {summary['title']}")
    lines.append("")
    c = summary["counts"]
    lines.append(
        f"Total: **{c['total']}** | PASS: **{c['PASS']}** | FAIL: **{c['FAIL']}** "
        f"| PARTIAL: **{c['PARTIAL']}** | NOT_SCORED: **{c['NOT_SCORED']}**"
    )
    lines.append("")
    lines.append("> Tracks are reported strictly separately; no composite single score is computed.")
    lines.append("")

    # Table 1: 4-Track Status & Coverage
    lines.append("## 1. Four-Track Status and Coverage")
    lines.append("")
    lines.append("| Method | Task | Profile | Overall | Photo | Geometry | Replay | Policy | Manifest | Leakage |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in summary["rows"]:
        p = r["photo"]
        g = r["geometry"]
        rp = r["replay"]
        pl = r["policy"]
        p_cell = f"{p['status']} ({_fmt_ratio(p['covered_count'], p['reference_count'])})"
        g_cell = f"{g['status']} ({_fmt_ratio(g['covered_count'], g['reference_count'])})"
        rp_cell = f"{rp['status']} ({_fmt_ratio(rp['covered_count'], rp['reference_count'])})"
        pl_cell = f"{pl['status']} ({_fmt_ratio(pl['pairwise_ranking_agree'], pl['pairwise_ranking_total'])})"
        man = "N/A" if r["manifest_ok"] is None else ("OK" if r["manifest_ok"] else f"FAIL ({r['manifest_mismatch_count']})")
        leak = "N/A" if r["leakage_ok"] is None else ("OK" if r["leakage_ok"] else "LEAK")
        lines.append(
            f"| `{r['method']}` | `{r['task_id']}` | `{r['profile'] or 'default'}` | "
            f"**{r['status']}** | {p_cell} | {g_cell} | {rp_cell} | {pl_cell} | {man} | {leak} |"
        )
    lines.append("")

    # Table 2: Key Metrics
    lines.append("## 2. Track Metrics (Separate)")
    lines.append("")
    lines.append(
        "| Method | PSNR (dB) | SSIM | LPIPS | Mask IoU | Depth MAE (mm) | Plane Err (mm) | "
        "EEF RMSE (mm) | Settle Shift (mm) | Hold | CF 5cm Hold | Policy Err | Spearman |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in summary["rows"]:
        p, g, rp, pl = r["photo"], r["geometry"], r["replay"], r["policy"]
        lines.append(
            f"| `{r['method']}` | {_fmt_num(p['psnr_mean'], 2)} | {_fmt_num(p['ssim_mean'], 3)} | "
            f"{_fmt_num(p['lpips_mean'], 3)} | "
            f"{_fmt_num(g['mask_iou_mean'], 3)} | {_fmt_num(g['depth_mae_mm'], 2)} | "
            f"{_fmt_num(g['plane_height_err_mm'], 2)} | {_fmt_num(rp['eef_rmse_mm'], 2)} | "
            f"{_fmt_num(rp['max_settle_shift_mm'], 2)} | {_fmt_num(rp['grasp_hold_fraction'], 2)} | "
            f"{_fmt_num(rp['counterfactual_5cm_hold_fraction'], 2)} | "
            f"{_fmt_num(pl['mean_abs_rate_error'], 3)} | {_fmt_num(pl['spearman_rho'], 3)} |"
        )
    lines.append("")

    # Table 3: Failure reasons
    lines.append("## 3. Integrity and Failure Details")
    lines.append("")
    lines.append("| Method | Overall | Top-Level Reasons | Track Threshold Failures |")
    lines.append("| --- | --- | --- | --- |")
    for r in summary["rows"]:
        top_r = "; ".join(r["failure_reasons"]) if r["failure_reasons"] else "-"
        tf_parts = []
        for tname in ("photo", "geometry", "replay", "policy"):
            items = r["track_failures"].get(tname)
            if items:
                tf_parts.append(f"{tname}: " + "; ".join(items))
        tf_str = " | ".join(tf_parts) if tf_parts else "-"
        lines.append(f"| `{r['method']}` | {r['status']} | {top_r} | {tf_str} |")
    lines.append("")
    return "\n".join(lines)


def _trunc_label(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max(1, max_chars - 1)] + "…"


def _svg_status_matrix(rows: list[dict[str, Any]]) -> str:
    tracks = ("photo", "geometry", "replay", "policy")
    track_labels = ("Photo", "Geometry", "Replay", "Policy")
    max_method_len = max((len(r["method"]) for r in rows), default=14)
    max_task_len = max((len(r["task_id"]) for r in rows), default=14)
    est_w = max(max_method_len * 7.2, max_task_len * 6.4) + 34
    label_w = int(max(240, min(410, est_w)))
    max_method_chars = max(24, int((label_w - 28) / 6.9))
    max_task_chars = max(26, int((label_w - 28) / 6.2))
    col_w = 148
    overall_w = 112
    row_h = 54
    header_h = 46
    pad_r = 24
    pad_b = 18
    width = label_w + len(tracks) * col_w + overall_w + pad_r
    height = header_h + max(len(rows), 1) * row_h + pad_b

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        'aria-label="Four-track status and coverage matrix" '
        'xmlns="http://www.w3.org/2000/svg" '
        'style="display:block;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF" rx="6"/>',
    ]

    # Header
    parts.append(f'<text x="16" y="29" font-size="12" font-weight="600" fill="#4A5568">Method / Task</text>')
    for i, lbl in enumerate(track_labels):
        cx = label_w + i * col_w + col_w / 2
        parts.append(
            f'<text x="{cx:.1f}" y="29" text-anchor="middle" font-size="12" font-weight="600" fill="#4A5568">{lbl}</text>'
        )
    ox = label_w + len(tracks) * col_w + overall_w / 2
    parts.append(
        f'<text x="{ox:.1f}" y="29" text-anchor="middle" font-size="12" font-weight="600" fill="#4A5568">Overall</text>'
    )
    parts.append(f'<line x1="12" y1="{header_h}" x2="{width - 12}" y2="{header_h}" stroke="#E2E6EC" stroke-width="1"/>')

    for r_idx, r in enumerate(rows):
        y0 = header_h + r_idx * row_h
        if r_idx % 2 == 1:
            parts.append(f'<rect x="8" y="{y0 + 2}" width="{width - 16}" height="{row_h - 4}" fill="#F7F8FA" rx="4"/>')

        method_txt = html.escape(_trunc_label(r["method"], max_method_chars))
        task_txt = html.escape(_trunc_label(r["task_id"], max_task_chars))
        parts.append(
            f'<text x="16" y="{y0 + 24}" font-size="12" font-weight="600" fill="#14181F"><title>{html.escape(r["method"])}</title>{method_txt}</text>'
        )
        parts.append(
            f'<text x="16" y="{y0 + 40}" font-size="11" fill="#64748B"><title>{html.escape(r["task_id"])}</title>{task_txt}</text>'
        )

        for t_idx, tname in enumerate(tracks):
            t = r[tname]
            status = t["status"]
            fill, ink, border = _STATUS_COLORS.get(status, _STATUS_COLORS["NOT_SCORED"])
            cx = label_w + t_idx * col_w + 8
            cw = col_w - 16
            cy = y0 + 8
            ch = row_h - 16
            parts.append(
                f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="5" fill="{fill}" stroke="{border}" stroke-width="1"/>'
            )
            if tname == "policy":
                cov_n, ref_n = t["pairwise_ranking_agree"], t["pairwise_ranking_total"]
                sub_lbl = f"rank {cov_n}/{ref_n}" if (cov_n is not None and ref_n is not None) else "N/S"
                frac = (cov_n / ref_n) if (cov_n is not None and ref_n) else 0.0
            else:
                cov_n, ref_n = t["covered_count"], t["reference_count"]
                sub_lbl = f"{cov_n}/{ref_n}" if (cov_n is not None and ref_n is not None) else "N/S"
                frac = (cov_n / ref_n) if (cov_n is not None and ref_n) else 0.0
            frac = max(0.0, min(1.0, frac))

            parts.append(
                f'<text x="{cx + 10}" y="{cy + 16}" font-size="11" font-weight="700" fill="{ink}">{status}</text>'
            )
            parts.append(
                f'<text x="{cx + cw - 10}" y="{cy + 16}" text-anchor="end" font-size="11" fill="{ink}">{sub_lbl}</text>'
            )
            # Coverage bar
            bar_x = cx + 10
            bar_y = cy + 25
            bar_w = cw - 20
            parts.append(f'<rect x="{bar_x}" y="{bar_y}" width="{bar_w}" height="5" rx="2.5" fill="#FFFFFF" opacity="0.75"/>')
            if frac > 0:
                parts.append(
                    f'<rect x="{bar_x}" y="{bar_y}" width="{bar_w * frac:.1f}" height="5" rx="2.5" fill="{ink}" opacity="0.85"/>'
                )

        # Overall cell
        ost = r["status"]
        ofill, oink, oborder = _STATUS_COLORS.get(ost, _STATUS_COLORS["NOT_SCORED"])
        ox0 = label_w + len(tracks) * col_w + 10
        ow0 = overall_w - 20
        parts.append(
            f'<rect x="{ox0}" y="{y0 + 14}" width="{ow0}" height="26" rx="13" fill="{ofill}" stroke="{oborder}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{ox0 + ow0 / 2:.1f}" y="{y0 + 31}" text-anchor="middle" font-size="11" font-weight="700" fill="{oink}">{ost}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_camera_dot_plot(
    rows: list[dict[str, Any]],
    *,
    metric_prefix: str,
    title: str,
    unit: str,
    domain_min: float,
    domain_max: float,
    threshold: float,
    ticks: list[float],
) -> str:
    # Collect all (method, camera, min, mean, max) items
    items: list[tuple[str, str, str, float | None, float | None, float | None]] = []
    for r in rows:
        by_cam = r["photo"]["by_camera"]
        if not by_cam:
            items.append((r["method"], "all", r["photo"]["status"], None, None, None))
            continue
        for cam, stats in sorted(by_cam.items()):
            mean_v = _as_float(stats.get(f"{metric_prefix}_mean"))
            min_v = _as_float(stats.get(f"{metric_prefix}_min"))
            max_v = _as_float(stats.get(f"{metric_prefix}_max"))
            items.append((r["method"], cam, r["photo"]["status"], min_v, mean_v, max_v))

    # Dynamic upper bound if values exceed default domain_max
    vals = [
        v
        for _, _, _, mn, me, mx in items
        for v in (mn, me, mx)
        if v is not None and math.isfinite(v)
    ]
    if metric_prefix == "psnr" and vals:
        d_max = max(domain_max, math.ceil((max(vals) + 4.0) / 5.0) * 5.0)
        d_min = min(domain_min, math.floor(min(vals) / 5.0) * 5.0)
        # Keep tick labels clean
        step = 10.0 if (d_max - d_min) <= 70 else 20.0
        ticks = []
        cur = d_min
        while cur <= d_max + 1e-9:
            ticks.append(round(cur, 1))
            cur += step
    else:
        d_min, d_max = domain_min, domain_max

    raw_lbls = [f"{method} · {cam}" for method, cam, _, _, _, _ in items]
    max_lbl_len = max((len(s) for s in raw_lbls), default=18)
    left = int(max(220, min(420, max_lbl_len * 6.5 + 28)))
    max_lbl_chars = max(28, int((left - 24) / 6.3))
    right = 68
    top = 46
    bottom = 36
    plot_w = 560
    row_h = 24
    width = left + plot_w + right
    height = top + max(len(items), 1) * row_h + bottom

    def sx(v: float) -> float:
        clamped = max(d_min, min(d_max, v))
        if d_max == d_min:
            return left
        return left + (clamped - d_min) / (d_max - d_min) * plot_w

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-label="{html.escape(title)}" xmlns="http://www.w3.org/2000/svg" '
        'style="display:block;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF" rx="6"/>',
        f'<text x="16" y="24" font-size="13" font-weight="600" fill="#14181F">{html.escape(title)}</text>',
        f'<text x="{width - 16}" y="24" text-anchor="end" font-size="11" fill="#64748B">'
        f'Threshold: {threshold:g}{unit}</text>',
    ]

    # Grid & axis ticks
    for tv in ticks:
        if d_min <= tv <= d_max:
            x = sx(tv)
            parts.append(
                f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height - bottom}" stroke="#E2E6EC" stroke-width="1"/>'
            )
            lbl = f"{tv:.0f}" if abs(tv - round(tv)) < 1e-6 else f"{tv:.2f}"
            parts.append(
                f'<text x="{x:.1f}" y="{height - bottom + 17}" text-anchor="middle" font-size="11" fill="#64748B">{lbl}</text>'
            )

    # Threshold vertical dashed line
    tx = sx(threshold)
    parts.append(
        f'<line x1="{tx:.1f}" y1="{top - 4}" x2="{tx:.1f}" y2="{height - bottom}" '
        'stroke="#B3261E" stroke-width="1.5" stroke-dasharray="4 3"/>'
    )
    parts.append(
        f'<text x="{tx:.1f}" y="{top - 8}" text-anchor="middle" font-size="11" font-weight="600" fill="#B3261E">'
        f'min {threshold:g}{unit}</text>'
    )

    # Rows
    for idx, (method, cam, status, mn, me, mx) in enumerate(items):
        cy = top + idx * row_h + row_h / 2
        if idx % 2 == 1:
            parts.append(
                f'<rect x="10" y="{top + idx * row_h}" width="{width - 20}" height="{row_h}" fill="#F7F8FA" rx="3"/>'
            )
        full_lbl = f"{method} · {cam}"
        lbl = _trunc_label(full_lbl, max_lbl_chars)
        parts.append(
            f'<text x="{left - 12}" y="{cy + 4:.1f}" text-anchor="end" font-size="11" fill="#14181F">'
            f'<title>{html.escape(full_lbl)}</title>{html.escape(lbl)}</text>'
        )
        if me is None:
            parts.append(
                f'<text x="{left + 8}" y="{cy + 4:.1f}" font-size="11" fill="#64748B">N/S</text>'
            )
            continue
        color = "#137333" if me >= threshold else "#B3261E"
        if status == "NOT_SCORED":
            color = "#64748B"
        if mn is not None and mx is not None and mx > mn:
            parts.append(
                f'<line x1="{sx(mn):.1f}" y1="{cy:.1f}" x2="{sx(mx):.1f}" y2="{cy:.1f}" '
                f'stroke="{color}" stroke-width="2" opacity="0.45"/>'
            )
            parts.append(f'<circle cx="{sx(mn):.1f}" cy="{cy:.1f}" r="2.6" fill="{color}" opacity="0.7"/>')
            parts.append(f'<circle cx="{sx(mx):.1f}" cy="{cy:.1f}" r="2.6" fill="{color}" opacity="0.7"/>')
        parts.append(
            f'<circle cx="{sx(me):.1f}" cy="{cy:.1f}" r="4.6" fill="{color}" stroke="#FFFFFF" stroke-width="1.2"/>'
        )
        val_txt = f"{me:.1f}" if metric_prefix == "psnr" else f"{me:.3f}"
        parts.append(
            f'<text x="{width - right + 8}" y="{cy + 4:.1f}" font-size="11" fill="{color}" font-weight="600">{val_txt}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_error_panel(
    rows: list[dict[str, Any]],
    *,
    title: str,
    extractor: Any,
    threshold: float,
    unit: str = "mm",
) -> str:
    # Symlog-like smooth mapping: log10(1 + max(0, v)) so both 0.1 mm and 350 mm stay readable.
    values = [extractor(r) for r in rows]
    valid_vals = [v for v in values if v is not None and math.isfinite(v) and v >= 0.0]
    raw_max = max(valid_vals + [threshold * 1.5, 10.0])
    # Choose nice upper bound.
    nice_caps = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
    d_max = next((float(c) for c in nice_caps if c >= raw_max), raw_max * 1.2)

    def map_v(v: float) -> float:
        return math.log10(1.0 + max(0.0, v))

    max_m = map_v(d_max)
    left = 185
    right = 76
    top = 44
    bottom = 32
    plot_w = 220
    row_h = 26
    width = left + plot_w + right
    height = top + max(len(rows), 1) * row_h + bottom

    def sx(v: float) -> float:
        if max_m <= 0:
            return left
        return left + (map_v(min(v, d_max)) / max_m) * plot_w

    tick_candidates = [0, 1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000]
    ticks = [float(t) for t in tick_candidates if t <= d_max]
    # Keep tick labels spaced cleanly
    shown_ticks: list[float] = []
    last_x = -999.0
    for tv in ticks:
        x = sx(tv)
        if x - last_x >= 34.0:
            shown_ticks.append(tv)
            last_x = x

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-label="{html.escape(title)}" xmlns="http://www.w3.org/2000/svg" '
        'style="display:block;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF" rx="6" stroke="#E2E6EC" stroke-width="1"/>',
        f'<text x="14" y="23" font-size="12" font-weight="600" fill="#14181F">{html.escape(title)}</text>',
        f'<text x="{width - 12}" y="23" text-anchor="end" font-size="11" fill="#64748B">log1p · max {threshold:g} {unit}</text>',
    ]

    for tv in shown_ticks:
        x = sx(tv)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height - bottom}" stroke="#E2E6EC" stroke-width="1"/>'
        )
        lbl = f"{tv:.0f}"
        parts.append(
            f'<text x="{x:.1f}" y="{height - bottom + 16}" text-anchor="middle" font-size="11" fill="#64748B">{lbl}</text>'
        )

    tx = sx(threshold)
    parts.append(
        f'<line x1="{tx:.1f}" y1="{top - 4}" x2="{tx:.1f}" y2="{height - bottom}" '
        'stroke="#B3261E" stroke-width="1.5" stroke-dasharray="4 3"/>'
    )

    for idx, (r, v) in enumerate(zip(rows, values)):
        cy = top + idx * row_h + row_h / 2
        if idx % 2 == 1:
            parts.append(
                f'<rect x="6" y="{top + idx * row_h}" width="{width - 12}" height="{row_h}" fill="#F7F8FA" rx="3"/>'
            )
        m_label = r["method"] if len(r["method"]) <= 24 else r["method"][:22] + "…"
        parts.append(
            f'<text x="{left - 10}" y="{cy + 4:.1f}" text-anchor="end" font-size="11" fill="#14181F">'
            f'{html.escape(m_label)}</text>'
        )
        if v is None:
            parts.append(f'<text x="{left + 6}" y="{cy + 4:.1f}" font-size="11" fill="#64748B">N/S</text>')
            continue
        ok = v <= threshold
        color = "#137333" if ok else "#B3261E"
        bx_end = sx(v)
        bar_w = 0.0 if v <= 0.0 else max(2.0, bx_end - left)
        if bar_w > 0.0:
            parts.append(
                f'<rect x="{left}" y="{cy - 6:.1f}" width="{bar_w:.1f}" height="12" rx="2.5" fill="{color}" opacity="0.82"/>'
            )
        else:
            parts.append(
                f'<circle cx="{left:.1f}" cy="{cy:.1f}" r="3.5" fill="{color}"/>'
            )
        lbl = f"{v:.1f}" if v >= 1.0 else f"{v:.2f}"
        parts.append(
            f'<text x="{width - right + 8}" y="{cy + 4:.1f}" font-size="11" font-weight="600" fill="{color}">{lbl}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _render_html(summary: dict[str, Any]) -> str:
    rows = summary["rows"]
    c = summary["counts"]
    thr = summary["chart_thresholds"]
    profile_note = summary.get("active_profile") or "gold_v1 (default ref)"

    matrix_svg = _svg_status_matrix(rows)
    psnr_svg = _svg_camera_dot_plot(
        rows,
        metric_prefix="psnr",
        title="Per-Camera PSNR (dB) — mean dot with min–max range",
        unit=" dB",
        domain_min=0.0,
        domain_max=50.0,
        threshold=thr["psnr_min_db"],
        ticks=[0, 10, 20, 30, 40, 50],
    )
    ssim_svg = _svg_camera_dot_plot(
        rows,
        metric_prefix="ssim",
        title="Per-Camera SSIM — mean dot with min–max range",
        unit="",
        domain_min=0.0,
        domain_max=1.0,
        threshold=thr["ssim_min"],
        ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    )

    depth_svg = _svg_error_panel(
        rows,
        title="Geometry · Depth MAE (mm)",
        extractor=lambda r: r["geometry"]["depth_mae_mm"],
        threshold=thr["depth_mae_mm"],
    )
    plane_svg = _svg_error_panel(
        rows,
        title="Geometry · Plane Height Error (mm)",
        extractor=lambda r: r["geometry"]["plane_height_err_mm"],
        threshold=thr["plane_height_err_mm"],
    )
    eef_svg = _svg_error_panel(
        rows,
        title="Replay · EEF RMSE (mm)",
        extractor=lambda r: r["replay"]["eef_rmse_mm"],
        threshold=thr["eef_rmse_mm"],
    )
    settle_svg = _svg_error_panel(
        rows,
        title="Replay · Max Settle Shift (mm)",
        extractor=lambda r: r["replay"]["max_settle_shift_mm"],
        threshold=thr["max_settle_shift_mm"],
    )

    def _pill(status: str) -> str:
        fill, ink, border = _STATUS_COLORS.get(status, _STATUS_COLORS["NOT_SCORED"])
        return (
            f'<span class="pill" style="background:{fill};color:{ink};border-color:{border};">'
            f"{html.escape(status)}</span>"
        )

    integrity_rows_html: list[str] = []
    for r in rows:
        schema_txt = "N/A" if r["schema_ok"] is None else ("OK" if r["schema_ok"] else "FAIL")
        man_txt = (
            "N/A"
            if r["manifest_ok"] is None
            else (
                f"OK ({r['manifest_checked']}/{r['manifest_expected']})"
                if r["manifest_ok"] and r["manifest_checked"] is not None and r["manifest_expected"] is not None
                else ("OK" if r["manifest_ok"] else f"FAIL ({r['manifest_mismatch_count']} mismatch)")
            )
        )
        leak_txt = (
            "N/A"
            if r["leakage_ok"] is None
            else ("OK" if r["leakage_ok"] else f"FAIL ({r['leakage_overlap_count'] or 'overlap'})")
        )
        top_reasons = (
            "<br>".join(f'<span class="mono">{html.escape(x)}</span>' for x in r["failure_reasons"])
            if r["failure_reasons"]
            else '<span class="muted">None</span>'
        )
        tf_items: list[str] = []
        for tname in ("photo", "geometry", "replay", "policy"):
            for msg in r["track_failures"].get(tname, []):
                tf_items.append(
                    f'<div><span class="tag">{tname}</span> '
                    f'<span class="mono">{html.escape(msg)}</span></div>'
                )
        tf_html = "".join(tf_items) if tf_items else '<span class="muted">None</span>'

        man_cls = "ok-text" if r["manifest_ok"] is True else ("fail-text" if r["manifest_ok"] is False else "muted")
        leak_cls = "ok-text" if r["leakage_ok"] is True else ("fail-text" if r["leakage_ok"] is False else "muted")
        sch_cls = "ok-text" if r["schema_ok"] is True else ("fail-text" if r["schema_ok"] is False else "muted")

        integrity_rows_html.append(
            "<tr>"
            f'<td><div class="m-name">{html.escape(r["method"])}</div>'
            f'<div class="muted small">{html.escape(r["task_id"])} · {html.escape(r["schema"])}</div></td>'
            f"<td>{_pill(r['status'])}</td>"
            f'<td class="{sch_cls} mono">{html.escape(schema_txt)}</td>'
            f'<td class="{man_cls} mono">{html.escape(man_txt)}</td>'
            f'<td class="{leak_cls} mono">{html.escape(leak_txt)}</td>'
            f"<td>{tf_html}</td>"
            f"<td>{top_reasons}</td>"
            "</tr>"
        )

    policy_rows_html: list[str] = []
    for r in rows:
        pl = r["policy"]
        pair_txt = (
            f"{pl['pairwise_ranking_agree']}/{pl['pairwise_ranking_total']}"
            if pl["pairwise_ranking_agree"] is not None and pl["pairwise_ranking_total"] is not None
            else "N/S"
        )
        policy_rows_html.append(
            "<tr>"
            f'<td class="m-name">{html.escape(r["method"])}</td>'
            f"<td>{_pill(pl['status'])}</td>"
            f'<td class="num mono">{_fmt_num(pl["real_mean_rate"], 3)}</td>'
            f'<td class="num mono">{_fmt_num(pl["sim_mean_rate"], 3)}</td>'
            f'<td class="num mono">{_fmt_num(pl["mean_abs_rate_error"], 3)}</td>'
            f'<td class="num mono">{html.escape(pair_txt)}</td>'
            f'<td class="num mono">{_fmt_num(pl["spearman_rho"], 3)}</td>'
            f'<td class="num mono">{_fmt_num(pl["kendall_tau"], 3)}</td>'
            f'<td class="num mono">{pl["perturbation_ranking_flips"] if pl["perturbation_ranking_flips"] is not None else "N/S"}</td>'
            "</tr>"
        )

    title_esc = html.escape(summary["title"])
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_esc}</title>
<style>
  :root {{
    --bg: #F7F8FA;
    --surface: #FFFFFF;
    --ink: #14181F;
    --muted: #5F6B7A;
    --line: #E2E6EC;
    --pass: #137333;
    --fail: #B3261E;
    --partial: #9A6700;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 32px 24px 64px;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  header {{
    border-bottom: 1px solid var(--line);
    padding-bottom: 18px;
    margin-bottom: 24px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
  }}
  h1 {{ margin: 0 0 6px; font-size: 24px; font-weight: 700; letter-spacing: -0.02em; }}
  .subtitle {{ margin: 0; color: var(--muted); font-size: 13px; }}
  .kpis {{ display: flex; gap: 10px; flex-wrap: wrap; }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 8px 14px;
    min-width: 88px;
    text-align: center;
  }}
  .kpi .v {{ font-size: 19px; font-weight: 700; line-height: 1.2; }}
  .kpi .l {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi.pass .v {{ color: var(--pass); }}
  .kpi.fail .v {{ color: var(--fail); }}
  .kpi.partial .v {{ color: var(--partial); }}
  section {{
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 20px 22px;
    margin-bottom: 20px;
  }}
  h2 {{
    margin: 0 0 4px;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }}
  .sec-note {{ margin: 0 0 14px; font-size: 12px; color: var(--muted); }}
  .grid-2 {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
  }}
  @media (max-width: 900px) {{
    .grid-2 {{ grid-template-columns: 1fr; }}
  }}
  .chart-stack {{ display: flex; flex-direction: column; gap: 14px; }}
  .svg-frame {{
    border: 1px solid var(--line);
    border-radius: 6px;
    overflow-x: auto;
    background: #FFFFFF;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }}
  th, td {{
    padding: 9px 10px;
    border-bottom: 1px solid var(--line);
    vertical-align: top;
    text-align: left;
  }}
  th {{
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    background: #F7F8FA;
  }}
  tr:last-child td {{ border-bottom: none; }}
  .num {{ text-align: right; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11.5px; }}
  .m-name {{ font-weight: 600; color: var(--ink); }}
  .muted {{ color: var(--muted); }}
  .small {{ font-size: 11px; }}
  .ok-text {{ color: var(--pass); font-weight: 600; }}
  .fail-text {{ color: var(--fail); font-weight: 600; }}
  .pill {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid transparent;
    font-size: 11px;
    font-weight: 700;
    white-space: nowrap;
  }}
  .tag {{
    display: inline-block;
    padding: 1px 5px;
    border-radius: 3px;
    background: #EEF1F4;
    color: #334155;
    font-size: 10.5px;
    font-weight: 600;
    margin-right: 4px;
    text-transform: uppercase;
  }}
  .table-scroll {{ overflow-x: auto; }}
  footer {{
    margin-top: 24px;
    font-size: 11.5px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>{title_esc}</h1>
      <p class="subtitle">
        Real2Sim Benchmark v1.0 &middot; Reference thresholds: <span class="mono">{html.escape(profile_note)}</span>
        &middot; All four tracks kept strictly separate (no composite score).
      </p>
    </div>
    <div class="kpis">
      <div class="kpi"><div class="v">{c["total"]}</div><div class="l">Total</div></div>
      <div class="kpi pass"><div class="v">{c["PASS"]}</div><div class="l">PASS</div></div>
      <div class="kpi fail"><div class="v">{c["FAIL"]}</div><div class="l">FAIL</div></div>
      <div class="kpi partial"><div class="v">{c["PARTIAL"]}</div><div class="l">PARTIAL</div></div>
      <div class="kpi"><div class="v">{c["NOT_SCORED"]}</div><div class="l">NOT_SCORED</div></div>
    </div>
  </header>

  <section>
    <h2>1. Four-Track Status &amp; Coverage Matrix</h2>
    <p class="sec-note">Coverage bars show exact evaluated denominators (frames for Photo, masks for Geometry, steps for Replay, policy pairs for Policy).</p>
    <div class="svg-frame">{matrix_svg}</div>
  </section>

  <section>
    <h2>2. Per-Camera Photometric Dot-Range Plot</h2>
    <p class="sec-note">Solid dots show per-camera mean; whiskers span min to max across held-out frames. Dashed red line marks the active threshold floor.</p>
    <div class="chart-stack">
      <div class="svg-frame">{psnr_svg}</div>
      <div class="svg-frame">{ssim_svg}</div>
    </div>
  </section>

  <section>
    <h2>3. Geometry &amp; Replay Error Panels</h2>
    <p class="sec-note">Errors plotted on a <span class="mono">log10(1 + x)</span> millimeter scale so sub-millimeter precision and 350+ mm failures remain simultaneously legible. Unmeasured metrics are explicitly marked <span class="mono">N/S</span>.</p>
    <div class="grid-2">
      <div>{depth_svg}</div>
      <div>{plane_svg}</div>
      <div>{eef_svg}</div>
      <div>{settle_svg}</div>
    </div>
  </section>

  <section>
    <h2>4. Policy Ranking Agreement</h2>
    <p class="sec-note">Evaluated against frozen real-world trial outcomes (<span class="mono">hidden/policy/real_eval.json</span>).</p>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Method</th>
            <th>Status</th>
            <th class="num">Real Rate</th>
            <th class="num">Sim Rate</th>
            <th class="num">|Rate Err|</th>
            <th class="num">Pairwise</th>
            <th class="num">Spearman</th>
            <th class="num">Kendall</th>
            <th class="num">Perturb Flips</th>
          </tr>
        </thead>
        <tbody>
          {"".join(policy_rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>5. Integrity &amp; Failure Reasons</h2>
    <p class="sec-note">Schema validation, SHA-256 manifest verification, visible/hidden leakage checks, and exact threshold failures.</p>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Method / Task</th>
            <th>Overall</th>
            <th>Schema</th>
            <th>Manifest SHA-256</th>
            <th>Leakage</th>
            <th>Track Threshold Failures</th>
            <th>Top-Level Failure Reasons</th>
          </tr>
        </thead>
        <tbody>
          {"".join(integrity_rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <footer>
    <span>Schema: <span class="mono">real2sim-benchmark/report/1.0</span></span>
    <span>Self-contained HTML &middot; zero external dependencies</span>
  </footer>
</div>
</body>
</html>
"""


def build_comparison_report(
    result_paths: list[Path],
    *,
    out_json: Path | None = None,
    out_md: Path | None = None,
    out_html: Path | None = None,
    title: str = "Real2Sim Benchmark Comparison",
) -> dict[str, Any]:
    """Build JSON, Markdown, and standalone HTML comparison reports from result JSON files.

    Keeps photo, geometry, replay, and policy tracks strictly separate (no merged score).
    Supports both v1.0 and legacy v0.2 result JSON payloads.
    """
    rows: list[dict[str, Any]] = []
    for raw_p in result_paths:
        p = Path(raw_p)
        data = _load_json(p)
        rows.append(_extract_row(p, data))

    active_profile = next((r["profile"] for r in rows if r["profile"]), None)
    chart_thresholds = _resolve_thresholds(active_profile)

    counts = {
        "total": len(rows),
        "PASS": sum(1 for r in rows if r["status"] == "PASS"),
        "FAIL": sum(1 for r in rows if r["status"] == "FAIL"),
        "PARTIAL": sum(1 for r in rows if r["status"] == "PARTIAL"),
        "NOT_SCORED": sum(1 for r in rows if r["status"] == "NOT_SCORED"),
    }

    summary: dict[str, Any] = {
        "schema": "real2sim-benchmark/report/1.0",
        "title": title,
        "active_profile": active_profile,
        "chart_thresholds": chart_thresholds,
        "counts": counts,
        "composite_score": None,
        "rows": rows,
    }

    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if out_md is not None:
        out_md = Path(out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(_render_markdown(summary), encoding="utf-8")

    if out_html is not None:
        out_html = Path(out_html)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(_render_html(summary), encoding="utf-8")

    return summary
