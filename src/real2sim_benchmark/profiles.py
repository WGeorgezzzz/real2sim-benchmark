from __future__ import annotations

import copy
from typing import Any

DEFAULT_PROFILE = "gold_v1"

_GOLD_V1_PHOTO: dict[str, Any] = {
    "min_psnr_db": 18.0,
    "min_ssim": 0.70,
    "max_lpips": 0.35,
    "require_ssim": True,
}

_GOLD_V1_GEOMETRY: dict[str, Any] = {
    "min_mask_iou": 0.60,
    "min_worst_mask_iou": 0.40,
    "max_depth_mae_mm": 50.0,
    "max_chamfer_mm": 25.0,
    "max_plane_height_err_mm": 20.0,
    "max_plane_normal_err_deg": 5.0,
    "max_pose_trans_err_mm": 30.0,
    "max_pose_rot_err_deg": 15.0,
    "max_reproj_err_px": 8.0,
}

_GOLD_V1_REPLAY: dict[str, Any] = {
    "max_eef_rmse_mm": 30.0,
    "max_object_rmse_mm": 50.0,
    "max_final_object_err_mm": 50.0,
    "min_grasp_hold_fraction": 0.80,
    "max_release_err_mm": 50.0,
    "max_counterfactual_hold_fraction": 0.25,
    "max_first_contact_step_err": 5,
    "min_contact_order_agreement": 0.80,
    "max_settle_shift_mm": 25.0,
    "max_settle_tilt_deg": 10.0,
    "max_initial_penetration_mm": 10.0,
}

_GOLD_V1_POLICY: dict[str, Any] = {
    "max_abs_rate_error": 0.15,
    "min_pairwise_ranking_agreement": 0.75,
    "min_spearman_rho": 0.70,
    "max_perturbation_ranking_flips": 1,
}

THRESHOLD_PROFILES: dict[str, dict[str, dict[str, Any]]] = {
    "gold_v1": {
        "photo": copy.deepcopy(_GOLD_V1_PHOTO),
        "geometry": copy.deepcopy(_GOLD_V1_GEOMETRY),
        "replay": copy.deepcopy(_GOLD_V1_REPLAY),
        "policy": copy.deepcopy(_GOLD_V1_POLICY),
    },
    "strict_photo": {
        "photo": {
            "min_psnr_db": 24.0,
            "min_ssim": 0.85,
            "max_lpips": 0.20,
            "require_ssim": True,
        },
        "geometry": copy.deepcopy(_GOLD_V1_GEOMETRY),
        "replay": copy.deepcopy(_GOLD_V1_REPLAY),
        "policy": copy.deepcopy(_GOLD_V1_POLICY),
    },
    "embodied_replay": {
        "photo": {
            "min_psnr_db": 12.0,
            "min_ssim": 0.50,
            "max_lpips": 0.55,
            "require_ssim": True,
        },
        "geometry": {
            "min_mask_iou": 0.50,
            "min_worst_mask_iou": 0.30,
            "max_depth_mae_mm": 80.0,
            "max_chamfer_mm": 40.0,
            "max_plane_height_err_mm": 30.0,
            "max_plane_normal_err_deg": 8.0,
            "max_pose_trans_err_mm": 50.0,
            "max_pose_rot_err_deg": 25.0,
            "max_reproj_err_px": 12.0,
        },
        "replay": copy.deepcopy(_GOLD_V1_REPLAY),
        "policy": copy.deepcopy(_GOLD_V1_POLICY),
    },
    "embodiment_free": {
        "photo": copy.deepcopy(_GOLD_V1_PHOTO),
        "geometry": copy.deepcopy(_GOLD_V1_GEOMETRY),
        "replay": {
            "max_settle_shift_mm": 25.0,
            "max_settle_tilt_deg": 10.0,
            "max_initial_penetration_mm": 10.0,
        },
        "policy": {},
    },
    "diagnostic_only": {
        "photo": {},
        "geometry": {},
        "replay": {},
        "policy": {},
    },
}


def resolve_thresholds(
    task: dict[str, Any],
    profile_override: str | None = None,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Resolve active threshold profile name and merged per-track thresholds."""
    if profile_override is not None:
        profile_name = profile_override
    else:
        profile_name = task.get("threshold_profile") or DEFAULT_PROFILE

    if profile_name not in THRESHOLD_PROFILES:
        valid = ", ".join(sorted(THRESHOLD_PROFILES))
        raise ValueError(f"Unknown threshold profile {profile_name!r}. Valid profiles: {valid}")

    resolved = copy.deepcopy(THRESHOLD_PROFILES[profile_name])

    if profile_override == "diagnostic_only":
        return profile_name, {"photo": {}, "geometry": {}, "replay": {}, "policy": {}}

    task_overrides = task.get("thresholds")
    if isinstance(task_overrides, dict):
        for track in ("photo", "geometry", "replay", "policy"):
            track_ov = task_overrides.get(track)
            if isinstance(track_ov, dict):
                resolved[track].update(track_ov)

    return profile_name, resolved
