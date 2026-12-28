from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np


def _quat_geodesic_deg(q0_wxyz: np.ndarray, q1_wxyz: np.ndarray) -> float:
    q0 = np.asarray(q0_wxyz, dtype=np.float64)
    q1 = np.asarray(q1_wxyz, dtype=np.float64)
    n0 = float(np.linalg.norm(q0))
    n1 = float(np.linalg.norm(q1))
    if n0 == 0.0 or n1 == 0.0 or not (math.isfinite(n0) and math.isfinite(n1)):
        return float("nan")
    q0 = q0 / n0
    q1 = q1 / n1
    # q_rel = q0^{-1} * q1, where q0^{-1} = (w, -x, -y, -z)
    w0, x0, y0, z0 = q0
    w1, x1, y1, z1 = q1
    w = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
    vx = w0 * x1 - x0 * w1 - y0 * z1 + z0 * y1
    vy = w0 * y1 + x0 * z1 - y0 * w1 - z0 * x1
    vz = w0 * z1 - x0 * y1 + y0 * x1 - z0 * w1
    vnorm = math.sqrt(vx * vx + vy * vy + vz * vz)
    angle_rad = 2.0 * math.atan2(vnorm, abs(w))
    return float(math.degrees(angle_rad))


def run_mujoco_scene_probe(xml_path: str | Path, *, settle_seconds: float = 3.0) -> dict[str, Any]:
    """Run a headless MuJoCo gravity-settle and initial-penetration probe on an MJCF XML."""
    xml_p = Path(xml_path)
    try:
        import mujoco  # type: ignore[import-not-found]
    except ImportError:
        return {
            "available": False,
            "ok": None,
            "reason": "mujoco_not_installed",
            "xml_path": str(xml_p),
            "free_body_count": 0,
            "sim_seconds": 0.0,
            "all_finite": None,
            "max_initial_penetration_mm": None,
            "max_settle_shift_mm": None,
            "max_settle_tilt_deg": None,
            "floating_objects": 0,
            "bodies": [],
        }

    if not xml_p.is_file():
        return {
            "available": True,
            "ok": False,
            "reason": "xml_missing",
            "xml_path": str(xml_p),
            "free_body_count": 0,
            "sim_seconds": 0.0,
            "all_finite": False,
            "max_initial_penetration_mm": None,
            "max_settle_shift_mm": None,
            "max_settle_tilt_deg": None,
            "floating_objects": 0,
            "bodies": [],
        }

    try:
        model = mujoco.MjModel.from_xml_path(str(xml_p))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
    except Exception as exc:
        return {
            "available": True,
            "ok": False,
            "reason": "mjcf_load_error",
            "error": str(exc),
            "xml_path": str(xml_p),
            "free_body_count": 0,
            "sim_seconds": 0.0,
            "all_finite": False,
            "max_initial_penetration_mm": None,
            "max_settle_shift_mm": None,
            "max_settle_tilt_deg": None,
            "floating_objects": 0,
            "bodies": [],
        }

    max_pen_m = 0.0
    for i in range(int(data.ncon)):
        pen = -float(data.contact[i].dist)
        if pen > max_pen_m:
            max_pen_m = pen
    max_initial_penetration_mm = float(max(0.0, max_pen_m) * 1000.0)

    tracked: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    for j in range(int(model.njnt)):
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            qpos_adr = int(model.jnt_qposadr[j])
            body_id = int(model.jnt_bodyid[j])
            body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
            p0 = np.array(data.qpos[qpos_adr : qpos_adr + 3], dtype=np.float64, copy=True)
            q0 = np.array(data.qpos[qpos_adr + 3 : qpos_adr + 7], dtype=np.float64, copy=True)
            tracked.append((body_name, qpos_adr, p0, q0))

    dt = float(model.opt.timestep) if float(model.opt.timestep) > 0.0 else 0.002
    target_steps = int(round(max(0.0, float(settle_seconds)) / dt))
    n_steps = min(10000, max(0, target_steps))

    steps_run = 0
    all_finite = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
    if all_finite:
        for _ in range(n_steps):
            mujoco.mj_step(model, data)
            steps_run += 1
            if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                all_finite = False
                break

    sim_seconds = float(steps_run * dt)

    bodies: list[dict[str, Any]] = []
    max_shift_mm = 0.0
    max_tilt_deg = 0.0
    floating_objects = 0
    for body_name, qpos_adr, p0, q0 in tracked:
        p1 = np.array(data.qpos[qpos_adr : qpos_adr + 3], dtype=np.float64, copy=True)
        q1 = np.array(data.qpos[qpos_adr + 3 : qpos_adr + 7], dtype=np.float64, copy=True)
        shift_mm = float(np.linalg.norm(p1 - p0) * 1000.0) if np.all(np.isfinite(p1)) else float("inf")
        vertical_drop_mm = float((p0[2] - p1[2]) * 1000.0) if np.all(np.isfinite(p1)) else float("inf")
        tilt_deg = _quat_geodesic_deg(q0, q1) if np.all(np.isfinite(q1)) else float("inf")
        is_floating = bool(math.isfinite(vertical_drop_mm) and vertical_drop_mm > 20.0)
        if is_floating:
            floating_objects += 1
        if math.isfinite(shift_mm) and shift_mm > max_shift_mm:
            max_shift_mm = shift_mm
        elif not math.isfinite(shift_mm):
            max_shift_mm = float("inf")
        if math.isfinite(tilt_deg) and tilt_deg > max_tilt_deg:
            max_tilt_deg = tilt_deg
        elif not math.isfinite(tilt_deg):
            max_tilt_deg = float("inf")
        bodies.append(
            {
                "name": body_name,
                "initial_pos_m": [float(v) for v in p0],
                "final_pos_m": [float(v) for v in p1],
                "shift_mm": None if not math.isfinite(shift_mm) else shift_mm,
                "vertical_drop_mm": None if not math.isfinite(vertical_drop_mm) else vertical_drop_mm,
                "tilt_deg": None if not math.isfinite(tilt_deg) else tilt_deg,
                "floating": is_floating,
            }
        )

    return {
        "available": True,
        "ok": bool(all_finite and floating_objects == 0),
        "xml_path": str(xml_p),
        "free_body_count": len(tracked),
        "sim_seconds": sim_seconds,
        "all_finite": all_finite,
        "max_initial_penetration_mm": max_initial_penetration_mm,
        "max_settle_shift_mm": None if not math.isfinite(max_shift_mm) else max_shift_mm,
        "max_settle_tilt_deg": None if not math.isfinite(max_tilt_deg) else max_tilt_deg,
        "floating_objects": floating_objects,
        "bodies": bodies,
    }
