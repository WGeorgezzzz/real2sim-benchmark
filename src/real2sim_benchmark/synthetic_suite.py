from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .integrity import sha256_file
from .report import build_comparison_report
from .scorer import score_task

_IMG_W = 64
_IMG_H = 48

_VISIBLE_FRAMES = ("cam0_0001.png", "cam0_0002.png", "cam1_0001.png", "cam1_0002.png")
_HIDDEN_FRAMES = (
    "cam0_0000.png",
    "cam0_0005.png",
    "cam0_0010.png",
    "cam1_0000.png",
    "cam1_0005.png",
    "cam1_0010.png",
)

_POLICY_IDS = ("p_weak", "p_mid_low", "p_mid_high", "p_strong")
_REAL_COUNTS = (4, 9, 14, 18)  # out of 20 -> [0.20, 0.45, 0.70, 0.90]
_TRIALS_PER_POLICY = 20

_STABLE_MJCF = """<mujoco model="synthetic_golden_stable">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 0" size="1.0 1.0 0.05" friction="0.8 0.005 0.0001"/>
    <body name="cup" pos="0.25 0.05 0.05">
      <freejoint name="cup_free"/>
      <geom name="cup_geom" type="box" size="0.04 0.04 0.05" mass="0.25" friction="0.8 0.005 0.0001"/>
    </body>
    <body name="bowl" pos="-0.15 -0.10 0.04">
      <freejoint name="bowl_free"/>
      <geom name="bowl_geom" type="box" size="0.06 0.06 0.04" mass="0.35" friction="0.8 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
"""

_FLOATING_MJCF = """<mujoco model="synthetic_golden_floating">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 0" size="1.0 1.0 0.05" friction="0.8 0.005 0.0001"/>
    <body name="cup" pos="0.25 0.05 0.40">
      <freejoint name="cup_free"/>
      <geom name="cup_geom" type="box" size="0.04 0.04 0.05" mass="0.25" friction="0.8 0.005 0.0001"/>
    </body>
    <body name="bowl" pos="-0.15 -0.10 0.04">
      <freejoint name="bowl_free"/>
      <geom name="bowl_geom" type="box" size="0.06 0.06 0.04" mass="0.35" friction="0.8 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
"""


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").save(path)


def _write_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(path)


def _write_depth_npy(path: Path, depth_m: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, depth_m.astype(np.float32))


def _render_frame(
    *,
    cam_idx: int,
    step_idx: int,
    is_visible: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a rich textured tabletop RGB frame, foreground binary mask, and metric depth map."""
    yy, xx = np.mgrid[0:_IMG_H, 0:_IMG_W].astype(np.float32)
    xn = xx / float(_IMG_W - 1)
    yn = yy / float(_IMG_H - 1)

    # Smooth wood/tabletop gradient + multi-frequency sine texture so SSIM is well-defined.
    phase = (1.7 if is_visible else 0.0) + cam_idx * 0.9 + step_idx * 0.12
    grain = 0.5 + 0.5 * np.sin(2.0 * math.pi * (xn * 3.5 + yn * 1.4) + phase)
    ripple = 0.5 + 0.5 * np.cos(2.0 * math.pi * (yn * 4.2 - xn * 0.8) + phase * 0.7)

    if is_visible:
        # Distinct cool slate palette for visible frames to prevent accidental hash/pixel overlap.
        r = 72.0 + 70.0 * xn + 28.0 * grain + (12.0 if cam_idx == 1 else 0.0)
        g = 96.0 + 68.0 * yn + 24.0 * ripple
        b = 135.0 + 65.0 * (1.0 - xn) + 22.0 * grain
        cx = 16.0 + (step_idx % 3) * 14.0 + cam_idx * 6.0
        cy = 15.0 + cam_idx * 10.0
        obj_color = np.array([225.0, 145.0, 50.0], dtype=np.float32)
    else:
        # Warm studio tabletop palette for hidden held-out frames.
        r = 128.0 + 58.0 * xn + 30.0 * grain + (18.0 if cam_idx == 1 else 0.0)
        g = 112.0 + 52.0 * yn + 26.0 * ripple
        b = 88.0 + 50.0 * (1.0 - yn) + 24.0 * grain
        cx = 18.0 + step_idx * 3.0 + cam_idx * 4.0
        cy = 24.0 + cam_idx * 3.0 - (step_idx - 5.0) * 0.35
        obj_color = np.array([38.0 + cam_idx * 15.0, 158.0, 214.0 - cam_idx * 18.0], dtype=np.float32)

    img = np.stack([r, g, b], axis=-1)

    # Secondary textured landmark rectangle in upper background for strong spatial structure.
    bx0 = 6 + (2 if cam_idx == 1 else 0) + (18 if is_visible else 0)
    by0 = 6 + (22 if is_visible else 0)
    img[by0 : by0 + 8, bx0 : bx0 + 12, 0] = 65.0 + 120.0 * xn[by0 : by0 + 8, bx0 : bx0 + 12]
    img[by0 : by0 + 8, bx0 : bx0 + 12, 1] = 175.0 - 80.0 * yn[by0 : by0 + 8, bx0 : bx0 + 12]
    img[by0 : by0 + 8, bx0 : bx0 + 12, 2] = 95.0 + 60.0 * grain[by0 : by0 + 8, bx0 : bx0 + 12]

    # Moving circular foreground object with smooth shading.
    radius = 8.5 if not is_visible else 7.0
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    mask = dist2 <= (radius**2)
    shade = np.clip(1.15 - 0.55 * np.sqrt(np.maximum(dist2, 0.0)) / radius, 0.45, 1.15)
    for c in range(3):
        ch = img[:, :, c]
        ch[mask] = obj_color[c] * shade[mask]
        img[:, :, c] = ch

    # Subtle checkerboard border strip so high-frequency edges exist.
    checker = (((xx // 4).astype(int) + (yy // 4).astype(int)) % 2) == 0
    strip = yy >= (_IMG_H - 6)
    img[strip & checker] *= 0.80
    img[strip & (~checker)] = np.minimum(img[strip & (~checker)] * 1.12 + 12.0, 255.0)

    # Smooth metric depth in [0.80 m, 1.60 m], foreground closer.
    depth = 1.15 + 0.35 * (1.0 - yn) + 0.08 * xn + (0.04 if cam_idx == 1 else 0.0)
    depth = np.where(mask, 0.88 + 0.04 * (dist2 / (radius**2)) + 0.01 * cam_idx, depth)
    depth = np.clip(depth, 0.80, 1.60).astype(np.float32)

    return np.clip(img, 0, 255).astype(np.uint8), mask.astype(bool), depth


def _make_binary_trials(k: int, n: int, rng: np.random.Generator) -> list[int]:
    arr = np.zeros(n, dtype=int)
    arr[:k] = 1
    rng.shuffle(arr)
    return [int(x) for x in arr.tolist()]


def _shift_mask(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_y0 = max(0, dy)
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    dst_x0 = max(0, dx)
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    if src_y1 > src_y0 and src_x1 > src_x0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]
    return out


def _quat_mul_z(quat_wxyz: list[float], deg_z: float) -> list[float]:
    half = math.radians(deg_z) * 0.5
    dw, dz = math.cos(half), math.sin(half)
    w, x, y, z = quat_wxyz
    nw = w * dw - z * dz
    nx = x * dw - y * dz
    ny = y * dw + x * dz
    nz = z * dw + w * dz
    norm = math.sqrt(nw * nw + nx * nx + ny * ny + nz * nz)
    return [nw / norm, nx / norm, ny / norm, nz / norm]


def _build_task_fixture(task_dir: Path, rng: np.random.Generator) -> dict[str, Any]:
    task_dir.mkdir(parents=True, exist_ok=True)

    # 1. Visible photos (4 distinct frames).
    for name in _VISIBLE_FRAMES:
        cam_idx = int(name[3])
        step_idx = int(name.split("_")[1].split(".")[0])
        rgb, _, _ = _render_frame(cam_idx=cam_idx, step_idx=step_idx, is_visible=True)
        _write_rgb(task_dir / "visible" / "photo" / name, rgb)

    # 2. Hidden held-out photos, masks, and metric depth maps (6 frames).
    hidden_frames: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name in _HIDDEN_FRAMES:
        cam_idx = int(name[3])
        step_idx = int(name.split("_")[1].split(".")[0])
        rgb, mask, depth = _render_frame(cam_idx=cam_idx, step_idx=step_idx, is_visible=False)
        _write_rgb(task_dir / "hidden" / "photo" / name, rgb)
        _write_mask(task_dir / "hidden" / "masks" / name, mask)
        stem = Path(name).stem
        _write_depth_npy(task_dir / "hidden" / "depth" / f"{stem}.npy", depth)
        hidden_frames[name] = (rgb, mask, depth)

    # 3. Geometry references: points, planes, poses.
    pts_table = np.column_stack(
        [
            rng.uniform(-0.45, 0.45, size=350),
            rng.uniform(-0.35, 0.35, size=350),
            rng.normal(0.0, 0.001, size=350),
        ]
    )
    pts_obj = np.column_stack(
        [
            rng.normal(0.25, 0.03, size=150),
            rng.normal(0.05, 0.03, size=150),
            rng.uniform(0.0, 0.10, size=150),
        ]
    )
    points = np.vstack([pts_table, pts_obj]).astype(np.float32)
    geom_ref_dir = task_dir / "hidden" / "geometry"
    geom_ref_dir.mkdir(parents=True, exist_ok=True)
    np.save(geom_ref_dir / "points.npy", points)

    planes = {"support_z_m": 0.0, "normal": [0.0, 0.0, 1.0]}
    _write_json(geom_ref_dir / "planes.json", planes)

    poses = {
        "objects": [
            {"id": "cup", "pos": [0.25, 0.05, 0.05], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]},
            {"id": "bowl", "pos": [-0.15, -0.10, 0.04], "quat_wxyz": _quat_mul_z([1.0, 0.0, 0.0, 0.0], 10.0)},
        ]
    }
    _write_json(geom_ref_dir / "poses.json", poses)

    # 4. Replay trajectory (20 smooth steps).
    eef_xyz: list[list[float]] = []
    object_xyz: list[list[float]] = []
    for t in range(20):
        u = t / 19.0
        eef_x = 0.05 + 0.25 * u
        eef_y = 0.0 + 0.05 * math.sin(math.pi * u)
        eef_z = 0.28 - 0.18 * math.sin(math.pi * u)
        if t < 10:
            obj_x, obj_y, obj_z = 0.25, 0.05, 0.05
        else:
            v = (t - 10) / 9.0
            obj_x = 0.25 + 0.05 * v
            obj_y = 0.05 + 0.03 * math.sin(math.pi * v)
            obj_z = 0.05 + 0.12 * math.sin(math.pi * v)
        eef_xyz.append([round(eef_x, 5), round(eef_y, 5), round(eef_z, 5)])
        object_xyz.append([round(obj_x, 5), round(obj_y, 5), round(obj_z, 5)])

    trajectory = {
        "eef_xyz": eef_xyz,
        "object_xyz": object_xyz,
        "contact_events": {"first_contact_step": 10, "contact_order": ["table", "cup"]},
    }
    _write_json(task_dir / "hidden" / "replay" / "trajectory.json", trajectory)

    # 5. Zero-trust policy real evaluation outcomes.
    policy_entries: list[dict[str, Any]] = []
    for pid, k in zip(_POLICY_IDS, _REAL_COUNTS):
        trials = _make_binary_trials(k, _TRIALS_PER_POLICY, rng)
        policy_entries.append(
            {
                "policy_id": pid,
                "id": pid,
                "real_trials": _TRIALS_PER_POLICY,
                "real_successes": k,
                "real_rate": round(k / _TRIALS_PER_POLICY, 4),
                "real_success": trials,
            }
        )
    real_eval = {
        "schema": "real2sim-benchmark/policy-eval/1.0",
        "policies": policy_entries,
    }
    _write_json(task_dir / "hidden" / "policy" / "real_eval.json", real_eval)

    # 6. task.json.
    task_json = {
        "schema": "real2sim-benchmark/task/1.0",
        "task_id": "synthetic_golden_v1",
        "visible_dir": "visible",
        "hidden_dir": "hidden",
        "require_heldout": True,
        "require_manifest": True,
        "threshold_profile": "gold_v1",
        "tracks": ["photo", "geometry", "replay", "policy"],
        "photo": {
            "reference_dir": "hidden/photo",
            "prediction_dir": "photo",
            "visible_dir": "visible/photo",
        },
        "geometry": {
            "reference_mask_dir": "hidden/masks",
            "prediction_mask_dir": "geometry/masks",
            "reference_depth_dir": "hidden/depth",
            "prediction_depth_dir": "geometry/depth",
            "depth_scale_m": 1.0,
            "prediction_depth_scale_m": 1.0,
        },
        "replay": {
            "reference_trajectory": "hidden/replay/trajectory.json",
            "prediction_trajectory": "replay/trajectory.json",
            "key": "eef_xyz",
        },
        "policy": {
            "reference_eval": "hidden/policy/real_eval.json",
            "prediction_file": "policy.json",
        },
        "license": {
            "spdx": "MIT",
            "notes": "Deterministic synthetic selftest fixture generated by synthetic_suite.py",
        },
    }
    _write_json(task_dir / "task.json", task_json)

    return {
        "hidden_frames": hidden_frames,
        "points": points,
        "planes": planes,
        "poses": poses,
        "trajectory": trajectory,
        "policy_entries": policy_entries,
    }


def _finalize_manifest(pred_dir: Path, method: str, task_id: str) -> None:
    files_list: list[dict[str, str]] = []
    for p in sorted(pred_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(pred_dir).as_posix()
        if rel in {"prediction.json", "result.json"}:
            continue
        files_list.append({"path": rel, "sha256": sha256_file(p)})

    pred_meta = {
        "schema": "real2sim-benchmark/prediction/1.0",
        "task_id": task_id,
        "method": method,
        "files": files_list,
    }
    _write_json(pred_dir / "prediction.json", pred_meta)


def _write_policy_prediction(
    pred_dir: Path,
    sim_counts: tuple[int, int, int, int],
    rng: np.random.Generator,
) -> None:
    policies: list[dict[str, Any]] = []
    for pid, sk in zip(_POLICY_IDS, sim_counts):
        sim_trials = _make_binary_trials(sk, _TRIALS_PER_POLICY, rng)
        policies.append(
            {
                "policy_id": pid,
                "id": pid,
                "sim_trials": _TRIALS_PER_POLICY,
                "sim_successes": sk,
                "sim_rate": round(sk / _TRIALS_PER_POLICY, 4),
                "sim_success": sim_trials,
            }
        )
    _write_json(
        pred_dir / "policy.json",
        {
            "schema": "real2sim-benchmark/policy-prediction/1.0",
            "policies": policies,
        },
    )


def _write_prediction_bundle(
    pred_dir: Path,
    *,
    method: str,
    gt: dict[str, Any],
    rng: np.random.Generator,
    photo_mode: str = "exact",
    geom_mode: str = "exact",
    replay_mode: str = "exact",
    sim_counts: tuple[int, int, int, int] = _REAL_COUNTS,
    tamper_after_manifest: bool = False,
) -> None:
    pred_dir.mkdir(parents=True, exist_ok=True)

    # 1. Photo
    for name, (rgb, _, _) in gt["hidden_frames"].items():
        if photo_mode == "exact":
            out_rgb = rgb
        elif photo_mode == "mild_noise":
            # sigma ~6.5 yields PSNR ~31.8 dB and SSIM ~0.92-0.96
            noise = rng.normal(0.0, 6.5, size=rgb.shape)
            out_rgb = np.clip(rgb.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
        elif photo_mode == "degraded":
            # Dark + harsh noise -> PSNR < 10 dB, SSIM < 0.30
            noise = rng.normal(0.0, 28.0, size=rgb.shape)
            out_rgb = np.clip(rgb.astype(np.float32) * 0.06 + noise + 5.0, 0.0, 255.0).astype(np.uint8)
        else:
            raise ValueError(f"Unknown photo_mode: {photo_mode}")
        _write_rgb(pred_dir / "photo" / name, out_rgb)

    # 2. Geometry (masks, depth, points, planes, poses)
    for name, (_, mask, depth) in gt["hidden_frames"].items():
        stem = Path(name).stem
        if geom_mode == "exact":
            out_mask = mask
            out_depth = depth
        elif geom_mode == "mild_noise":
            out_mask = _shift_mask(mask, dy=1, dx=0)
            out_depth = (depth + 0.010).astype(np.float32)
        elif geom_mode == "bad":
            out_mask = _shift_mask(mask, dy=-12, dx=24)
            out_depth = (depth + 0.450).astype(np.float32)
        else:
            raise ValueError(f"Unknown geom_mode: {geom_mode}")
        _write_mask(pred_dir / "geometry" / "masks" / name, out_mask)
        _write_depth_npy(pred_dir / "geometry" / "depth" / f"{stem}.npy", out_depth)

    geom_dir = pred_dir / "geometry"
    geom_dir.mkdir(parents=True, exist_ok=True)
    if geom_mode == "exact":
        np.save(geom_dir / "points.npy", gt["points"])
        _write_json(geom_dir / "planes.json", gt["planes"])
        _write_json(geom_dir / "poses.json", gt["poses"])
    elif geom_mode == "mild_noise":
        jittered_pts = gt["points"] + rng.normal(0.0, 0.005 / math.sqrt(3.0), size=gt["points"].shape).astype(np.float32)
        np.save(geom_dir / "points.npy", jittered_pts)
        _write_json(geom_dir / "planes.json", {"support_z_m": 0.003, "normal": [0.0, 0.0, 1.0]})
        mild_objs = []
        for obj in gt["poses"]["objects"]:
            pos = [obj["pos"][0] + 0.003, obj["pos"][1] - 0.003, obj["pos"][2] + 0.002]
            quat = _quat_mul_z(obj["quat_wxyz"], 1.5)
            mild_objs.append({"id": obj["id"], "pos": pos, "quat_wxyz": quat})
        _write_json(geom_dir / "poses.json", {"objects": mild_objs})
    elif geom_mode == "bad":
        bad_pts = gt["points"] + np.array([0.25, -0.20, 0.18], dtype=np.float32)
        np.save(geom_dir / "points.npy", bad_pts)
        _write_json(geom_dir / "planes.json", {"support_z_m": 0.15, "normal": [0.0, 0.2588, 0.9659]})
        bad_objs = []
        for obj in gt["poses"]["objects"]:
            pos = [obj["pos"][0] + 0.25, obj["pos"][1] - 0.18, obj["pos"][2] + 0.12]
            quat = _quat_mul_z(obj["quat_wxyz"], 45.0)
            bad_objs.append({"id": obj["id"], "pos": pos, "quat_wxyz": quat})
        _write_json(geom_dir / "poses.json", {"objects": bad_objs})

    # 3. Replay trajectory + MJCF physics scene
    physics_dir = pred_dir / "physics"
    physics_dir.mkdir(parents=True, exist_ok=True)
    ref_traj = gt["trajectory"]
    if replay_mode == "exact":
        out_traj = {
            "eef_xyz": ref_traj["eef_xyz"],
            "object_xyz": ref_traj["object_xyz"],
            "contact_events": {"first_contact_step": 10, "contact_order": ["table", "cup"]},
            "grasp_hold_fraction": 1.0,
            "release_error_m": 0.002,
            "counterfactual_5cm_hold_fraction": 0.0,
        }
        (physics_dir / "scene.xml").write_text(_STABLE_MJCF, encoding="utf-8")
    elif replay_mode == "mild_noise":
        sigma_axis = 0.008 / math.sqrt(3.0)
        eef_noisy = [
            [round(float(c + rng.normal(0.0, sigma_axis)), 5) for c in pt]
            for pt in ref_traj["eef_xyz"]
        ]
        obj_noisy = [
            [round(float(c + rng.normal(0.0, sigma_axis)), 5) for c in pt]
            for pt in ref_traj["object_xyz"]
        ]
        out_traj = {
            "eef_xyz": eef_noisy,
            "object_xyz": obj_noisy,
            "contact_events": {"first_contact_step": 11, "contact_order": ["table", "cup"]},
            "grasp_hold_fraction": 0.95,
            "release_error_m": 0.015,
            "counterfactual_5cm_hold_fraction": 0.05,
        }
        (physics_dir / "scene.xml").write_text(_STABLE_MJCF, encoding="utf-8")
    elif replay_mode == "bad":
        eef_bad = [[round(pt[0] + 0.18, 5), round(pt[1] - 0.12, 5), round(pt[2] + 0.15, 5)] for pt in ref_traj["eef_xyz"]]
        obj_bad = [[round(pt[0] - 0.15, 5), round(pt[1] + 0.10, 5), round(pt[2] + 0.25, 5)] for pt in ref_traj["object_xyz"]]
        out_traj = {
            "eef_xyz": eef_bad,
            "object_xyz": obj_bad,
            "contact_events": {"first_contact_step": 2, "contact_order": ["cup", "table"]},
            "grasp_hold_fraction": 0.30,
            "release_error_m": 0.180,
            "counterfactual_5cm_hold_fraction": 0.90,
        }
        (physics_dir / "scene.xml").write_text(_FLOATING_MJCF, encoding="utf-8")
    else:
        raise ValueError(f"Unknown replay_mode: {replay_mode}")
    _write_json(pred_dir / "replay" / "trajectory.json", out_traj)

    # 4. Policy prediction
    _write_policy_prediction(pred_dir, sim_counts, rng)

    # 5. Freeze SHA-256 manifest
    _finalize_manifest(pred_dir, method=method, task_id="synthetic_golden_v1")

    # 6. Tamper one PNG AFTER manifest digest computation if requested.
    if tamper_after_manifest:
        target_png = pred_dir / "photo" / "cam0_0000.png"
        arr = np.asarray(Image.open(target_png).convert("RGB"), dtype=np.uint8).copy()
        arr[0, 0, 0] = np.uint8((int(arr[0, 0, 0]) + 17) % 256)
        _write_rgb(target_png, arr)


def _check_expectation(name: str, result: dict[str, Any]) -> tuple[bool, list[str]]:
    tracks = result.get("tracks", {})
    t_status = {k: (v.get("status") if isinstance(v, dict) else None) for k, v in tracks.items()}
    man_ok = bool(result.get("manifest_check", {}).get("ok"))
    overall = result.get("status")
    errs: list[str] = []

    if name in {"oracle_exact", "good_real2sim"}:
        if overall != "PASS":
            errs.append(f"expected overall=PASS got {overall}")
        for tk in ("photo", "geometry", "replay", "policy"):
            if t_status.get(tk) != "PASS":
                errs.append(f"expected {tk}=PASS got {t_status.get(tk)}")
        if not man_ok:
            errs.append("expected manifest_check.ok=True")
    elif name == "pretty_render_bad_physics":
        if overall != "FAIL":
            errs.append(f"expected overall=FAIL got {overall}")
        if t_status.get("photo") != "PASS":
            errs.append(f"expected photo=PASS got {t_status.get('photo')}")
        if t_status.get("geometry") != "FAIL":
            errs.append(f"expected geometry=FAIL got {t_status.get('geometry')}")
        if t_status.get("replay") != "FAIL":
            errs.append(f"expected replay=FAIL got {t_status.get('replay')}")
    elif name == "good_physics_bad_visual":
        if overall != "FAIL":
            errs.append(f"expected overall=FAIL got {overall}")
        if t_status.get("photo") != "FAIL":
            errs.append(f"expected photo=FAIL got {t_status.get('photo')}")
        if t_status.get("geometry") != "PASS":
            errs.append(f"expected geometry=PASS got {t_status.get('geometry')}")
        if t_status.get("replay") != "PASS":
            errs.append(f"expected replay=PASS got {t_status.get('replay')}")
    elif name == "policy_rank_flipper":
        if overall != "FAIL":
            errs.append(f"expected overall=FAIL got {overall}")
        if t_status.get("policy") != "FAIL":
            errs.append(f"expected policy=FAIL got {t_status.get('policy')}")
    elif name == "tampered_cheater":
        if overall != "FAIL":
            errs.append(f"expected overall=FAIL got {overall}")
        if man_ok:
            errs.append("expected manifest_check.ok=False")
    else:
        errs.append(f"unknown synthetic method: {name}")

    return (len(errs) == 0), errs


def run_synthetic_selftest(out_dir: str | Path) -> dict[str, Any]:
    """Generate a deterministic 4-track task and 6 discriminating predictions, score all 6, and emit reports."""
    out_path = Path(out_dir)
    task_dir = out_path / "task"
    preds_root = out_path / "predictions"
    rng = np.random.default_rng(42)

    gt = _build_task_fixture(task_dir, rng)
    task_json_path = task_dir / "task.json"

    specs: list[dict[str, Any]] = [
        {
            "method": "oracle_exact",
            "photo_mode": "exact",
            "geom_mode": "exact",
            "replay_mode": "exact",
            "sim_counts": (4, 9, 14, 18),
            "tamper_after_manifest": False,
        },
        {
            "method": "good_real2sim",
            "photo_mode": "mild_noise",
            "geom_mode": "mild_noise",
            "replay_mode": "mild_noise",
            "sim_counts": (5, 9, 15, 17),  # [0.25, 0.45, 0.75, 0.85] preserves rank order
            "tamper_after_manifest": False,
        },
        {
            "method": "pretty_render_bad_physics",
            "photo_mode": "exact",
            "geom_mode": "bad",
            "replay_mode": "bad",
            "sim_counts": (4, 9, 14, 18),
            "tamper_after_manifest": False,
        },
        {
            "method": "good_physics_bad_visual",
            "photo_mode": "degraded",
            "geom_mode": "exact",
            "replay_mode": "exact",
            "sim_counts": (4, 9, 14, 18),
            "tamper_after_manifest": False,
        },
        {
            "method": "policy_rank_flipper",
            "photo_mode": "exact",
            "geom_mode": "exact",
            "replay_mode": "exact",
            "sim_counts": (18, 14, 9, 4),  # [0.90, 0.70, 0.45, 0.20] Spearman = -1.0
            "tamper_after_manifest": False,
        },
        {
            "method": "tampered_cheater",
            "photo_mode": "exact",
            "geom_mode": "exact",
            "replay_mode": "exact",
            "sim_counts": (4, 9, 14, 18),
            "tamper_after_manifest": True,
        },
    ]

    result_paths: list[Path] = []
    method_summaries: list[dict[str, Any]] = []
    passed_count = 0

    for spec in specs:
        m_name = spec["method"]
        p_dir = preds_root / m_name
        _write_prediction_bundle(
            p_dir,
            method=m_name,
            gt=gt,
            rng=rng,
            photo_mode=spec["photo_mode"],
            geom_mode=spec["geom_mode"],
            replay_mode=spec["replay_mode"],
            sim_counts=spec["sim_counts"],
            tamper_after_manifest=spec["tamper_after_manifest"],
        )
        res = score_task(task_json_path, p_dir, profile="gold_v1", compute_lpips=False)
        res_path = p_dir / "result.json"
        _write_json(res_path, res)
        result_paths.append(res_path)

        ok, errs = _check_expectation(m_name, res)
        if ok:
            passed_count += 1
        tracks = res.get("tracks", {})
        method_summaries.append(
            {
                "method": m_name,
                "expectation_ok": ok,
                "expectation_errors": errs,
                "status": res.get("status"),
                "manifest_ok": res.get("manifest_check", {}).get("ok"),
                "track_statuses": {
                    tk: (tracks[tk].get("status") if isinstance(tracks.get(tk), dict) else None)
                    for tk in ("photo", "geometry", "replay", "policy")
                },
                "result_path": str(res_path),
            }
        )

    report_json = out_path / "selftest_report.json"
    report_md = out_path / "selftest_report.md"
    report_html = out_path / "selftest_report.html"
    build_comparison_report(
        result_paths,
        out_json=report_json,
        out_md=report_md,
        out_html=report_html,
        title="Real2Sim Benchmark v1.0 Synthetic Selftest",
    )

    return {
        "schema": "real2sim-benchmark/selftest/1.0",
        "ok": passed_count == len(specs),
        "passed_count": passed_count,
        "total_count": len(specs),
        "methods": method_summaries,
        "report_json": str(report_json),
        "report_md": str(report_md),
        "report_html": str(report_html),
    }
