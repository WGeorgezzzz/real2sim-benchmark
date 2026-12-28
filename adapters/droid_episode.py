"""Create a benchmark task manifest (and full zero-leak v1.0 bundle) from a DROID episode run.

The adapter keeps visible inputs and hidden held-out references strictly disjoint. It enforces
`require_heldout=True`, `require_manifest=True`, extracts binary foreground masks from Pro2004
integer label maps (`label >= 10`), exports real metric depth/mask/plane references, and computes
exact flange FK (`real2sim.gate.fk_flange`) whenever `mujoco` + `real2sim` are available.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Sequence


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


def _write_image(src: Path, dst: Path, eval_size: tuple[int, int] | None = None, *, is_mask: bool = False) -> bool:
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if eval_size is None:
        shutil.copy2(src, dst)
        return True
    from PIL import Image

    tw, th = int(eval_size[0]), int(eval_size[1])
    with Image.open(src) as im:
        if im.size == (tw, th):
            shutil.copy2(src, dst)
            return True
        resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.LANCZOS
        im.resize((tw, th), resample).save(dst)
    return True


def _save_label_as_binary_mask(
    label_path: Path,
    dst: Path,
    *,
    eval_size: tuple[int, int] | None = None,
    resize: bool = False,
) -> tuple[bool, bool, int]:
    """Convert Pro2004 integer class label PNG (`0=OTHER,1=ROBOT,2=TABLE,>=10=OBJECT`) to binary mask PNG.

    Returns `(wrote, did_resize, nonzero_pixels)`.
    """
    import numpy as np
    from PIL import Image

    if not label_path.is_file():
        return False, False, 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(label_path) as im:
        arr = np.asarray(im)
        if arr.ndim == 3:
            arr = arr[..., 0]
        mask = (arr >= 10).astype(np.uint8) * 255
    did_resize = False
    if resize and eval_size is not None:
        tw, th = int(eval_size[0]), int(eval_size[1])
        if (mask.shape[1], mask.shape[0]) != (tw, th):
            mask_im = Image.fromarray(mask, mode="L").resize((tw, th), Image.Resampling.NEAREST)
            mask = np.asarray(mask_im, dtype=np.uint8)
            did_resize = True
    Image.fromarray(mask, mode="L").save(dst)
    return True, did_resize, int(np.count_nonzero(mask))


def _export_depth_npz_to_npy(
    npz_path: Path,
    dst: Path,
    *,
    eval_size: tuple[int, int] | None = None,
) -> tuple[bool, int]:
    import numpy as np
    from PIL import Image

    if not npz_path.is_file():
        return False, 0
    data = np.load(npz_path)
    if "depth" not in data:
        return False, 0
    depth = np.asarray(data["depth"], dtype=np.float32)
    if "valid" in data:
        valid = np.asarray(data["valid"], dtype=bool)
        depth = np.where(valid & np.isfinite(depth) & (depth > 0.0), depth, np.nan).astype(np.float32)
    else:
        depth = np.where(np.isfinite(depth) & (depth > 0.0), depth, np.nan).astype(np.float32)

    if eval_size is not None:
        tw, th = int(eval_size[0]), int(eval_size[1])
        if (depth.shape[1], depth.shape[0]) != (tw, th):
            depth = np.asarray(
                Image.fromarray(depth, mode="F").resize((tw, th), Image.Resampling.NEAREST),
                dtype=np.float32,
            )

    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst, depth)
    return True, int(np.count_nonzero(np.isfinite(depth) & (depth > 0.0)))


def _export_depth_npy(
    src_npy: Path,
    dst: Path,
    *,
    eval_size: tuple[int, int] | None = None,
    resize: bool = True,
) -> tuple[bool, bool, int]:
    import numpy as np
    from PIL import Image

    if not src_npy.is_file():
        return False, False, 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    arr = np.load(src_npy).astype(np.float32)
    did_resize = False
    if resize and eval_size is not None:
        tw, th = int(eval_size[0]), int(eval_size[1])
        if arr.ndim == 2 and (arr.shape[1], arr.shape[0]) != (tw, th):
            arr = np.asarray(
                Image.fromarray(arr, mode="F").resize((tw, th), Image.Resampling.NEAREST),
                dtype=np.float32,
            )
            did_resize = True
        np.save(dst, arr)
    else:
        shutil.copy2(src_npy, dst)
    valid_n = int(np.count_nonzero(np.isfinite(arr) & (arr > 0.0)))
    return True, did_resize, valid_n


def _compute_fk_eef_xyz(cameras_doc: dict[str, Any], qpos_arr: Any) -> tuple[list[list[float]], str | None]:
    """Compute exact DROID Polymetis `panda_link8` flange xyz via `real2sim.gate.fk_flange`."""
    try:
        import mujoco
        from real2sim.gate import fk_flange
        from real2sim.scene import build_spec
    except Exception as exc:
        return [], f"real2sim_or_mujoco_unavailable:{type(exc).__name__}"

    cams_meta = cameras_doc.get("cameras", cameras_doc)
    spec = build_spec(cams_meta, None, None, [])
    model = spec.compile()
    data = mujoco.MjData(model)
    eef_xyz: list[list[float]] = []
    for i in range(int(qpos_arr.shape[0])):
        q7 = qpos_arr[i, :7]
        T = fk_flange(model, data, q7)
        eef_xyz.append([float(T[0, 3]), float(T[1, 3]), float(T[2, 3])])
    return eef_xyz, None


def _extract_grasp_fields(gd: dict[str, Any]) -> tuple[float | None, float | None]:
    if gd.get("hold_fraction") is not None or gd.get("release_error_cm") is not None:
        hf = float(gd["hold_fraction"]) if gd.get("hold_fraction") is not None else None
        re_m = float(gd["release_error_cm"]) / 100.0 if gd.get("release_error_cm") is not None else None
        return hf, re_m
    grasps = gd.get("grasps")
    if isinstance(grasps, dict) and grasps:
        first_g = next(iter(grasps.values()))
        if isinstance(first_g, dict):
            hf = float(first_g["hold_frac"]) if first_g.get("hold_frac") is not None else None
            re_m = float(first_g["release_err_cm"]) / 100.0 if first_g.get("release_err_cm") is not None else None
            return hf, re_m
    return None, None


def _xyz_rmse(ref_xyz: list[list[float]], pred_xyz: list[list[float]]) -> float | None:
    n = min(len(ref_xyz), len(pred_xyz))
    if n == 0:
        return None
    sq = 0.0
    for i in range(n):
        dx = float(ref_xyz[i][0]) - float(pred_xyz[i][0])
        dy = float(ref_xyz[i][1]) - float(pred_xyz[i][1])
        dz = float(ref_xyz[i][2]) - float(pred_xyz[i][2])
        sq += dx * dx + dy * dy + dz * dz
    return float(math.sqrt(sq / float(n)))


def make_task(run_root: str | Path, out: str | Path, *, hidden_dir: str | Path | None = None) -> dict:
    run = Path(run_root)
    cameras = run / "ingest" / "cameras.json"
    traj = run / "ingest" / "trajectory.json"
    if not cameras.exists() or not traj.exists():
        raise FileNotFoundError("DROID ingest outputs are required")
    task = {
        "schema": "real2sim-benchmark/task/1.0",
        "task_id": run.name,
        "visible_dir": str(run / "ingest"),
        "hidden_dir": str(hidden_dir) if hidden_dir else None,
        "require_heldout": True,
        "require_manifest": True,
        "tracks": ["photo", "geometry", "replay"],
        "source": {"cameras": str(cameras), "trajectory": str(traj)},
        "photo": {
            "reference_dir": str(Path(hidden_dir) / "photo") if hidden_dir else None,
            "prediction_dir": "photo",
        },
        "geometry": {
            "reference_mask_dir": str(Path(hidden_dir) / "masks") if hidden_dir else None,
            "prediction_mask_dir": "geometry/masks",
            "reference_depth_dir": str(Path(hidden_dir) / "depth") if hidden_dir else None,
            "prediction_depth_dir": "geometry/depth",
            "reference_planes": str(Path(hidden_dir) / "geometry" / "planes.json") if hidden_dir else None,
            "prediction_planes": "geometry/planes.json",
        },
        "replay": {
            "reference_trajectory": str(Path(hidden_dir) / "replay" / "trajectory.json") if hidden_dir else None,
            "prediction_trajectory": "replay/trajectory.json",
            "key": "eef_xyz",
        },
        "status": "READY_FOR_HIDDEN_REFERENCE" if hidden_dir else "VISIBLE_ONLY_NOT_SCORED",
    }
    Path(out).write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return task


def export_droid_benchmark_bundle(
    run_root: str | Path,
    task_out_dir: str | Path,
    pred_out_dir: str | Path,
    *,
    heldout_stride: int = 5,
    method_name: str = "Pro2004-a11/real2sim-droid",
    cameras: tuple[str, ...] = ("ext1", "ext2", "wrist"),
    steps_filter: Sequence[int] | None = None,
    eval_size: tuple[int, int] | None = None,
    resize_prediction_to_eval_size: bool = False,
    threshold_profile: str = "embodied_replay",
) -> dict[str, Any]:
    """Export a completed `Pro2004 real2sim-droid` run into a disjoint zero-leak v1.0 task + prediction bundle."""
    import numpy as np
    from PIL import Image

    run = Path(run_root).resolve()
    t_dir = Path(task_out_dir).resolve()
    p_dir = Path(pred_out_dir).resolve()
    t_dir.mkdir(parents=True, exist_ok=True)
    p_dir.mkdir(parents=True, exist_ok=True)

    cameras_json = run / "ingest" / "cameras.json"
    traj_json = run / "ingest" / "trajectory.json"
    if not cameras_json.is_file() or not traj_json.is_file():
        raise FileNotFoundError(f"Missing DROID ingest outputs under {run / 'ingest'}")

    cameras_doc = json.loads(cameras_json.read_text(encoding="utf-8"))
    traj = json.loads(traj_json.read_text(encoding="utf-8"))
    n_steps = int(traj.get("n_steps", len(traj.get("ee_pose6", []))))
    ee_pose6 = traj.get("ee_pose6", [])

    gate_p = run / "gate" / "gate.json"
    gate_doc = json.loads(gate_p.read_text(encoding="utf-8")) if gate_p.is_file() else {}
    table_p = run / "depth" / "table.json"
    table_doc = json.loads(table_p.read_text(encoding="utf-8")) if table_p.is_file() else {}
    obj_p = run / "objects" / "objects.json"
    obj_doc = json.loads(obj_p.read_text(encoding="utf-8")) if obj_p.is_file() else {}

    vis_photo_dir = t_dir / "visible" / "photo"
    hid_photo_dir = t_dir / "hidden" / "photo"
    hid_depth_dir = t_dir / "hidden" / "depth"
    hid_mask_dir = t_dir / "hidden" / "masks"
    hid_geom_dir = t_dir / "hidden" / "geometry"
    hid_replay_dir = t_dir / "hidden" / "replay"

    pred_photo_dir = p_dir / "photo"
    pred_geom_dir = p_dir / "geometry"
    pred_depth_dir = pred_geom_dir / "depth"
    pred_mask_dir = pred_geom_dir / "masks"
    pred_replay_dir = p_dir / "replay"

    for d in (
        vis_photo_dir,
        hid_photo_dir,
        hid_depth_dir,
        hid_mask_dir,
        hid_geom_dir,
        hid_replay_dir,
        pred_photo_dir,
        pred_depth_dir,
        pred_mask_dir,
        pred_replay_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Discover rendered step indices across available cameras
    present_steps: set[int] = set()
    for cam in cameras:
        cam_real_dir = run / "ingest" / "frames" / cam
        if not cam_real_dir.is_dir():
            continue
        for fp in cam_real_dir.glob("*.png"):
            if fp.stem.isdigit():
                present_steps.add(int(fp.stem))
    all_steps = sorted(i for i in present_steps if i < n_steps) if n_steps > 0 else sorted(present_steps)
    if steps_filter is not None:
        keep_set = {int(s) for s in steps_filter}
        all_steps = [s for s in all_steps if s in keep_set]
    stride = max(2, int(heldout_stride))

    visible_count = 0
    heldout_count = 0
    hidden_depth_count = 0
    hidden_depth_valid_px: dict[str, int] = {}
    hidden_mask_count = 0
    hidden_mask_nonzero_px: dict[str, int] = {}
    pred_mask_count = 0
    pred_mask_nonzero_total = 0
    resized_pred_frames_count = 0
    pred_files: list[dict[str, Any]] = []

    def _track_file(path: Path) -> None:
        pred_files.append(
            {
                "path": path.relative_to(p_dir).as_posix(),
                "sha256": _sha256_file(path),
                "size_bytes": int(path.stat().st_size),
            }
        )

    for step in all_steps:
        is_heldout = (step % stride) == 0
        for cam in cameras:
            real_src = run / "ingest" / "frames" / cam / f"{step:04d}.png"
            if not real_src.is_file():
                continue
            tag = f"{cam}_{step:04d}.png"
            if is_heldout:
                _write_image(real_src, hid_photo_dir / tag, eval_size=eval_size, is_mask=False)
                heldout_count += 1
                # Real metric depth: prefer `depth/<cam>_f<step>.npz`, fallback `depth/<cam>/<step>.npy`
                d_npz = run / "depth" / f"{cam}_f{step}.npz"
                d_npy = run / "depth" / cam / f"{step:04d}.npy"
                dst_hd = hid_depth_dir / f"{cam}_{step:04d}.npy"
                if d_npz.is_file():
                    ok_d, valid_n = _export_depth_npz_to_npy(d_npz, dst_hd, eval_size=eval_size)
                    if ok_d:
                        hidden_depth_count += 1
                        hidden_depth_valid_px[f"{cam}_{step:04d}"] = valid_n
                elif d_npy.is_file():
                    ok_d, _, valid_n = _export_depth_npy(d_npy, dst_hd, eval_size=eval_size, resize=True)
                    if ok_d:
                        hidden_depth_count += 1
                        hidden_depth_valid_px[f"{cam}_{step:04d}"] = valid_n
            else:
                _write_image(real_src, vis_photo_dir / tag, eval_size=eval_size, is_mask=False)
                visible_count += 1

            # Predictions: only resize if explicitly requested via `resize_prediction_to_eval_size=True`
            sim_src = run / "sim" / cam / f"{step:04d}.png"
            if sim_src.is_file():
                dst_sp = pred_photo_dir / tag
                if resize_prediction_to_eval_size and eval_size is not None:
                    with Image.open(sim_src) as im:
                        did_r = im.size != (int(eval_size[0]), int(eval_size[1]))
                    _write_image(sim_src, dst_sp, eval_size=eval_size, is_mask=False)
                    if did_r:
                        resized_pred_frames_count += 1
                else:
                    _copy_if_exists(sim_src, dst_sp)
                _track_file(dst_sp)

            sim_d_src = run / "sim" / cam / f"{step:04d}_depth.npy"
            if sim_d_src.is_file():
                dst_sd = pred_depth_dir / f"{cam}_{step:04d}.npy"
                ok_sd, did_rd, _ = _export_depth_npy(
                    sim_d_src,
                    dst_sd,
                    eval_size=eval_size,
                    resize=resize_prediction_to_eval_size,
                )
                if ok_sd:
                    if did_rd:
                        resized_pred_frames_count += 1
                    _track_file(dst_sd)

            # Fix Pro2004 label PNG IDs: `(label >= 10).astype(np.uint8) * 255`
            sim_m_src = run / "sim" / cam / f"{step:04d}_label.png"
            if sim_m_src.is_file():
                dst_sm = pred_mask_dir / tag
                ok_sm, did_rm, nz_px = _save_label_as_binary_mask(
                    sim_m_src,
                    dst_sm,
                    eval_size=eval_size,
                    resize=resize_prediction_to_eval_size,
                )
                if ok_sm:
                    pred_mask_count += 1
                    pred_mask_nonzero_total += nz_px
                    if did_rm:
                        resized_pred_frames_count += 1
                    _track_file(dst_sm)

    # Real hidden foreground union mask from `objects/masks.npz` -> `hidden/masks/ext1_0000.png`
    masks_npz_p = run / "objects" / "masks.npz"
    if masks_npz_p.is_file() and (0 in all_steps) and ("ext1" in cameras):
        m_data = np.load(masks_npz_p)
        if "masks" in m_data:
            m_arr = np.asarray(m_data["masks"], dtype=bool)
            if m_arr.ndim == 3:
                union = (m_arr.any(axis=0).astype(np.uint8) * 255)
            elif m_arr.ndim == 2:
                union = (m_arr.astype(np.uint8) * 255)
            else:
                union = None
            if union is not None:
                if eval_size is not None:
                    tw, th = int(eval_size[0]), int(eval_size[1])
                    if (union.shape[1], union.shape[0]) != (tw, th):
                        union = np.asarray(
                            Image.fromarray(union, mode="L").resize((tw, th), Image.Resampling.NEAREST),
                            dtype=np.uint8,
                        )
                dst_hm = hid_mask_dir / "ext1_0000.png"
                Image.fromarray(union, mode="L").save(dst_hm)
                hidden_mask_count += 1
                hidden_mask_nonzero_px["ext1_0000"] = int(np.count_nonzero(union))

    # Export hidden & predicted support planes
    has_hidden_planes = False
    hid_z = gate_doc.get("support_z_from_grasps")
    hid_z_src = "gate/gate.json:support_z_from_grasps"
    if hid_z is None and table_doc.get("z0") is not None:
        hid_z = table_doc.get("z0")
        hid_z_src = "depth/table.json:z0"
    if hid_z is not None:
        hid_norm = table_doc.get("normal")
        if not isinstance(hid_norm, (list, tuple)) or len(hid_norm) != 3:
            hid_norm = [0.0, 0.0, 1.0]
        hid_plane_doc = {
            "support_z_m": float(hid_z),
            "normal": [float(hid_norm[0]), float(hid_norm[1]), float(hid_norm[2])],
            "source": hid_z_src,
        }
        (hid_geom_dir / "planes.json").write_text(json.dumps(hid_plane_doc, indent=2) + "\n", encoding="utf-8")
        has_hidden_planes = True

    has_pred_planes = False
    pred_z = obj_doc.get("table_z")
    pred_z_src = "objects/objects.json:table_z"
    if pred_z is None and gate_doc.get("support_z_from_grasps") is not None:
        pred_z = gate_doc.get("support_z_from_grasps")
        pred_z_src = "gate/gate.json:support_z_from_grasps"
    if pred_z is not None:
        pred_plane_doc = {
            "support_z_m": float(pred_z),
            "normal": [0.0, 0.0, 1.0],
            "source": pred_z_src,
        }
        pred_plane_p = pred_geom_dir / "planes.json"
        pred_plane_p.write_text(json.dumps(pred_plane_doc, indent=2) + "\n", encoding="utf-8")
        _track_file(pred_plane_p)
        has_pred_planes = True

    # Copy real camera calibration & trajectory metadata into visible/
    _copy_if_exists(cameras_json, t_dir / "visible" / "cameras.json")
    _copy_if_exists(traj_json, t_dir / "visible" / "trajectory.json")

    # Identify grasped object id & hidden close_step
    grasped_ids = obj_doc.get("grasped_ids") or []
    grasped_id = str(grasped_ids[0]) if grasped_ids else None
    gate_grasps = gate_doc.get("grasps") or []
    close_step = None
    if isinstance(gate_grasps, list) and gate_grasps and isinstance(gate_grasps[0], dict):
        if gate_grasps[0].get("close_step") is not None:
            close_step = int(gate_grasps[0]["close_step"])

    # Build hidden replay trajectory (real EE xyz + contact events)
    ref_eef = [[float(p[0]), float(p[1]), float(p[2])] for p in ee_pose6]
    hid_replay_doc: dict[str, Any] = {"eef_xyz": ref_eef}
    if close_step is not None and grasped_id is not None:
        hid_replay_doc["contact_events"] = {
            "first_contact_step": close_step,
            "contact_order": ["gripper", grasped_id],
        }
    elif close_step is not None:
        hid_replay_doc["contact_events"] = {"first_contact_step": close_step}
    hid_traj_p = hid_replay_dir / "trajectory.json"
    hid_traj_p.write_text(json.dumps(hid_replay_doc, indent=2) + "\n", encoding="utf-8")

    # Build predicted replay trajectory (exact FK + grasped object_xyz + contact events)
    pred_replay_doc: dict[str, Any] = {"eef_xyz": []}
    grasp_p = run / "sim" / "grasp.json"
    if grasp_p.is_file():
        gd = json.loads(grasp_p.read_text(encoding="utf-8"))
        hf, re_m = _extract_grasp_fields(gd)
        if hf is not None:
            pred_replay_doc["grasp_hold_fraction"] = hf
        if re_m is not None:
            pred_replay_doc["release_error_m"] = re_m
    for cf_dir in sorted(run.glob("cf_*")):
        cf_g = cf_dir / "grasp.json"
        if cf_g.is_file():
            cfd = json.loads(cf_g.read_text(encoding="utf-8"))
            cf_hf, _ = _extract_grasp_fields(cfd)
            if cf_hf is not None:
                pred_replay_doc["counterfactual_5cm_hold_fraction"] = cf_hf
                break

    fk_source = None
    fk_rmse_m = None
    state_npz_p = run / "sim" / "state.npz"
    if state_npz_p.is_file():
        st = np.load(state_npz_p)
        if "ee_pos" in st:
            pred_replay_doc["eef_xyz"] = st["ee_pos"].astype(float).tolist()
            fk_source = "sim/state.npz:ee_pos"
        elif "eef_xyz" in st:
            pred_replay_doc["eef_xyz"] = st["eef_xyz"].astype(float).tolist()
            fk_source = "sim/state.npz:eef_xyz"
        elif "qpos" in st and st["qpos"].ndim == 2 and st["qpos"].shape[1] >= 7:
            fk_xyz, fk_err = _compute_fk_eef_xyz(cameras_doc, st["qpos"])
            if fk_xyz:
                pred_replay_doc["eef_xyz"] = fk_xyz
                fk_source = "real2sim.gate.fk_flange"
            else:
                pred_replay_doc["missing_reason"] = fk_err or "fk_computation_failed"

        # Extract grasped object_xyz and contact event from pad_force
        if "obj_pos" in st and "obj_ids" in st:
            obj_ids_list = [str(x) for x in st["obj_ids"].tolist()]
            grasp_idx = None
            if grasped_id is not None and grasped_id in obj_ids_list:
                grasp_idx = obj_ids_list.index(grasped_id)
            elif "pad_force" in st and st["pad_force"].ndim == 2 and st["pad_force"].shape[1] == len(obj_ids_list):
                max_f = st["pad_force"].max(axis=0)
                if float(max_f.max()) > 0.1:
                    grasp_idx = int(np.argmax(max_f))
                    grasped_id = obj_ids_list[grasp_idx]
            if grasp_idx is not None:
                pred_replay_doc["object_xyz"] = st["obj_pos"][:, grasp_idx, :3].astype(float).tolist()
                pred_replay_doc["grasped_object_id"] = grasped_id
                if "pad_force" in st and st["pad_force"].ndim == 2 and grasp_idx < st["pad_force"].shape[1]:
                    pf = st["pad_force"][:, grasp_idx]
                    hit = pf > 0.1
                    first_contact_step = int(np.argmax(hit)) if bool(np.any(hit)) else None
                    ev: dict[str, Any] = {"first_contact_step": first_contact_step}
                    if first_contact_step is not None and grasped_id is not None:
                        ev["contact_order"] = ["gripper", grasped_id]
                    pred_replay_doc["contact_events"] = ev

    if pred_replay_doc["eef_xyz"]:
        pred_replay_doc["fk_source"] = fk_source
        fk_rmse_m = _xyz_rmse(ref_eef, pred_replay_doc["eef_xyz"])
        if fk_rmse_m is not None:
            pred_replay_doc["fk_vs_ee_pose6_rmse_m"] = fk_rmse_m
    elif "missing_reason" not in pred_replay_doc:
        pred_replay_doc["missing_reason"] = "sim_eef_xyz_not_exported_in_state_npz"

    pred_traj_p = pred_replay_dir / "trajectory.json"
    pred_traj_p.write_text(json.dumps(pred_replay_doc, indent=2) + "\n", encoding="utf-8")
    _track_file(pred_traj_p)

    # Always keep "replay" in tracks whenever hidden reference has eef_xyz (never hide missing preds)
    tracks = ["photo", "geometry"]
    if ref_eef:
        tracks.append("replay")

    task_doc: dict[str, Any] = {
        "schema": "real2sim-benchmark/task/1.0",
        "task_id": run.name,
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
        "geometry": {
            "reference_mask_dir": "hidden/masks",
            "prediction_mask_dir": "geometry/masks",
            "reference_depth_dir": "hidden/depth",
            "prediction_depth_dir": "geometry/depth",
            "reference_planes": "hidden/geometry/planes.json",
            "prediction_planes": "geometry/planes.json",
            "depth_scale_m": 1.0,
            "prediction_depth_scale_m": 1.0,
        },
        "replay": {
            "reference_trajectory": "hidden/replay/trajectory.json",
            "prediction_trajectory": "replay/trajectory.json",
            "key": "eef_xyz",
        },
        "counts": {
            "steps_total": len(all_steps),
            "full_episode_steps": n_steps,
            "visible_frames": visible_count,
            "heldout_frames": heldout_count,
            "hidden_depth_frames": hidden_depth_count,
            "hidden_depth_valid_px": hidden_depth_valid_px,
            "hidden_mask_frames": hidden_mask_count,
            "hidden_mask_nonzero_px": hidden_mask_nonzero_px,
            "pred_mask_frames": pred_mask_count,
            "pred_mask_nonzero_total": pred_mask_nonzero_total,
            "has_hidden_planes": has_hidden_planes,
            "has_pred_planes": has_pred_planes,
            "fk_source": fk_source,
            "fk_vs_ee_pose6_rmse_m": fk_rmse_m,
            "cameras": list(cameras),
        },
    }
    if eval_size is not None:
        task_doc["resolution"] = [int(eval_size[0]), int(eval_size[1])]
    if steps_filter is not None:
        task_doc["steps_filter"] = [int(s) for s in all_steps]

    task_json_p = t_dir / "task.json"
    task_json_p.write_text(json.dumps(task_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    pred_meta: dict[str, Any] = {
        "schema": "real2sim-benchmark/prediction/1.0",
        "task_id": run.name,
        "method": method_name,
        "source_run": str(run),
        "resize_prediction_to_eval_size": bool(resize_prediction_to_eval_size),
        "resized_prediction_frames_count": resized_pred_frames_count,
        "files": pred_files,
        "replay_summary": {
            k: v
            for k, v in pred_replay_doc.items()
            if k not in ("eef_xyz", "object_xyz")
        },
    }
    pred_json_p = p_dir / "prediction.json"
    pred_json_p.write_text(json.dumps(pred_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "task_json": str(task_json_p),
        "prediction_dir": str(p_dir),
        "counts": task_doc["counts"],
        "resized_prediction_frames_count": resized_pred_frames_count,
        "file_count": len(pred_files),
    }
