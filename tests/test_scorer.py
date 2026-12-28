from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from real2sim_benchmark.cli import main as cli_main
from real2sim_benchmark.integrity import sha256_file
from real2sim_benchmark.scorer import score_task

ADAPTERS_ROOT = Path(__file__).resolve().parent.parent
if str(ADAPTERS_ROOT) not in sys.path:
    sys.path.insert(0, str(ADAPTERS_ROOT))

from adapters.any2sim_package import export_any2sim_eval_to_benchmark
from adapters.droid_episode import export_droid_benchmark_bundle
from adapters.real2sim_anything import export_real2sim_anything_to_benchmark


def _sign_pred(pred_dir: Path, task_id: str, method: str) -> None:
    files = [
        {"path": fp.relative_to(pred_dir).as_posix(), "sha256": sha256_file(fp)}
        for fp in sorted(pred_dir.rglob("*"))
        if fp.is_file() and fp.name != "prediction.json"
    ]
    (pred_dir / "prediction.json").write_text(
        json.dumps({"task_id": task_id, "method": method, "files": files}, indent=2),
        encoding="utf-8",
    )


def test_fixture_photo_score():
    root = Path(__file__).parent / "fixtures" / "tiny_scene"
    result = score_task(root / "task.json", root / "prediction", compute_lpips=False)
    assert result["schema"] == "real2sim-benchmark/result/1.0"
    assert result["status"] == "PASS"
    assert result["manifest_check"]["ok"] is True
    assert result["leakage_check"]["ok"] is True
    assert result["tracks"]["photo"]["covered_count"] == 2
    assert result["tracks"]["photo"]["psnr_db"]["mean"] > 20


def test_missing_hidden_reference_is_not_pass():
    root = Path(__file__).parent / "fixtures" / "tiny_scene"
    pred = root / "prediction"
    missing = pred / "photo" / "frame_001.png"
    backup = pred / "photo" / "frame_001.bak"
    missing.rename(backup)
    try:
        result = score_task(root / "task.json", pred, compute_lpips=False)
        assert result["status"] == "FAIL"
        assert result["manifest_check"]["ok"] is False
        assert result["tracks"]["photo"]["missing"]
    finally:
        backup.rename(missing)


def test_geometry_depth_mae_npy_and_uint16_png(tmp_path: Path):
    task_dir = tmp_path / "task"
    pred_dir = tmp_path / "pred"
    (task_dir / "hidden" / "masks").mkdir(parents=True)
    (task_dir / "hidden" / "depth").mkdir(parents=True)
    (pred_dir / "geometry" / "masks").mkdir(parents=True)
    (pred_dir / "geometry" / "depth").mkdir(parents=True)

    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[4:12, 4:12] = 255
    Image.fromarray(mask).save(task_dir / "hidden" / "masks" / "f0.png")
    Image.fromarray(mask).save(pred_dir / "geometry" / "masks" / "f0.png")

    d_ref_npy = np.full((16, 16), 1.0, dtype=np.float32)
    d_ref_npy[0, 0] = 0.0
    d_pred_npy = np.full((16, 16), 1.02, dtype=np.float32)
    np.save(task_dir / "hidden" / "depth" / "d0.npy", d_ref_npy)
    np.save(pred_dir / "geometry" / "depth" / "d0.npy", d_pred_npy)

    d_ref_png = np.full((16, 16), 1000, dtype=np.uint16)
    d_pred_png = np.full((16, 16), 1010, dtype=np.uint16)
    Image.fromarray(d_ref_png).save(task_dir / "hidden" / "depth" / "d1.png")
    Image.fromarray(d_pred_png).save(pred_dir / "geometry" / "depth" / "d1.png")

    (task_dir / "task.json").write_text(
        json.dumps(
            {
                "schema": "real2sim-benchmark/task/1.0",
                "task_id": "depth_test",
                "visible_dir": "visible",
                "hidden_dir": "hidden",
                "tracks": ["geometry"],
                "require_heldout": True,
                "require_manifest": True,
                "threshold_profile": "gold_v1",
                "geometry": {"depth_scale_m": 0.001},
            }
        ),
        encoding="utf-8",
    )
    _sign_pred(pred_dir, "depth_test", "m")

    res = score_task(task_dir / "task.json", pred_dir, compute_lpips=False)
    assert res["status"] == "PASS"
    geom = res["tracks"]["geometry"]
    assert geom["depth_covered_count"] == 2
    assert abs(geom["depth_mae_mm"]["mean"] - 15.0) < 0.1
    assert geom["mask_iou"]["mean"] == 1.0


def test_empty_heldout_required_returns_not_scored(tmp_path: Path):
    task_dir = tmp_path / "task"
    pred_dir = tmp_path / "pred"
    (task_dir / "hidden" / "photo").mkdir(parents=True)
    (pred_dir / "photo").mkdir(parents=True)
    (task_dir / "task.json").write_text(
        json.dumps(
            {
                "schema": "real2sim-benchmark/task/1.0",
                "task_id": "empty_ho",
                "visible_dir": "visible",
                "hidden_dir": "hidden",
                "tracks": ["photo"],
                "require_heldout": True,
                "require_manifest": False,
            }
        ),
        encoding="utf-8",
    )
    (pred_dir / "prediction.json").write_text(
        json.dumps({"task_id": "empty_ho", "method": "m", "files": []}), encoding="utf-8"
    )

    res = score_task(task_dir / "task.json", pred_dir, compute_lpips=False)
    assert res["status"] == "NOT_SCORED"
    assert res["tracks"]["photo"]["reason"] == "empty_heldout_reference"


def test_jpg_to_png_stem_match_and_shape_mismatch(tmp_path: Path):
    task_dir = tmp_path / "task"
    pred_dir = tmp_path / "pred"
    (task_dir / "hidden" / "photo").mkdir(parents=True)
    (pred_dir / "photo").mkdir(parents=True)

    im_ok = Image.new("RGB", (32, 24), (120, 140, 160))
    im_ok.save(task_dir / "hidden" / "photo" / "view_0.jpg")
    im_ok.save(pred_dir / "photo" / "view_0.png")

    Image.new("RGB", (32, 24), (10, 20, 30)).save(task_dir / "hidden" / "photo" / "view_1.png")
    Image.new("RGB", (64, 48), (10, 20, 30)).save(pred_dir / "photo" / "view_1.png")

    (task_dir / "task.json").write_text(
        json.dumps(
            {
                "schema": "real2sim-benchmark/task/1.0",
                "task_id": "ext_shape",
                "visible_dir": "visible",
                "hidden_dir": "hidden",
                "tracks": ["photo"],
                "require_heldout": True,
                "require_manifest": True,
                "threshold_profile": "gold_v1",
            }
        ),
        encoding="utf-8",
    )
    _sign_pred(pred_dir, "ext_shape", "m")

    res = score_task(task_dir / "task.json", pred_dir, compute_lpips=False)
    assert res["status"] == "PARTIAL"
    photo = res["tracks"]["photo"]
    assert photo["covered_count"] == 1
    assert len(photo["shape_mismatches"]) == 1
    assert photo["missing"] == []


def test_sha256_manifest_tamper_fails(tmp_path: Path):
    task_dir = tmp_path / "task"
    pred_dir = tmp_path / "pred"
    (task_dir / "hidden" / "photo").mkdir(parents=True)
    (pred_dir / "photo").mkdir(parents=True)

    Image.new("RGB", (16, 16), (100, 100, 100)).save(task_dir / "hidden" / "photo" / "a.png")
    Image.new("RGB", (16, 16), (100, 100, 100)).save(pred_dir / "photo" / "a.png")
    (task_dir / "task.json").write_text(
        json.dumps(
            {
                "schema": "real2sim-benchmark/task/1.0",
                "task_id": "sha_test",
                "visible_dir": "visible",
                "hidden_dir": "hidden",
                "tracks": ["photo"],
                "require_heldout": True,
                "require_manifest": True,
            }
        ),
        encoding="utf-8",
    )
    (pred_dir / "prediction.json").write_text(
        json.dumps(
            {
                "task_id": "sha_test",
                "method": "m",
                "files": [{"path": "photo/a.png", "sha256": "0" * 64}],
            }
        ),
        encoding="utf-8",
    )

    res = score_task(task_dir / "task.json", pred_dir, compute_lpips=False)
    assert res["manifest_check"]["ok"] is False
    assert res["status"] == "FAIL"


def test_droid_and_any2sim_adapters_and_batch_cli(tmp_path: Path, monkeypatch):
    # 1. Synthetic Pro2004 DROID run with distinct frames per step/cam (avoid visible/hidden leakage!)
    drun = tmp_path / "droid_run"
    for cam in ("ext1", "ext2", "wrist"):
        (drun / "ingest" / "frames" / cam).mkdir(parents=True)
        (drun / "sim" / cam).mkdir(parents=True)
    (drun / "depth").mkdir(parents=True)
    (drun / "objects").mkdir(parents=True)
    (drun / "gate").mkdir(parents=True)

    cam_offsets = {"ext1": 10, "ext2": 50, "wrist": 90}
    for i in range(6):
        for cam, off in cam_offsets.items():
            img = Image.new("RGB", (32, 24), (20 * i + off % 80, 60 + i * 7, 120 + off // 2))
            img.save(drun / "ingest" / "frames" / cam / f"{i:04d}.png")
            img.save(drun / "sim" / cam / f"{i:04d}.png")
            np.save(drun / "sim" / cam / f"{i:04d}_depth.npy", np.full((24, 32), 1.0, dtype=np.float16))
            # Class ID 10 = foreground object (must NOT be zeroed by >127 threshold!)
            lbl = np.full((24, 32), 2, dtype=np.uint8)
            lbl[6:18, 8:24] = 10
            Image.fromarray(lbl).save(drun / "sim" / cam / f"{i:04d}_label.png")

    np.savez_compressed(
        drun / "depth" / "ext1_f0.npz",
        depth=np.full((24, 32), 1.0, dtype=np.float32),
        valid=np.ones((24, 32), dtype=bool),
    )
    (drun / "depth" / "table.json").write_text(
        json.dumps({"z0": -0.05, "normal": [0.0, 0.0, 1.0]}), encoding="utf-8"
    )
    gt_m = np.zeros((1, 24, 32), dtype=bool)
    gt_m[0, 6:18, 8:24] = True
    np.savez_compressed(drun / "objects" / "masks.npz", masks=gt_m)
    (drun / "objects" / "objects.json").write_text(
        json.dumps({"table_z": -0.105, "grasped_ids": ["grasp0"], "objects": []}), encoding="utf-8"
    )
    (drun / "gate" / "gate.json").write_text(
        json.dumps({"support_z_from_grasps": -0.102, "grasps": [{"id": "grasp0", "close_step": 3}]}),
        encoding="utf-8",
    )
    (drun / "ingest" / "cameras.json").write_text(json.dumps({"cameras": {}}), encoding="utf-8")
    (drun / "ingest" / "trajectory.json").write_text(
        json.dumps({"n_steps": 6, "ee_pose6": [[0.1 * i, 0.0, 0.2, 0.0, 0.0, 0.0] for i in range(6)]}),
        encoding="utf-8",
    )
    (drun / "sim" / "grasp.json").write_text(
        json.dumps({"grasps": {"grasp0": {"hold_frac": 1.0, "release_err_cm": 2.38}}}), encoding="utf-8"
    )
    (drun / "cf_bowl_left_5cm").mkdir(parents=True)
    (drun / "cf_bowl_left_5cm" / "grasp.json").write_text(
        json.dumps({"grasps": {"grasp0": {"hold_frac": 0.0, "release_err_cm": 24.29}}}), encoding="utf-8"
    )

    d_task = tmp_path / "droid_task"
    d_pred = tmp_path / "droid_pred"
    exp_d = export_droid_benchmark_bundle(drun, d_task, d_pred, heldout_stride=5)
    assert exp_d["counts"]["heldout_frames"] == 6
    assert exp_d["counts"]["visible_frames"] == 12
    # Check mask extraction converted label 10 -> 255
    pm = np.asarray(Image.open(d_pred / "geometry" / "masks" / "ext1_0000.png"))
    assert int(pm.max()) == 255

    res_d = score_task(d_task / "task.json", d_pred, compute_lpips=False)
    assert res_d["manifest_check"]["ok"] is True
    assert res_d["leakage_check"]["ok"] is True
    assert res_d["tracks"]["photo"]["covered_count"] == 6
    assert res_d["tracks"]["geometry"]["mask_iou"]["mean"] == 1.0
    assert res_d["tracks"]["geometry"]["depth_covered_count"] == 1
    assert abs(res_d["tracks"]["geometry"]["planes"]["height_err_mm"] - 3.0) < 1e-2

    pred_meta = json.loads((d_pred / "prediction.json").read_text(encoding="utf-8"))
    rs = pred_meta["replay_summary"]
    assert rs["grasp_hold_fraction"] == 1.0
    assert abs(rs["release_error_m"] - 0.0238) < 1e-6
    assert rs["counterfactual_5cm_hold_fraction"] == 0.0
    # Replay track must stay in task.json even when sim eef_xyz is absent locally
    d_task_doc = json.loads((d_task / "task.json").read_text(encoding="utf-8"))
    assert "replay" in d_task_doc["tracks"]

    # 2. Synthetic Any2Sim package (with strict held-out default AND no fallback without opt-in)
    a_pkg = tmp_path / "a2s_scene" / "package"
    a_ren = tmp_path / "a2s_scene" / "renders"
    a_pkg.mkdir(parents=True)
    a_ren.mkdir(parents=True)
    in_img = tmp_path / "a2s_scene" / "in.png"
    ho_img = tmp_path / "a2s_scene" / "ho.png"
    Image.new("RGB", (32, 24), (100, 120, 140)).save(in_img)
    Image.new("RGB", (32, 24), (210, 180, 90)).save(ho_img)
    Image.new("RGB", (32, 24), (210, 180, 90)).save(a_ren / "same_cam_sim_ho0.png")
    (a_pkg / "scene_program.json").write_text(
        json.dumps(
            {
                "scene_id": "synth_a2s",
                "support_plane_z_m": 0.0,
                "cameras": [
                    {"frame_id": "in0", "is_heldout": False, "image_path": str(in_img)},
                    {"frame_id": "ho0", "is_heldout": True, "image_path": str(ho_img)},
                ],
            }
        ),
        encoding="utf-8",
    )
    eval_p = tmp_path / "a2s_scene" / "eval.json"
    eval_p.write_text(
        json.dumps(
            {
                "pkg_dir": str(a_pkg),
                "probe_summary": {"anti_shortcut": True},
                "same_camera_comparisons": [
                    {"frame_id": "ho0", "is_heldout": True, "sim_png_path": str(a_ren / "same_cam_sim_ho0.png")}
                ],
            }
        ),
        encoding="utf-8",
    )
    a_task = tmp_path / "a2s_task"
    a_pred = tmp_path / "a2s_pred"
    export_any2sim_eval_to_benchmark(eval_p, a_task, a_pred)
    res_a = score_task(a_task / "task.json", a_pred, compute_lpips=False)
    assert res_a["manifest_check"]["ok"] is True
    assert res_a["leakage_check"]["ok"] is True
    assert res_a["tracks"]["photo"]["covered_count"] == 1
    assert res_a["tracks"]["geometry"]["status"] == "NOT_SCORED"

    # Visible-only Any2Sim must NOT silently fall back to visible/photo
    a2_pkg = tmp_path / "a2s_vis_only" / "package"
    a2_pkg.mkdir(parents=True)
    (a2_pkg / "scene_program.json").write_text(
        json.dumps(
            {
                "scene_id": "vis_only",
                "cameras": [{"frame_id": "in0", "is_heldout": False, "image_path": str(in_img)}],
            }
        ),
        encoding="utf-8",
    )
    export_any2sim_eval_to_benchmark(a2_pkg, tmp_path / "a2_t", tmp_path / "a2_p")
    a2_doc = json.loads((tmp_path / "a2_t" / "task.json").read_text(encoding="utf-8"))
    assert a2_doc["require_heldout"] is True
    assert a2_doc["photo"]["reference_dir"] == "hidden/photo"

    # 3. real2sim_anything must NOT silently resize mismatched video frames
    import cv2

    r2sa_dir = tmp_path / "r2sa_run"
    (r2sa_dir / "delivery").mkdir(parents=True)
    (r2sa_dir / "replay").mkdir(parents=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw_src = cv2.VideoWriter(str(r2sa_dir / "delivery" / "cam0.mp4"), fourcc, 10.0, (64, 48))
    vw_rep = cv2.VideoWriter(str(r2sa_dir / "replay" / "cam0.mp4"), fourcc, 10.0, (32, 24))
    for i in range(6):
        vw_src.write(np.full((48, 64, 3), 40 + i * 20, dtype=np.uint8))
        vw_rep.write(np.full((24, 32, 3), 40 + i * 20, dtype=np.uint8))
    vw_src.release()
    vw_rep.release()
    export_real2sim_anything_to_benchmark(r2sa_dir, tmp_path / "r2sa_t", tmp_path / "r2sa_p", heldout_stride=3)
    r2sa_res = score_task(tmp_path / "r2sa_t" / "task.json", tmp_path / "r2sa_p", compute_lpips=False)
    assert r2sa_res["tracks"]["photo"]["shape_mismatches"]
    assert r2sa_res["tracks"]["photo"]["covered_count"] == 0

    # 4. Batch CLI
    suite_p = tmp_path / "suite.json"
    suite_p.write_text(
        json.dumps(
            {
                "items": [
                    {"task": str(d_task / "task.json"), "prediction": str(d_pred)},
                    {"task": str(a_task / "task.json"), "prediction": str(a_pred)},
                ]
            }
        ),
        encoding="utf-8",
    )
    batch_out = tmp_path / "batch_out.json"
    monkeypatch.setattr(
        sys, "argv", ["r2s-score", "batch", "--manifest", str(suite_p), "--out", str(batch_out), "--no-lpips"]
    )
    assert cli_main() == 0
    bdoc = json.loads(batch_out.read_text(encoding="utf-8"))
    assert bdoc["total"] == 2
