from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from real2sim_benchmark.cli import main as cli_main
from real2sim_benchmark.integrity import (
    check_split_leakage,
    sha256_file,
    validate_bundle,
    verify_prediction_manifest,
)
from real2sim_benchmark.metrics import (
    chamfer_and_fscore,
    contact_metrics,
    depth_metrics,
    masked_psnr,
    masked_ssim,
    plane_error,
    policy_metrics,
    pose_errors,
    reprojection_error_px,
    ssim,
    temporal_consistency_error,
)
from real2sim_benchmark.physics_probe import run_mujoco_scene_probe
from real2sim_benchmark.profiles import resolve_thresholds
from real2sim_benchmark.scorer import score_task
from real2sim_benchmark.synthetic_suite import run_synthetic_selftest


def _sign_manifest(pred_dir: Path, task_id: str, method: str, extra: dict | None = None) -> None:
    files = []
    for fp in sorted(pred_dir.rglob("*")):
        if fp.is_file() and fp.name != "prediction.json":
            files.append({"path": fp.relative_to(pred_dir).as_posix(), "sha256": sha256_file(fp)})
    doc = {"task_id": task_id, "method": method, "files": files}
    if extra:
        doc.update(extra)
    (pred_dir / "prediction.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _make_photo_task(tmp_path: Path, *, all_black_pred: bool = False) -> tuple[Path, Path]:
    t_dir = tmp_path / "task"
    p_dir = tmp_path / "pred"
    (t_dir / "visible" / "photo").mkdir(parents=True)
    (t_dir / "hidden" / "photo").mkdir(parents=True)
    (t_dir / "hidden" / "masks").mkdir(parents=True)
    (p_dir / "photo").mkdir(parents=True)

    rng = np.random.default_rng(7)
    base = np.linspace(40, 210, 48, dtype=np.float32)[:, None, None]
    grad = np.broadcast_to(base, (48, 64, 3)).copy()
    grad[..., 1] = np.linspace(20, 220, 64, dtype=np.float32)[None, :]

    # Distinct visible image
    vis = np.clip(255.0 - grad, 0, 255).astype(np.uint8)
    Image.fromarray(vis).save(t_dir / "visible" / "photo" / "cam0_0001.png")

    for step in (0, 5):
        img = np.clip(grad + step * 6 + rng.normal(0, 2, grad.shape), 0, 255).astype(np.uint8)
        Image.fromarray(img).save(t_dir / "hidden" / "photo" / f"cam0_{step:04d}.png")
        mask = np.zeros((48, 64), dtype=np.uint8)
        mask[12:36, 16:48] = 255
        Image.fromarray(mask).save(t_dir / "hidden" / "masks" / f"cam0_{step:04d}.png")
        if all_black_pred:
            Image.fromarray(np.zeros_like(img)).save(p_dir / "photo" / f"cam0_{step:04d}.png")
        else:
            Image.fromarray(img).save(p_dir / "photo" / f"cam0_{step:04d}.png")

    (t_dir / "task.json").write_text(
        json.dumps(
            {
                "schema": "real2sim-benchmark/task/1.0",
                "task_id": "photo_t1",
                "visible_dir": "visible",
                "hidden_dir": "hidden",
                "require_heldout": True,
                "require_manifest": True,
                "threshold_profile": "gold_v1",
                "tracks": ["photo"],
            }
        ),
        encoding="utf-8",
    )
    _sign_manifest(p_dir, "photo_t1", "m_test")
    return t_dir / "task.json", p_dir


def test_profiles_resolution_and_unknown_raises():
    name, th = resolve_thresholds({"threshold_profile": "strict_photo"})
    assert name == "strict_photo"
    assert th["photo"]["min_psnr_db"] == 24.0

    name2, th2 = resolve_thresholds({"threshold_profile": "gold_v1", "thresholds": {"photo": {"min_psnr_db": 22.0}}})
    assert name2 == "gold_v1"
    assert th2["photo"]["min_psnr_db"] == 22.0
    assert th2["photo"]["min_ssim"] == 0.70

    name3, th3 = resolve_thresholds({"threshold_profile": "gold_v1"}, profile_override="diagnostic_only")
    assert name3 == "diagnostic_only"
    assert th3["photo"] == {}

    with pytest.raises(ValueError):
        resolve_thresholds({"threshold_profile": "no_such_profile"})


def test_all_black_prediction_fails_thresholds(tmp_path: Path):
    task_json, pred_dir = _make_photo_task(tmp_path, all_black_pred=True)
    res = score_task(task_json, pred_dir, compute_lpips=False)
    assert res["schema"] == "real2sim-benchmark/result/1.0"
    assert res["status"] == "FAIL"
    assert res["tracks"]["photo"]["status"] == "FAIL"
    assert res["tracks"]["photo"]["threshold_failures"]


def test_manifest_missing_tampered_unlisted_and_traversal(tmp_path: Path):
    task_json, pred_dir = _make_photo_task(tmp_path, all_black_pred=False)

    # 1. Valid passes
    ok_res = score_task(task_json, pred_dir, compute_lpips=False)
    assert ok_res["status"] == "PASS"
    assert ok_res["manifest_check"]["ok"] is True

    # 2. Tamper 1 byte in scored PNG
    target = pred_dir / "photo" / "cam0_0000.png"
    orig_bytes = target.read_bytes()
    target.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
    res_t = score_task(task_json, pred_dir, compute_lpips=False)
    assert res_t["status"] == "FAIL"
    assert res_t["manifest_check"]["ok"] is False
    target.write_bytes(orig_bytes)

    # 3. Missing files manifest
    pred_meta_p = pred_dir / "prediction.json"
    orig_meta = json.loads(pred_meta_p.read_text(encoding="utf-8"))
    pred_meta_p.write_text(json.dumps({"task_id": "photo_t1", "method": "m_test"}), encoding="utf-8")
    res_m = score_task(task_json, pred_dir, compute_lpips=False)
    assert res_m["status"] == "FAIL"
    assert res_m["manifest_check"]["ok"] is False

    # 4. Empty files list when files exist
    pred_meta_p.write_text(json.dumps({"task_id": "photo_t1", "method": "m_test", "files": []}), encoding="utf-8")
    res_e = score_task(task_json, pred_dir, compute_lpips=False)
    assert res_e["status"] == "FAIL"
    assert res_e["manifest_check"]["ok"] is False

    # 5. Unlisted scored file
    partial_meta = dict(orig_meta)
    partial_meta["files"] = [orig_meta["files"][0]]
    pred_meta_p.write_text(json.dumps(partial_meta), encoding="utf-8")
    res_u = score_task(task_json, pred_dir, compute_lpips=False)
    assert res_u["status"] == "FAIL"
    assert res_u["manifest_check"]["ok"] is False
    assert res_u["manifest_check"]["unlisted_scored_files"]

    # 6. Path traversal blocked
    trav_chk = verify_prediction_manifest(
        pred_dir,
        {"files": [{"path": "../task/task.json", "sha256": "0" * 64}]},
        require_manifest=True,
    )
    assert trav_chk["ok"] is False


def test_split_leakage_detection(tmp_path: Path):
    task_json, pred_dir = _make_photo_task(tmp_path)
    t_dir = task_json.parent
    # Copy hidden frame into visible with a different filename -> content hash collision!
    src = t_dir / "hidden" / "photo" / "cam0_0000.png"
    dst = t_dir / "visible" / "photo" / "sneaky_copy.png"
    dst.write_bytes(src.read_bytes())

    leak = check_split_leakage(t_dir, json.loads(task_json.read_text(encoding="utf-8")))
    assert leak["ok"] is False
    assert leak["duplicate_hashes"]

    res = score_task(task_json, pred_dir, compute_lpips=False)
    assert res["status"] == "FAIL"
    assert res["leakage_check"]["ok"] is False


def test_zero_trust_policy_rejects_self_reported_real_success(tmp_path: Path):
    t_dir = tmp_path / "task"
    p_dir = tmp_path / "pred"
    t_dir.mkdir()
    p_dir.mkdir()
    (t_dir / "task.json").write_text(
        json.dumps(
            {
                "schema": "real2sim-benchmark/task/1.0",
                "task_id": "pol_t1",
                "visible_dir": "visible",
                "hidden_dir": "hidden",
                "require_heldout": True,
                "require_manifest": True,
                "tracks": ["policy"],
            }
        ),
        encoding="utf-8",
    )
    # Prediction self-reports matching real_success and sim_success without hidden/policy/real_eval.json
    (p_dir / "policy.json").write_text(
        json.dumps({"real_success": [1, 1, 0, 1], "sim_success": [1, 1, 0, 1]}),
        encoding="utf-8",
    )
    _sign_manifest(p_dir, "pol_t1", "self_reporter")
    res = score_task(t_dir / "task.json", p_dir, compute_lpips=False)
    assert res["tracks"]["policy"]["status"] == "NOT_SCORED"
    assert res["tracks"]["policy"]["reason"] == "hidden_real_policy_reference_missing"


def test_core_metrics_and_mujoco_probe(tmp_path: Path):
    # Photo masked + temporal + small image ssim
    a = np.full((10, 10, 3), 0.5, dtype=np.float32)
    b = a.copy()
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 2:8] = True
    assert ssim(a, b) == 1.0
    assert masked_psnr(a, b, mask) == 100.0
    assert masked_ssim(a, b, mask) == 1.0
    assert temporal_consistency_error([a, a], [b, b]) == 0.0

    # Depth metrics
    ref_d = np.full((16, 16), 1.0, dtype=np.float32)
    pred_d = np.full((16, 16), 1.02, dtype=np.float32)
    dm = depth_metrics(ref_d, pred_d)
    assert abs(dm["mae_mm"] - 20.0) < 1e-3
    assert dm["delta_1_05"] == 1.0

    # Chamfer & plane & pose & reproj & contacts
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    ch = chamfer_and_fscore(pts, pts + np.array([0.005, 0, 0]))
    assert abs(ch["chamfer_l1_mm"] - 5.0) < 1e-3
    assert ch["fscore_10mm"] == 1.0

    pe = plane_error({"support_z_m": 0.0, "normal": [0, 0, 1]}, {"support_z_m": 0.01, "normal": [0, 0, -1]})
    assert abs(pe["height_err_mm"] - 10.0) < 1e-3
    assert abs(pe["normal_err_deg"]) < 1e-3

    po = pose_errors(
        {"objects": [{"id": "cup", "pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}]},
        {"objects": [{"id": "cup", "pos": [0.01, 0, 0], "quat_wxyz": [1, 0, 0, 0]}]},
    )
    assert abs(po["trans_err_mm"]["mean"] - 10.0) < 1e-3

    rp = reprojection_error_px([[10, 10], [20, 20]], [[13, 14], [20, 20]])
    assert abs(rp["mean_px"] - 2.5) < 1e-6

    cm = contact_metrics(
        {"first_contact_step": 10, "contact_order": ["table", "cup"]},
        {"first_contact_step": 12, "contact_order": ["table", "bowl", "cup"]},
    )
    assert cm["first_contact_step_error"] == 2
    assert abs(cm["contact_order_agreement"] - (2.0 / 3.0)) < 1e-6

    # Policy metrics including constant-array safety and perturbation flips
    pm = policy_metrics([0.2, 0.5, 0.8], [0.25, 0.55, 0.75], perturbed_sim_rates=[0.6, 0.5, 0.75])
    assert pm["pairwise_ranking_agreement"] == 1.0
    assert pm["perturbation_ranking_flips"] == 1
    pm_const = policy_metrics([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    assert pm_const["spearman_rho"] is None

    # MuJoCo scene probe: stable vs floating
    stable_xml = tmp_path / "stable.xml"
    stable_xml.write_text(
        '<mujoco><worldbody><geom type="plane" size="1 1 0.1"/>'
        '<body name="box" pos="0 0 0.05"><freejoint/><geom type="box" size="0.05 0.05 0.05"/></body>'
        '</worldbody></mujoco>',
        encoding="utf-8",
    )
    sp = run_mujoco_scene_probe(stable_xml, settle_seconds=1.0)
    assert sp["available"] is True
    assert sp["ok"] is True
    assert sp["floating_objects"] == 0

    float_xml = tmp_path / "float.xml"
    float_xml.write_text(
        '<mujoco><worldbody><geom type="plane" size="1 1 0.1"/>'
        '<body name="box" pos="0 0 0.40"><freejoint/><geom type="box" size="0.05 0.05 0.05"/></body>'
        '</worldbody></mujoco>',
        encoding="utf-8",
    )
    fp = run_mujoco_scene_probe(float_xml, settle_seconds=1.0)
    assert fp["available"] is True
    assert fp["ok"] is False
    assert fp["floating_objects"] == 1
    assert fp["max_settle_shift_mm"] > 200.0


def test_cli_exit_codes_and_selftest(tmp_path: Path, monkeypatch):
    task_json, pred_dir = _make_photo_task(tmp_path, all_black_pred=False)
    out_ok = tmp_path / "out_ok.json"

    # validate -> 0
    monkeypatch.setattr(sys, "argv", ["r2s-score", "validate", "--task", str(task_json), "--prediction", str(pred_dir)])
    assert cli_main() == 0

    # score PASS -> 0
    monkeypatch.setattr(
        sys,
        "argv",
        ["r2s-score", "score", "--task", str(task_json), "--prediction", str(pred_dir), "--out", str(out_ok), "--no-lpips"],
    )
    assert cli_main() == 0

    # score FAIL (all black) -> 1
    t_bad, p_bad = _make_photo_task(tmp_path / "bad", all_black_pred=True)
    out_bad = tmp_path / "out_bad.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["r2s-score", "score", "--task", str(t_bad), "--prediction", str(p_bad), "--out", str(out_bad), "--no-lpips"],
    )
    assert cli_main() == 1

    # batch --strict -> 1 when one fails
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "items": [
                    {"task": str(task_json), "prediction": str(pred_dir)},
                    {"task": str(t_bad), "prediction": str(p_bad)},
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["r2s-score", "batch", "--manifest", str(manifest), "--out", str(tmp_path / "batch.json"), "--strict", "--no-lpips"],
    )
    assert cli_main() == 1

    # compare -> 0
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "r2s-score",
            "compare",
            "--results",
            str(out_ok),
            str(out_bad),
            "--out-json",
            str(tmp_path / "cmp.json"),
            "--out-md",
            str(tmp_path / "cmp.md"),
            "--out-html",
            str(tmp_path / "cmp.html"),
        ],
    )
    assert cli_main() == 0
    assert (tmp_path / "cmp.html").is_file()

    # selftest -> 0
    st = run_synthetic_selftest(tmp_path / "selftest")
    assert st["ok"] is True
    assert st["passed_count"] == 6


def test_depth_far_plane_exclusion_and_fg_depth_mae(tmp_path: Path):
    t_dir = tmp_path / "task"
    p_dir = tmp_path / "pred"
    (t_dir / "hidden" / "depth").mkdir(parents=True)
    (t_dir / "hidden" / "masks").mkdir(parents=True)
    (p_dir / "geometry" / "depth").mkdir(parents=True)
    (p_dir / "geometry" / "masks").mkdir(parents=True)

    ref_d = np.full((10, 10), 1.0, dtype=np.float32)
    pred_d = np.full((10, 10), 1.02, dtype=np.float32)  # 20 mm error in-range
    # Far-plane sky pixel at 335.5 m (background outside foreground mask)
    pred_d[0, 0] = 335.5
    # Foreground region has 10 mm error
    fg_mask = np.zeros((10, 10), dtype=np.uint8)
    fg_mask[4:8, 4:8] = 255
    pred_d[4:8, 4:8] = 1.01

    np.save(t_dir / "hidden" / "depth" / "ext1_0000.npy", ref_d)
    np.save(p_dir / "geometry" / "depth" / "ext1_0000.npy", pred_d)
    Image.fromarray(fg_mask).save(t_dir / "hidden" / "masks" / "ext1_0000.png")
    Image.fromarray(fg_mask).save(p_dir / "geometry" / "masks" / "ext1_0000.png")

    (t_dir / "task.json").write_text(
        json.dumps(
            {
                "schema": "real2sim-benchmark/task/1.0",
                "task_id": "depth_far_plane",
                "visible_dir": "visible",
                "hidden_dir": "hidden",
                "tracks": ["geometry"],
                "require_heldout": True,
                "require_manifest": True,
                "threshold_profile": "gold_v1",
                "geometry": {"max_depth_m": 10.0},
            }
        ),
        encoding="utf-8",
    )
    _sign_manifest(p_dir, "depth_far_plane", "m_depth")

    res = score_task(t_dir / "task.json", p_dir, compute_lpips=False)
    assert res["status"] == "PASS"
    geom = res["tracks"]["geometry"]
    assert geom["depth_max_m"] == 10.0
    assert abs(geom["far_plane_excluded_fraction"]["mean"] - 0.01) < 1e-6
    assert geom["depth_mae_mm"]["mean"] < 20.0
    assert geom["unclipped_depth_mae_mm"]["mean"] > 3000.0
    assert abs(geom["fg_depth_mae_mm"]["mean"] - 10.0) < 1e-3
