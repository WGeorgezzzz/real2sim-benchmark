# Real2Sim Benchmark Protocol v1.0

## 1. Task contract

Each task directory contains `task.json`, `visible/`, `hidden/`, and a license record. A reconstruction method may read only `visible/` and public task metadata. The scorer owns `hidden/` and executes only after the prediction directory is frozen.

- Visible inputs may include RGB frames or video, timestamps, camera intrinsics and extrinsics, robot commands, task instructions, and robot models.
- Hidden references hold held-out RGB frames (`hidden/photo`), binary masks (`hidden/masks`), metric depth (`hidden/depth`), geometry references (`hidden/geometry/points.npy`, `hidden/geometry/planes.json`, `hidden/geometry/poses.json`), recorded replay trajectories and contact events (`hidden/replay/trajectory.json`), and frozen real-world policy trials (`hidden/policy/real_eval.json`).

## 2. Prediction contract and integrity

A prediction directory must contain `prediction.json` conforming to `real2sim-benchmark/prediction/1.0`. Every generated artifact must be listed in `files` with its relative path and SHA-256 digest.

Before scoring tracks, the integrity checker verifies:

1. **Schema validation**: task and prediction JSON conform to required v1.0 fields.
2. **SHA-256 manifest verification**: when `require_manifest` is enabled, missing, malformed, or tampered files fail `manifest_check` and force overall status `FAIL`.
3. **Visible/hidden leakage check**: checks that visible and held-out splits do not share duplicate frames or matching hashes.

## 3. Four independent tracks

The scorer keeps all four tracks strictly separate and never merges them into a single composite score.

### Photo fidelity (`photo`)

- Same-camera PSNR (dB) summary stats (`mean`, `median`, `min`, `max`, `p05`, `p95`), SSIM, and optional LPIPS.
- Per-camera breakdowns (`by_camera`), temporal consistency error, and masked foreground/background PSNR (`fg_psnr_db`, `bg_psnr_db`).
- Missing frames and shape mismatches are reported explicitly; missing references are never treated as zero scores.

### Geometry and layout (`geometry`)

- Object mask IoU and metric depth errors (`depth_mae_mm`, `depth_rmse_mm`, `depth_abs_rel`, `depth_delta_1_05`), plus `fg_depth_mae_mm` when a matching foreground mask exists. Simulator far-plane sky pixels above `geometry.max_depth_m` (default `10.0 m`) are excluded from primary in-range depth MAE while `far_plane_excluded_fraction` and `unclipped_depth_mae_mm` are always reported explicitly.
- Optional 3D point-cloud Chamfer L1 and F-score at 10 mm (`chamfer`), support-plane height and normal error (`planes`), object pose translation/rotation error and match ratio (`poses`), and camera reprojection error (`reprojection`).

### Recorded-action replay (`replay`)

- End-effector RMSE (`eef_rmse_mm`), object trajectory RMSE (`object_rmse_mm`), and final object error (`final_object_err_mm`).
- Manipulation metrics: grasp hold fraction, release error, counterfactual 5 cm lift hold fraction, first-contact step error, and contact-order agreement.
- Automated MuJoCo physics probe on `prediction_dir/physics/scene.xml`: settle shift, settle tilt, initial penetration, and floating-object detection.

### Policy agreement (`policy`)

- Zero-trust comparison against `hidden/policy/real_eval.json`: real and simulated mean success rates with denominators, mean absolute rate error, pairwise ranking agreement, Spearman rho, Kendall tau, Pearson r, and ranking flips under visual perturbations.

## 4. Threshold profiles

Profiles control which checks gate `PASS` vs `FAIL`:

- `gold_v1`: full v1.0 gate across photo, geometry, replay, physics probe, and policy agreement.
- `strict_photo`: tighter photometric thresholds for visual-fidelity qualification.
- `embodied_replay`: emphasizes trajectory tracking, contact events, grasp hold, and MuJoCo settle stability.
- `embodiment_free`: evaluates static scene reconstruction (photo and geometry) without requiring robot replay or policy trials.
- `diagnostic_only`: computes and records all available metrics for debugging without hard threshold gating.

## 5. Status semantics

- `PASS`: all required tracks are present, integrity checks pass, and every active profile threshold is satisfied.
- `FAIL`: integrity check fails (`manifest_check`, `schema_check`, or `leakage_check`) or one or more active track thresholds fail.
- `PARTIAL`: some required metrics are computed without threshold failure, but one or more required references, files, or modalities are missing.
- `NOT_SCORED`: no valid reference/prediction comparison can be performed under the task contract.

## 6. CLI workflow

The `r2s-score` entry point provides five subcommands:

- `validate`: verify bundle schema, SHA-256 manifest, and leakage before scoring.
- `score`: evaluate one task/prediction pair under an optional `--profile` (`--no-lpips` skips LPIPS).
- `batch`: evaluate a suite manifest JSON with optional `--profile`, `--strict`, and `--no-lpips`.
- `compare`: emit separate-track JSON, Markdown, and self-contained HTML reports with inline SVG charts.
- `selftest`: generate and score the deterministic 6-method `synthetic_golden_v1` regression suite.
