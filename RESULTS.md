# Results (v1.0)

Updated 2026-12-28 (UTC+8). Scorer upgraded to `real2sim-benchmark/result/1.0` with strict `PASS / FAIL / PARTIAL / NOT_SCORED` verdicts, threshold profiles (`gold_v1`), mandatory SHA-256 manifest enforcement, visible/hidden leakage checking, far-plane depth separation (`max_depth_m=10.0 m`), zero-trust `hidden/policy/real_eval.json`, real `LPIPS` (AlexNet on `4090-48-1`), headless MuJoCo physics probe, 6-method synthetic discrimination suite, and inline-SVG comparison reports.

## Automated Verification

- Local `real2sim-benchmark` pytest (`run_tests.ps1`): `15/15` passed
- Local `r2s-score.exe selftest` (6-method synthetic suite): `6/6` passed (`oracle_exact=PASS`, `good_real2sim=PASS`, `pretty_render_bad_physics=FAIL`, `good_physics_bad_visual=FAIL`, `policy_rank_flipper=FAIL`, `tampered_cheater=FAIL manifest_ok=false`)
- Remote `4090-48-1` v1.0 scoring with `skimage` + `lpips`: all manifests `OK`, all split leakage checks `OK`

## Same-Episode DROID `IRIS+7dfa2da3` Evaluation (`gold_v1`, separate tracks)

| Run | Overall | Photo (`cov`) | PSNR (dB) | SSIM | LPIPS | Temporal Err | Geometry | Mask IoU | Depth MAE (mm) | FG Depth MAE (mm) | Far Excl. | Unclipped Depth (mm) | Plane Err (mm) | Replay | EEF RMSE (mm) | Settle Shift (mm) | Hold / Rel (mm) / CF 5cm / Contact Err |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| Pro2004 full (`1280×720`) | **FAIL** | FAIL (`93/93`) | `7.3491` | `0.4544` | `0.7021` | `0.0924` | FAIL (`1/1`) | `0.2927` | `491.94` | `420.25` | `1.91%` | `6853.80` | `3.00` | **PASS** (`151/151`) | `2.6928` | N/S | `1.00` / `23.79` / `0.00` / `4` |
| Pro2004 common-15 (`640×360`) | **FAIL** | FAIL (`15/15`) | `7.3059` | `0.3790` | `0.6653` | `0.1827` | FAIL (`1/1`) | `0.2922` | `491.77` | `420.40` | `1.90%` | `6818.71` | `3.00` | **PASS** (`151/151`) | `2.6928` | N/S | `1.00` / `23.79` / `0.00` / `4` |
| Any2Sim Baseline A (`640×360`) | **FAIL** | FAIL (`15/15`) | `6.0625` | `0.4166` | `0.8035` | `0.1463` | FAIL (`0/1`) | N/S | N/S | N/S | N/S | N/S | `1679.39` | PARTIAL (`0/151`) | N/S | `0.6747` | N/S |
| Any2Sim Fixed-Depth B (`640×360`) | **FAIL** | FAIL (`15/15`) | `7.1110` | `0.4262` | `0.7031` | `0.1400` | PARTIAL (`0/1`) | N/S | N/S | N/S | N/S | N/S | `0.00` | PARTIAL (`0/151`) | N/S | `0.1290` | N/S |

## Key Findings

- Switching from v0.2 completeness-only `PASS` to v1.0 threshold-gated scoring honestly flags that **neither** Pro2004 nor Any2Sim reaches photorealistic quality on DROID (`PSNR 6.06–7.35 dB` vs `18.0 dB` gate; `LPIPS 0.665–0.803` vs `0.35` gate).
- Fixing Any2Sim's DROID `.npz` depth ingest and `gate.json` `support_z_from_grasps` anchor improved support-plane error from `1679.39 mm` to `0.00 mm`, reduced `gravity_settle_3s` shift from `0.6747 mm` to `0.1290 mm`, raised held-out PSNR by `+1.0485 dB`, raised SSIM by `+0.0096`, and improved LPIPS by `-0.1004`.
- Pro2004 passes `replay` cleanly (`EEF FK RMSE 2.6928 mm`, `grasp_hold 1.00`, `release_err 23.79 mm`, `counterfactual_5cm_hold 0.00`, `first_contact_step_error 4`). Its raw depth error (`6853.80 mm`) was inflated by `1.91%` far-plane sky pixels (`335.5 m`); even after excluding sky pixels above `10.0 m`, in-range depth MAE is `491.94 mm` (`420.25 mm` foreground), honestly failing the `50 mm` gate.

## Reports and Artifacts

- Summary JSON: `results/run_20261228_v1_summary.json`
- DROID v1.0 comparison report: `D:/embodied/outputs/real2sim-benchmark-results/v1_20261228/scores_v1/droid_v1_comparison.html` (and `.md`, `.json`)
- Synthetic 6-method selftest report: `D:/embodied/outputs/real2sim-benchmark-results/v1_20261228/selftest/selftest_report.html`
- Prior 9-project sweep report: `D:/embodied/outputs/real2sim-benchmark-results/ANY2SIM_VS_9PROJECTS_FULL_BENCH_20261228.md`
