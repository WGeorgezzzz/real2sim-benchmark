# Gold-standard checklist (v1.0)

A Real2Sim evaluation result meets the v1.0 gold standard only when every item below is recorded and verified.

- Dataset revision and license metadata in `task.json`
- Method commit, checkpoint, or container digest recorded alongside frozen predictions
- Disjoint visible and hidden sample counts passing the automated leakage check
- Complete SHA-256 manifest in `prediction.json` passing `manifest_check` (`require_manifest: true`)
- Explicit threshold profile declared (`gold_v1`, `strict_photo`, `embodied_replay`, `embodiment_free`, or `diagnostic_only`)
- Photo metrics on every required held-out frame, broken down by camera, with missing frames reported explicitly
- Geometry metrics on every required view (masks, metric depth, and available point clouds, planes, poses, and reprojection)
- Replay metrics with trajectory denominators, contact events, grasp/release/counterfactual fractions, and MuJoCo physics-probe results
- Policy metrics computed against frozen `hidden/policy/real_eval.json` with trial counts, ranking agreement, correlation, and perturbation flips
- Strict `PASS` / `FAIL` / `PARTIAL` / `NOT_SCORED` status and full `threshold_failures` and `failure_reasons` lists
- Reproduction verified against the deterministic 6-method `r2s-score selftest` suite

Photometric, geometric, replay, and policy metrics are never merged into one composite score. Comparison reports publish every track, threshold, and denominator separately.
