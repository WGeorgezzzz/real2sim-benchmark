# Real2Sim Benchmark v1.0

Protocol and scorer for evaluating Real2Sim systems on four separate questions:

1. Does the rendered scene match held-out photos and videos?
2. Does the reconstructed geometry preserve masks, depth, planes, point clouds, and object poses?
3. Does the physical scene replay recorded robot actions, contacts, and MuJoCo stability checks?
4. Does a fixed set of policies rank in simulation as it does on the real robot?

All four tracks remain strictly separate. The benchmark never merges them into a single composite score.

## What v1.0 adds

- **Result schema `real2sim-benchmark/result/1.0`** with explicit `PASS`, `FAIL`, `PARTIAL`, and `NOT_SCORED` status semantics.
- **Integrity gating**: schema validation, mandatory SHA-256 manifest checking, and visible/hidden leakage checking.
- **Zero-trust policy evaluation**: real trial outcomes live strictly in `hidden/policy/real_eval.json`, never in the method's prediction file.
- **Automated MuJoCo physics probe**: inspects `physics/scene.xml` for floating objects, initial penetration, and settle drift.
- **Named threshold profiles**: `gold_v1`, `strict_photo`, `embodied_replay`, `embodiment_free`, and `diagnostic_only`.
- **Self-contained reporting**: JSON, Markdown, and offline HTML reports with inline SVG charts (status matrix, per-camera dot-range plots, log1p error panels, and integrity table).
- **Deterministic synthetic selftest**: `synthetic_golden_v1` with 6 discriminating methods (`oracle_exact`, `good_real2sim`, `pretty_render_bad_physics`, `good_physics_bad_visual`, `policy_rank_flipper`, `tampered_cheater`).

## Quick start

```powershell
python -m pip install -e .[full]
python -m pytest -q
```

## CLI commands

All five `r2s-score` subcommands:

```powershell
# 1. Validate task and prediction integrity (exit 0 ok, 1 fail)
r2s-score validate --task path/to/task.json --prediction path/to/prediction --out validation.json

# 2. Score one task/prediction pair (exit 0 PASS, 1 FAIL, 2 PARTIAL/NOT_SCORED)
r2s-score score --task path/to/task.json --prediction path/to/prediction --profile gold_v1 --out result.json
r2s-score score --task path/to/task.json --prediction path/to/prediction --no-lpips --out result.json

# 3. Batch-score a suite manifest JSON (exit 0 scored, 1 strict failure, 2 zero scored)
r2s-score batch --manifest suite.json --profile gold_v1 --strict --out batch_summary.json

# 4. Build JSON, Markdown, and self-contained HTML comparison reports
r2s-score compare --results r1/result.json r2/result.json --out-json report.json --out-md report.md --out-html report.html --title "My Real2Sim Eval"

# 5. Run the deterministic 6-method synthetic selftest suite (exit 0 all expectations met, 1 otherwise)
r2s-score selftest --out-dir ./selftest_out
```

## Public benchmark tracks

- [Real2SimLab](https://mekawire.com/papers/real2simlab-a-unified-platform-for-real-to-simulation-transfer-2611-34849) is the common adapter layer.
- [Momentum Real2Sim benchmark](https://www.real2sim.bot/) provides DROID Panda episodes with synchronized video, calibration, commands, and instructions.
- [YUBI-Real2Sim](https://research.airoa.io/publications/yubi-real2sim/) provides a wrist-camera policy-ranking track.
- [ROSE](https://rose-project-2025.github.io/) provides casual-video scene, object, and trajectory reconstruction tasks.

The repository stores protocols, schemas, adapters, and scorers. It does not redistribute third-party videos or robot policy weights.
