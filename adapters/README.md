# Adapters

Adapters convert external Real2Sim outputs and public episode runs into the `real2sim-benchmark` v1.0 task and prediction contracts (`require_heldout: true`, `require_manifest: true`, SHA-256 file digests).

## Implemented adapters

- `droid_episode.py`: Exports a `Pro2004-a11/real2sim-droid` episode run into a zero-leak v1.0 bundle (`task.json` + `prediction/`). Supports `steps_filter`, explicit `eval_size` (with opt-in `resize_prediction_to_eval_size=False` default), binary foreground mask conversion (`label >= 10`), real metric depth (`depth/<cam>_f<step>.npz`), hidden union mask (`objects/masks.npz`), support planes (`hidden/geometry/planes.json` & `geometry/planes.json`), exact Polymetis `panda_link8` FK (`real2sim.gate.fk_flange`), grasped `object_xyz`, and `contact_events`. Always retains `replay` in `tracks` whenever hidden `eef_xyz` exists.
- `real2sim_droid.py`: Thin re-export wrapper (`export_droid_benchmark_bundle`, `make_task`) plus `convert_run` to preserve raw `compare/metrics.json`.
- `any2sim_package.py`: Exports an Any2Sim v2.0 `*_eval.json` report or `package/` directory into a v1.0 embodiment-free bundle. Defaults strictly to `require_heldout=True` and `reference_dir="hidden/photo"`; visible-only fallback requires explicit `allow_visible_only_diagnostic=True` and sets `threshold_profile="diagnostic_only"` + `split_mode="visible_only_diagnostic"`. Also tracks `geometry/planes.json`, `geometry/masks/*.png`, `geometry/depth/*.npy`, and `replay/trajectory.json` settle failure buckets when present.
- `real2sim_anything.py`: Exports a `ucwxb/Real2Sim-Anything` run directory with disjoint `heldout_stride` splitting. Disables silent resizing by default (`allow_resize=False`) so shape mismatches are reported honestly, and logs `resized_frames_count` in `prediction.json`.

## Planned adapters

- `momentum_droid.py` for the ten-episode Panda benchmark
- `yubi.py` for the public YUBI release profiles
- `rose.py` for casual-video object and trajectory tasks

Third-party data and gated policy weights are never committed to this repository.
