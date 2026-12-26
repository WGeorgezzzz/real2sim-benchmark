# Real2Sim Benchmark Protocol v0.1

## 1. Task contract

Each task has `visible/`, `hidden/`, `task.json`, and a license record. A method may read only `visible/` and the public task metadata. The scorer owns `hidden/` and runs after the method output is frozen.

The visible input may include RGB images or video, timestamps, camera intrinsics and extrinsics, robot commands, a task instruction, and a robot model. Hidden references may include held-out frames, segmentation masks, depth, object poses, room planes, contact states, and policy outcomes.

## 2. Method output

A method must emit a prediction directory with a `prediction.json` file. It may contain a scene package, rendered frames, object masks, depth, replay trajectories, and policy results. Every generated file must be listed with a SHA-256 digest and its parent input.

## 3. Tracks

### Photo and video fidelity

Reports same-camera PSNR, SSIM, LPIPS when available, frame coverage, temporal consistency, and a masked foreground/background breakdown. The scorer never treats a missing reference frame as a zero score.

### Geometry and layout

Reports camera reprojection error, room-plane error, object mask IoU, depth MAE, ADD-S or pose error when references exist, 3D Chamfer when point clouds exist, and held-out-view coverage. A best-view score cannot hide the worst input view.

### Recorded-action replay

Reports action coverage, end-effector trajectory error, object trajectory error, first-contact timing error, final pose error, contact-order agreement, and failure buckets for floating, penetration, unreachable action, and residual background.

### Policy agreement

Reports real and simulated success rates with denominators, policy ranking agreement, success-rate correlation, and ranking flips under controlled visual perturbations.

## 4. Gold-standard rules

- The hidden split is never passed to the reconstruction method.
- Train, development, and test recordings are disjoint after frame-level duplicate checking.
- Camera intrinsics and extrinsics are versioned and hashed.
- Every input view and every held-out view is scored.
- An empty held-out set is `NOT_SCORED`, never `PASS`.
- Visual, geometric, replay, and policy scores remain separate.
- Internal human visual ratings are supplementary and cannot replace paired metrics.
- Third-party data stays under its original license.

## 5. Recommended first release

The first public evaluation should include a small, reproducible subset of Momentum DROID, YUBI, and ROSE, plus a private held-out extension. Internal `blue`, `gold`, `walk`, and `scan` scenes should enter the main table only after source frames, camera calibration, layout references, and held-out views are packaged.
