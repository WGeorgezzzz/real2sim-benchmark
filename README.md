# Real2Sim Benchmark

Gold-standard protocol and official scorer for evaluating Real2Sim systems on four separate questions

1. Does the rendered scene match the source photo or video?
2. Does the reconstructed geometry preserve room layout, object pose, and held-out views?
3. Does the scene replay the recorded robot action and contact sequence?
4. Does a fixed policy behave in simulation as it does on the real robot?

A scene package that passes physics probes but changes the room layout is not a high-fidelity result. A render that looks convincing but fails recorded-action replay is not a reliable simulation. The scorer keeps these claims separate.

## Current scope

Version 0.1 provides the task contract, hidden-reference rules, photo metrics, mask/depth metrics, replay and policy-ranking record formats, fixture tests, and adapters for public benchmark intake. It does not bundle third-party videos, robot policy weights, or gated assets.

## Public benchmark tracks

- [Real2SimLab](https://mekawire.com/papers/real2simlab-a-unified-platform-for-real-to-simulation-transfer-2611-34849) is the common adapter layer. It currently connects six benchmarks.
- [Momentum Real2Sim benchmark](https://www.real2sim.bot/) provides ten DROID Panda episodes with synchronized video, calibration, commands, and instructions.
- [YUBI-Real2Sim](https://research.airoa.io/publications/yubi-real2sim/) provides a wrist-camera policy-ranking track with three scenes and three tasks.
- [ROSE](https://rose-project-2025.github.io/) provides casual-video scene, object, and trajectory reconstruction tasks.

The benchmark repository stores manifests and scorers. It does not redistribute third-party data or policy weights.

## Quick start

```powershell
python -m pip install -e .[full]
python -m pytest -q
r2s-score score --task tests/fixtures/tiny_scene/task.json --prediction tests/fixtures/tiny_scene/prediction --out tests/fixtures/tiny_scene/result.json
```

## Result status

`PASS` means every required metric for the selected track is present and meets the task thresholds. `PARTIAL` means some metrics are computed but a required reference or modality is missing. `NOT_SCORED` means the method output cannot be compared under the task contract.

The scorer always reports denominators, covered samples, missing references, and metric availability.
