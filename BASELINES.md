# Baseline registry

This registry separates public reported numbers from local reruns.

| Baseline | Track | Local status | Public evidence |
|---|---|---|---|
| Pro2004-a11/real2sim-droid | DROID, three cameras, MuJoCo replay | Code cloned under `D:/embodied/_bench_external/real2sim-droid`. Not rerun in this release because the pipeline needs CUDA Torch, Depth-Anything weights, and a 110 MB episode download. | README reports robot mask IoU 0.92 and 0.76 on two episodes, physical grasp held 100% of closed steps, and 4.0 cm cross-view placement for one episode. |
| Momentum Real2Sim leaderboard | DROID Panda, ten episodes | External reference snapshot only. | Best published combined score 0.605. Best published visual score 0.656. Recorded-action replay 38/70 across all models with RoboSimStudio. |
| YUBI-Real2Sim | Wrist-camera policy ranking | Adapter planned. Public scene and policy downloads require accepting Hugging Face terms. | Clean reconstruction matches 8/9 policy rankings. |
| Any2Sim Round3 | Four internal rooms, UV visual mesh plus CoACD collision, Panda replay | Package validation rerun locally. Official photo/geometry score is `NOT_SCORED` because source frames and hidden held-out references are not packaged with the delivery. | `results/any2sim_round3_status.json` records the denominator and missing inputs. |

A reported number becomes a local leaderboard result only after the benchmark runner recomputes it from a frozen task manifest and prediction archive.
