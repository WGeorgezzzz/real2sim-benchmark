# Gold-standard checklist

This repository is the normative evaluation contract for Real2Sim. A result is gold-standard only when the following are recorded.

- Dataset revision and license
- Method commit, checkpoint, or container digest
- Visible and hidden sample counts
- Camera calibration hash
- Renderer and simulator versions
- Photo metrics on every required frame
- Geometry metrics on every required view
- Replay metrics with trajectory denominator
- Policy metrics with real and simulated trial counts
- Failure buckets and missing-modality reasons
- Frozen prediction archive with SHA-256 manifest

The benchmark never merges photometric, geometric, replay, and policy metrics into one number. A leaderboard may publish a composite score only after publishing every component and its denominator.
