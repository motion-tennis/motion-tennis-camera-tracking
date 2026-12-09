# Experiments

[Repository home](../README.md) · [Orientation](../docs/orientation.md) · [Staged workflow](../docs/workflow.md) · [Contributor instructions](../AGENTS.md)

This folder holds human-requested experiments that inform later stages. They are not stage deliverables.

- **Not part of the S1 adapter or its checks.** The root suite (`python -B -m unittest discover -s tests -v`) and the codec/consumer scripts do not import or run anything here. Each experiment has its own environment and tests.
- **Not stage evidence.** An experiment does not advance a stage gate or change the proposed reference stack. Its results are planning input, labeled with their real evidence level (for example synthetic input on one host).
- **Self-contained.** Experiments may read the root adapter to check contract compatibility, but the adapter, fixtures and shared contracts never depend on an experiment.
- **Documented.** Each experiment has a handoff that records who requested it, its scope, its evidence limits and the next bounded tasks.

| Experiment | Purpose | Handoff |
| --- | --- | --- |
| [motion_yolo](motion_yolo/README.md) | YOLO pose + tracking bench: four-person identity through crossing/occlusion, frame rate, TensorRT and keypoint smoothing on synthetic input, with export to the S1 recorded-pose format | [motion_yolo/HANDOFF.md](motion_yolo/HANDOFF.md) |
