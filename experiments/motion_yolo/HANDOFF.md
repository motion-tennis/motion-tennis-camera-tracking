# motion-yolo handoff

The December 9 record below describes the initial experiment. The opt-in UDP
sender authorized on December 17 has its own [integration check](../../docs/live-pose-udp-test.md).

[Bench README](README.md) · [Experiments policy](../README.md) · [Repository orientation](../../docs/orientation.md) · [Staged workflow](../../docs/workflow.md) · [Shared handoff template](https://github.com/motion-tennis/documentation/blob/main/docs/contribution-workflow.md#review-and-handoff)

This file is the entry point for anyone continuing the YOLO pose bench. It uses the shared handoff template. Measured results and how to reproduce them are in the [bench README](README.md).

## Handoff record

```text
Task / stage / scope exception:
  Human-requested experiment, recorded 2026-12-09. The user asked for a separate project
  to validate four-person skeleton tracking and frame rate with YOLO on demo input instead
  of a webcam (the Kinect testenv viewer had frame-rate problems). The user then asked for
  it to be checked into the camera node without interrupting the S tasks.
  The global stage is S1. The bench touches S2 topics (model/provider, four-person rate and
  identity), so it is a bounded later-stage exception. It does not advance S1 or S2, does
  not replace the proposed RTMO-m/rtmlib/ONNX Runtime GPU stack, and authorizes no live
  capture, publisher or adapter change.

Changed repositories and revisions:
  motion-tennis-camera-tracking only. New: experiments/ (this bench and its policy page).
  Changed: README.md (one status row and the layout block). tracking_adapter/, tests/,
  examples/, scripts/ and docs/ are unchanged. The documentation repository is unchanged.

Task branches, latest fetched/integrated base commits and push status:
  task/yolo-pose-bench, created with --no-track from origin/main 5a72519 after a
  successful fetch on 2026-12-09. Not pushed. Remote main is pushed only by the user.

Observable result and affected contracts:
  `uv run motion-yolo run --source tennis --motion cross` tracks four photo players who
  cross and hide each other, scores them against exact ground truth and exports the S1
  recorded-pose format, which the root adapter accepts. No schema, profile or adapter
  change. The export pins profile webcam-pi3-doubles-v3 and the adapter's schema/profile
  hashes; a test fails if they drift apart.

Checks actually run, environment and results:
  Windows 11, RTX 5080 Laptop GPU, driver 617.14, Python 3.12 (uv), torch 2.11.0+cu128,
  ultralytics 8.4.231, TensorRT 11.5.0.63, OpenCV 5.1.0.
  - experiments/motion_yolo: `uv run pytest -q` -> 36 passed (no GPU needed), including
    the replay through the root tracking_adapter and the contract pin check.
  - Root suite unchanged: `python -B -m unittest discover -s tests -v` -> 64 passed.
  - Central documentation checker (documentation/scripts/check_docs.py) -> pass.
  - GPU smoke run from this location: yolo26x-pose TensorRT FP16 640, crossing test,
    paced 60 fps, 600 frames: 60.0 fps, e2e p95 10.7 ms, recall 1.0, shown 0.998,
    0 slot switches; S1 adapter accepted 600/600 frames.

Fixtures/mocks versus real-device evidence:
  All input is synthetic: Ultralytics bus.jpg crops and seven Wikimedia Commons tennis
  photos moved as rigid sprites. GPU timings are real for this laptop. There is no camera,
  exposure time, rectification, calibration, network or Pi evidence. Capture time is the
  host time at which the source thread released the frame.

Known gaps, blocked dependencies and deferred work: see "Open questions" below.

Next bounded task and consuming repository: see "Next bounded tasks" below. None is
  started; each needs its own explicit task scope.

Shared stage gate impact:
  None. Planning input for S2 (model/provider choice, four-person identity, frame budget).
  Not S1 acceptance evidence and not S2 feasibility evidence.
```

## What exists

| Area | State | Where |
| --- | --- | --- |
| Pipeline | Paced source thread, one-frame latest slot (skips counted), YOLO pose + tracker, four slots, separate render thread, S1 export | `motion_yolo/__main__.py`, `capture.py`, `display.py`, `export.py` |
| Inputs | Bus demo lanes, tennis photo lanes, crossing with occlusion, one-person clip tiled four times, video, still, webcam (Media Foundation, untested for timing) | `sources.py`, `photos.py` |
| Harder input | Motion blur, JPEG, darkness, small players | `sources.py` (`Degrade`) |
| Ground truth | Per-pixel owner map; recall, shown share, slot and tracker ID switches, jitter, frame-to-frame shake | `truth.py` |
| Identity | Kinect testenv slot rules plus occlusion recovery (reserved slot rebound by position and torso colors) | `slots.py` |
| Smoothing | One-Euro, body center plus joint offsets, tuned with a swing/sprint lag model | `smoothing.py`, `scripts/tune_smoothing.py` |
| Speed | TensorRT FP16 engines built on first use, PyTorch fallback | `pose.py`, `scripts/export_tensorrt.py` |

Default configuration: yolo26x-pose, 640 px, TensorRT FP16 when installed, ByteTrack, occlusion recovery and smoothing on.

## Key findings

- **Frame rate.** With TensorRT, yolo26x needs 3.3 ms per frame for inference and about 9 ms end to end. It holds 60 fps with zero skips even while the live window and MP4 recording run. PyTorch dropped to 57.6 fps under that load.
- **Detection versus identity.** Detection was never the limit: recall stayed at 0.99 or above in every test. All eight Ultralytics trackers return a hidden player with a new track ID. Under plain Kinect slot rules, a player then waits up to 3 s for their own slot and is not shown. In the crossing test that was about a third of the time. Occlusion recovery raised the shown share to 0.994–0.998 with no slot switches.
- **Model choice.** YOLO26 joints are clearly steadier than YOLO11 of the same size. Blur, JPEG and darkness barely mattered on these photos; small players did. Use 960 px only when players appear smaller than about 40 % of the frame height.
- **Smoothing.** One filter on absolute joint positions made accuracy worse, because walking-speed lag outweighed the model noise. With a split filter (body center plus joint offsets), frame-to-frame shake roughly halves: wrists 0.45 → 0.20 % of body height. Modeled delay is 4.6 ms in a forehand and 0.7 ms in a sprint.

## Open questions

1. **License (blocking for any product use).** `ultralytics` and its YOLO weights are AGPL-3.0. This repository is MIT. TensorRT is NVIDIA proprietary software; it is installed from pypi.nvidia.com and is not redistributed here. Using YOLO beyond this experiment needs a project decision: AGPL compliance, an Ultralytics commercial license, or the proposed RTMO-m stack. That stack still needs its own license and checksum review.
2. **Smoothing ownership.** The export carries smoothed joints. Pi physics owns body-local gesture fusion and may filter on its own. Smoothing twice adds lag twice. Decide with the physics owner whether the producer sends raw joints, smoothed joints, or both with an explicit flag. The flag would be a shared contract change.
3. **Slot identity versus association.** Slots P1–P4 are display identity only. Rebinding by torso color can swap two same-kit doubles partners who cross. Controller/person/avatar association stays with the Pi and the operator, as in the [orientation](../../docs/orientation.md).
4. **Unverified on real input.** Occlusion recovery and smoothing lag were tuned on synthetic data; still photos have no limb motion. Capture time is host release time. The webcam source has no exposure-time characterization.
5. **Bench limits.** The lanes test source composites cut-outs on the CPU and now produces only about 51 fps (the model keeps up). Crossing with blur and JPEG is source-limited to about 41–47 fps. This is a test-input limit, not a pipeline limit.

## Next bounded tasks

Each needs its own explicit task scope. None was started.

1. **Real clip validation (bench only).** Record four people crossing with a phone: `<clip.mp4> --expect 4`. Also record one person swinging: `quad:clip.mp4`. Check occlusion recovery with same-colored shirts and the smoothing delay on real swings. Evidence: report JSON plus annotated video.
2. **RTMO-m in the same harness (S2 planning).** Add an RTMO-m/rtmlib/ONNX Runtime GPU backend next to `pose.py` and compare it with yolo26x on identical inputs: rate, recall, shown share, jitter and shake. This directly informs the proposed-stack decision and avoids the AGPL question.
3. **Smoothing contract decision (shared).** Decide with physics where smoothing lives (open question 2). Change nothing in the schema until that is agreed centrally.
4. **Faster test source (bench only).** Cache scaled cut-out sprites so lanes and degraded crossing runs produce a clean 60 fps again.
5. **Live capture and transport (S2 only, after release).** Once the camera is selected and S2 is released, reuse the measured pieces: latest-frame slot, render-thread separation, TensorRT engine handling and identity rules. Build them in the real producer, against the central protocol, with exposure-time characterization. Do not grow the bench into that producer.

## Reproduce

```powershell
cd experiments\motion_yolo
uv sync --extra tensorrt
uv run pytest -q
uv run python scripts/fetch_tennis_photos.py
uv run motion-yolo run --source tennis --motion cross --no-display --frames 600 --export
```

Local-only artifacts are git-ignored: `.venv/`, `models/` (weights and TensorRT engines, about 0.7 GB), `media/` (photos and the generated `ATTRIBUTION.md`) and `reports/`. Weights download on first use. Engines are rebuilt on first use (about 100 s) and are specific to the GPU, driver and TensorRT version.
