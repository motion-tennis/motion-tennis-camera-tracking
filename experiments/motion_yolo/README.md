# motion-yolo: camera-node validation bench

A standalone project for checking the Motion Tennis camera node **without a webcam or Kinect**. It runs YOLO pose estimation with temporal tracking on recorded or generated demo input. It then measures how many of the four people are found, whether their identities stay stable, and whether the frame rate and pose age meet the camera-tracking reference profile.

**Status: experiment, not stage evidence.** This project lives in `experiments/motion_yolo/` of the camera-tracking repository, but it is not part of the S1 adapter, its tests or its checks. It has its own Python environment and GPU dependencies. Its results come from synthetic input and are not camera, exposure-time or S2 feasibility evidence. Read the [handoff](HANDOFF.md) before continuing this work: it records scope, evidence limits, the Ultralytics AGPL-3.0 license question and the next bounded tasks.

It stays separate from the S1 adapter at the repository root and from `testenv` (the Kinect v2 viewer). Its output can still be replayed through the S1 adapter (see [Contract check](#contract-check-with-the-s1-adapter)).

## Why a separate bench

The Kinect viewer in `testenv` runs everything on one WinForms UI timer (33 ms interval, ~15.6 ms Windows timer resolution):
- 1080p color conversion
- per-pixel depth/IR loops
- bitmap copies
- GDI+ scaling of a 1920 × 1080 image
- per-joint coordinate mapping for every person

Any slow step delays all the others, and Kinect v2 body tracking is capped at 30 Hz anyway. This is a diagnosis from reading the code; the Kinect viewer was not re-measured here. Its last logged headless probe (`testenv/logs/gpu-check-20261119-152441.json`) received 27.9 color fps and 27.2 body fps, with no person in view.

This bench keeps the stages apart and times each one:

```text
source thread ──► latest-frame slot ──► YOLO pose + ByteTrack ──► 4 slots ──► metrics / S1 export
 (paced like a camera;   (1 waiting frame,      (GPU, FP16)           (same rules as       │
  newer frame replaces    replacements are                             Kinect testenv)      ▼
  an older waiting one)   counted as skips)                                         render thread
                                                                               (latest result only,
                                                                                window + MP4)
```

The preview renders at 1920 px (`--display-width`) and the window opens at about 90 % of the screen. Status text sits in its own bar above the image, so it never covers a skeleton.

Measured effect of the render thread (demo, yolo11s-pose, 60 fps source, live window and MP4 recording on): with drawing inside the inference loop, the pipeline fell to **33 fps** (render 19 ms/frame, 319 of 722 frames skipped). With the render thread it holds **60.0 fps, 0 skipped**, and the display draws 59.9 fps.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU driver. `pyproject.toml` pins PyTorch CUDA 12.8 wheels, which RTX 50-series (Blackwell) cards need.

```powershell
cd experiments\motion_yolo
uv sync --extra tensorrt
uv run pytest -q
```

Leave out `--extra tensorrt` for PyTorch-only inference.

Official weights (`yolo11{n,s,m,l,x}-pose.pt`, `yolo26{n,s,m,l,x}-pose.pt`) download on first use into `models/`.

**TensorRT (recommended):** `uv sync --extra tensorrt` adds TensorRT 11.5 for CUDA 12 (~2.3 GB download from pypi.nvidia.com, 3.3 GB installed) and `onnx`. When it is installed, `run` and `bench` use TensorRT automatically: the first run builds `models/<model>-<imgsz>-fp16.engine` (about 100 s for yolo26x), later runs load it in a second. `--no-trt` forces PyTorch. A plain `uv sync` without `--extra tensorrt` removes TensorRT again; the CLI then falls back to PyTorch and says so. An engine only works on the GPU, driver and TensorRT version it was built with; after a change, delete it from `models/` and it is rebuilt. Build one by hand with `uv run python scripts/export_tensorrt.py yolo26x-pose.pt --imgsz 960`.

Tennis reference photos (7 Wikimedia Commons images, CC0 / public domain / CC BY / CC BY-SA, ~2.5 MB) are fetched once with
`uv run python scripts/fetch_tennis_photos.py`. The script writes `media/tennis/ATTRIBUTION.md` with each photo's
source, author and license. `media/` stays local and git-ignored. Reports go to `reports/`; both folders are git-ignored. Ultralytics usage telemetry is switched off for this process only; the global Ultralytics `settings.json` is not changed.

## Run

```powershell
# Four people, live window, camera-like 60 fps pacing (q or Esc to stop)
uv run motion-yolo run --source demo

# Four tennis players (serve, forehand, backhand, serve) with the largest model
uv run motion-yolo run --source tennis --model yolo26x-pose.pt

# Headless, 900 frames, with S1 export and an annotated video
uv run motion-yolo run --source demo --no-display --frames 900 --export --save-video

# Throughput sweep: every frame processed as fast as possible
uv run motion-yolo bench --source demo --models yolo11n-pose.pt yolo11s-pose.pt yolo11m-pose.pt --sizes 640 960

# Crossing test: players walk past each other and occlude each other, scored against exact ground truth
uv run motion-yolo run --source tennis --motion cross

# Harder input: motion blur, JPEG artifacts, dark image, small (distant) players
uv run motion-yolo run --source tennis --motion cross --blur 15 --jpeg 40 --dim 0.35 --player-height 0.35

# Compare trackers on the crossing test
uv run motion-yolo bench --source tennis --motion cross --paced --models yolo26x-pose.pt --trackers bytetrack botsort-reid ultralytics-tracker
```

To send pose observations to the Pi prototype on UDP 41020, add `--pi-host`
to a paced `run`. The [live pose integration check](../../docs/live-pose-udp-test.md)
shows the controller and camera simulator baseline, the UDP check without a webcam,
and the webcam command. UDP packet counts are written to `report.json`.

The default model is `yolo26x-pose.pt` (see [Crossing, occlusion and jitter](#crossing-occlusion-and-jitter)), run through TensorRT when installed (see [TensorRT](#tensorrt)).

### Sources

| `--source` | What it is | Ground truth |
| --- | --- | --- |
| `demo` | Four full-body people cut from Ultralytics `bus.jpg` (ships with the package), each about 85 % of the frame height and moving independently in its own lane, 1920 × 1080 | Exactly 1 person per lane: count and ID switches are exact |
| `tennis` | Four tennis players from `media/tennis` in four moving lanes, picked automatically (see below) | Exactly 1 person per lane |
| `photos:<dir>` | Same, for any folder of photos | Exactly 1 person per lane |
| `tennis --motion cross` | The four players cut out of their photos (GrabCut) on a court-green background. They walk across the whole frame at different speeds and depths, so they repeatedly pass in front of each other; nearer players are drawn larger and on top | Per-pixel owner map every frame: which player is visible where, and how much of each player is visible |
| `quad:<video>` | One **single-person** clip tiled four times (`--quad-layout 1x4` or `2x2`) with time offsets; tiles 2 and 4 mirrored | Exactly 1 person per tile |
| `<video file>` | Any recorded video, looped unless `--no-loop` | Set `--expect 4`; identity is judged by extra track IDs |
| `still:<image>` | A photo drifting on a canvas | Set `--expect N` |
| `webcam:<n>` | Live camera via Media Foundation (for later comparisons) | Set `--expect N` |

`--paced` (default for `run`) releases frames on the source clock like a camera does. Slow processing then shows up as skipped frames and latency. `--unpaced` (default for `bench`) processes every frame, which measures pure throughput.

Harder-input options apply to any source: `--blur N` (horizontal motion blur of N px), `--jpeg Q` (JPEG quality Q), `--dim F` (brightness × F), `--player-height F` (player height as a fraction of the frame, for photo sources).

**Best validation input:** record your own clip with a phone. Either record one person doing tennis swings and use `quad:clip.mp4`, which gives four players with exact ground truth. Or record four people standing at their stations and use `<clip.mp4> --expect 4`, which also covers real crossings and occlusion that the demo cannot.

## What is measured

Each run writes `reports/<time>-<source>-<model>-<imgsz>/report.json` and prints a summary:

- **Rate:** processed fps and source fps, plus frames skipped in the latest-frame slot.
- **Latency (ms, p50/p95/p99/max):** capture → processing complete (`e2e`), queue wait, the YOLO stages (pre/inference/post), tracker overhead and slot assignment. The first 10 frames are reported separately as `startup_e2e_ms`.
- **People:** distribution of visible slots per frame, exact-count rate, frames with extra people, unique track IDs, and how many IDs each slot has held.
- **Lanes** (demo and quad): per-lane exact rate, missing and crowded frames, and ID switches.
- **Display:** drawn and dropped frames and render time (render thread).
- **Ground truth** (`--motion cross` and photo lanes): each detection is matched to the player whose visible pixels its joints land on.
  - **recall**: share of frames where a player that is at least 60 % visible was detected.
  - **shown**: like recall, but the person must also be displayed in a slot P1–P4 (not waiting).
  - **false people/frame**: detections that match no player, or a second detection on the same player.
  - **tracker ID switches**: how often a player's track ID changed. Informational, see slot rules below.
  - **slot switches**: how often a player moved to a different slot P1–P4. This is what the game would see.
  - **shake**: the RMS distance a joint moves inside its photo between two consecutive frames (true value 0). This is the frame-to-frame part of jitter, the shaking a viewer sees. Jitter also contains slow drift (the error changes as a player moves and changes size), which no filter can remove without lag.
  - **before smoothing**: with keypoint smoothing on, jitter and shake are reported for the displayed (smoothed) joints and again for the raw model output.
  - **jitter**: the players are rigid photos, so a joint's true position inside the photo never changes. The spread (standard deviation) of each joint's estimated position in photo coordinates is pure estimation noise. It is reported as % of the player's height, median over joints (and wrists separately), only from frames where the player is at least 95 % visible. Lower means steadier skeletons.

Gates (configurable with `--min-fps`, `--preferred-fps`, `--max-e2e-ms`, `--min-exact-rate`):

| Gate | Default | Source |
| --- | --- | --- |
| processed fps | ≥ 30 required, ≥ 60 preferred (info only) | camera-tracking reference profile |
| e2e p95 | ≤ 80 ms | pose-age limit `MAX_POSE_AGE_US` |
| skip rate (paced) | ≤ 5 % | latest-frame policy |
| exact person count | ≥ 95 % of frames | four-person requirement |
| identity switches | 0 per lane, or 0 extra track IDs | stable slot identity |
| recall / shown (ground truth) | ≥ 95 % of visible-player frames | four-person requirement |
| slot switches (ground truth) | 0 | stable slot identity |

The four slots follow `testenv/src/PersonTracking.cs`:
- an ID keeps its slot
- a vanished ID is reserved for 3 s
- newcomers fill slots from left to right
- extra people wait

**Keypoint smoothing** (on by default, `--no-smooth` to switch off): a One-Euro filter per slot, see [Keypoint smoothing](#keypoint-smoothing).

One addition, **occlusion recovery** (switch off with `--no-rebind`): a new track ID takes over a *reserved* slot when it appears within one body height of where that slot's player was last seen and its torso colors (hue/saturation histogram, learned only while the player is not overlapped) match. Without it, a player who comes back from behind someone with a new track ID waits up to 3 s behind their own reserved slot and is not shown. A visible slot is never taken over.

Colors match the Kinect viewer (cyan, orange, green, magenta).

## Results on this laptop (2026-12-09)

RTX 5080 Laptop GPU, driver 617.14, torch 2.11.0+cu128, ultralytics 8.4.231, FP16, ByteTrack, `demo` source, 900 frames.

Paced at 60 fps, yolo11s-pose @ 640:

| | Value |
| --- | --- |
| Pipeline | **60.0 fps**, 0 of 900 frames skipped |
| e2e latency | p50 10.2 ms, p95 11.7 ms; startup frames 9–10 ms |
| Inference | p50 6.2 ms |
| People | 4/4 in all 900 frames, 4 track IDs total, 0 lane ID switches |
| S1 adapter replay | 900/900 frames accepted, 0 rejected |

Unpaced throughput (`bench`):

| model | imgsz | fps | inference p50 ms | pose+track p95 ms | exact rate | track IDs |
| --- | --- | --- | --- | --- | --- | --- |
| yolo11n-pose | 640 | 113 | 5.5 | 10.9 | 1.0 | 4 |
| yolo11n-pose | 960 | 104 | 5.6 | 10.3 | 1.0 | 4 |
| yolo11s-pose | 640 | 115 | 5.6 | 9.3 | 1.0 | 4 |
| yolo11s-pose | 960 | 102 | 5.7 | 10.7 | 1.0 | 4 |
| yolo11m-pose | 640 | 96 | 7.0 | 11.3 | 1.0 | 4 |
| yolo11m-pose | 960 | 86 | 7.4 | 12.6 | 1.0 | 4 |

GPU inference is only 5–7 ms. The rest of the ~9–11 ms per frame is CPU work: letterboxing, NMS/keypoint decoding, ByteTrack and Python overhead. A larger model therefore costs little. To go well above ~110 fps, reduce the CPU side (for example a TensorRT export, or GPU preprocessing) before reducing the model size.

### YOLO26 vs YOLO11 (unpaced, 640, same demo, 900 frames each)

| model | fps | inference p50 ms | pose+track p95 ms | exact rate | track IDs | lane switches |
| --- | --- | --- | --- | --- | --- | --- |
| yolo11n-pose | 119 | 5.4 | 8.9 | 1.0 | 4 | 0 |
| yolo26n-pose | 107 | 6.2 | 9.9 | 1.0 | 4 | 0 |
| yolo11s-pose | 113 | 5.6 | 9.6 | 1.0 | 4 | 0 |
| yolo26s-pose | 104 | 6.3 | 10.1 | 0.997 | 7 | 0 |
| yolo11m-pose | 100 | 6.8 | 10.5 | 1.0 | 4 | 0 |
| yolo26m-pose | 100 | 6.9 | 10.7 | 1.0 | 4 | 0 |

On this GPU with PyTorch FP16, YOLO26 is not faster: its NMS-free head saves little where NMS is already cheap. All six models exceed 100 fps with four people. yolo26s produced a false fifth person in 3 of 900 frames (lane 4). The four real people kept their slots and the extra detection waited, as designed. The synthetic demo cannot rank pose *accuracy*: compare the models on a real recorded clip before choosing. The crossing test below ranks them by joint steadiness.

### Tennis players and the largest models

The `tennis` source uses Djokovic (serve), Nadal (forehand), a one-handed backhand and Ostapenko (serve). A photo is used only when its largest person shows both ankles (full body) and no other detected person overlaps the crop. This skips the Murray and Robredo close-ups and keeps the spectators out. Choices are cached in `media/tennis/.lanes.json`.

Paced at 60 fps, 900 frames, every run 4/4 players in all frames, 4 track IDs, 0 skipped, S1 adapter 900/900 accepted:

| model | imgsz | pipeline fps | inference p50 ms | pose+track p95 ms | e2e p95 ms |
| --- | --- | --- | --- | --- | --- |
| yolo11x-pose | 640 | 60.0 | 10.9 | 15.1 | 15.2 |
| yolo26x-pose | 640 | 60.0 | 10.4 | 14.4 | 14.4 |
| yolo26x-pose | 960 | 60.0 | 11.2 | 15.8 | 15.9 |

Unpaced throughput on the same set: s 110/100 fps, m 97/95 fps, x 72/75 fps (YOLO11/YOLO26) at 640. The x models reach 64–66 fps at 960 and 45–46 fps at 1280. With the live window and MP4 recording on, yolo26x @ 640 still holds 59.8 fps.

**The x models fit a 60 fps camera, but with little margin.** At 960, p95 is 15.8 ms of the 16.7 ms frame budget. A real camera, the network sender and the game on the same laptop will need some of that.

**Accuracy cannot be ranked on static lanes.** A one-off check compared each model at 640 against joints on which yolo11x and yolo26x at 1280 agree. Every model scored 99.4–100 % of joints within 5 % of body height, and 100 % for wrists. Clear, high-resolution, uncluttered photos are easy for all of them. The crossing test below adds occlusion, distance and degraded input, and measures steadiness instead.

`quad:` mode with a generated one-person 30 fps clip (1216 × 540): 30.0 fps (source-limited), 4/4 people, 0 switches.

### Crossing, occlusion and jitter

`--source tennis --motion cross`, 960 frames (two full crossing cycles), FP16, 640 px. Players are partly hidden down to 21–26 % visible.

**Trackers** (yolo11s-pose, paced at 60 fps). Every tracker in Ultralytics 8.4 loses players when they are hidden and returns them with a new track ID; variants with 3 s memory or appearance re-ID (`trackers/*.yaml`) do not fix this:

| tracker | shown, plain slot rules | slot switches | tracker ID switches | shown with occlusion recovery | slot switches |
| --- | --- | --- | --- | --- | --- |
| bytetrack (default) | 0.658 | 3 | 15 | **0.994** | **0** |
| bytetrack-long (3 s buffer) | 0.723 | 6 | 17 | | |
| botsort-reid | 0.726 | 6 | 15 | 0.994 | 0 |
| ocsort-long | 0.754 | 6 | 19 | | |
| deepocsort-reid | 0.753 | 6 | 19 | | |
| fasttrack-long | 0.706 | 10 | 20 | | |
| tracktrack-reid | 0.688 | 10 | 13 | | |
| ultralytics-tracker | 0.705 | 4 | 8 | 0.994 | 0 |

Detection was never the problem (recall 0.993–0.999). With plain Kinect rules, players were hidden for about a third of the time while waiting for their own slot. Occlusion recovery fixes this for all trackers, so ByteTrack stays the default.

**Models** (unpaced, ByteTrack, occlusion recovery on). All pass recall, shown and 0 slot switches, except yolo11s with distant players (shown 0.914, 2 slot switches). Clean input:

| model | fps | recall | shown | false people/frame | jitter % | wrist jitter % |
| --- | --- | --- | --- | --- | --- | --- |
| yolo11s-pose | 78 | 0.999 | 0.994 | 0.027 | 0.83 | 1.31 |
| yolo11m-pose | 76 | 0.998 | 0.995 | 0.047 | 0.83 | 1.21 |
| yolo11x-pose | 67 | 0.998 | 0.995 | 0.039 | 0.56 | 0.90 |
| yolo26s-pose | 78 | 1.000 | 0.998 | 0.004 | 0.52 | 1.03 |
| yolo26m-pose | 77 | 0.999 | 0.996 | 0.026 | 0.45 | 0.89 |
| yolo26x-pose | 68 | 1.000 | 0.998 | 0.042 | **0.40** | **0.55** |

Median joint jitter (% of body height) under harder input:

| model | clean | far (`--player-height 0.35`) | blur 15 + JPEG 40 | dark (`--dim 0.35`) |
| --- | --- | --- | --- | --- |
| yolo11s-pose | 0.83 | 1.07 | 0.84 | 0.83 |
| yolo11m-pose | 0.83 | 0.84 | 0.85 | 0.83 |
| yolo11x-pose | 0.56 | 0.67 | 0.58 | 0.57 |
| yolo26s-pose | 0.52 | 0.85 | 0.52 | 0.53 |
| yolo26m-pose | 0.45 | 0.61 | 0.45 | 0.44 |
| yolo26x-pose | 0.40 | 0.54 | 0.39 | 0.40 |

Wrist jitter for distant players: yolo26x 1.09 %, yolo26m 1.46 %, yolo11x 1.43 %, s models 2.2 %. Blur, JPEG and darkness barely matter on these photos; small players do.

**Result:** YOLO26 gives clearly steadier joints than YOLO11 of the same size (yolo26m is steadier than yolo11x). **yolo26x-pose is the default**: the steadiest joints in every condition. Paced at 60 fps, headless: 60.0 fps, 0 skipped, e2e p95 15.7 ms, shown 0.998, 0 slot switches. With PyTorch, the live window and MP4 recording on the same laptop, it drops to 57.6 fps (3.8 % skipped, e2e p95 32 ms) because composing, rendering and encoding compete for the CPU; it still passes every gate and the S1 adapter accepted 923/923 frames. With TensorRT (the default once installed) it holds 60 fps with 0 skipped under that load; see [TensorRT](#tensorrt).

Unpaced fps with blur and JPEG (~41) is limited by the source thread, which composites and degrades each 1080p frame in about 20 ms, not by the model.

### TensorRT

yolo26x-pose, FP16, crossing test, 960 frames. "Window + MP4" is the paced run with the live window and video recording on, the heaviest load on this laptop.

| | PyTorch 640 | TensorRT 640 | TensorRT 960 |
| --- | --- | --- | --- |
| inference p50 | 10.5 ms | **3.3 ms** | 6.2 ms |
| pose+track p95 (unpaced) | 15.2 ms | **7.5 ms** | 11.3 ms |
| window + MP4: pipeline fps | 57.6 (37 frames skipped) | **60.0 (0 skipped)** | 60.0 (0 skipped)¹ |
| window + MP4: e2e p95 | 32.4 ms | **9.1 ms** | 12.4 ms¹ |
| jitter, clean (body / wrists) | 0.40 / 0.55 % | 0.39 / 0.56 % | 0.68 / 2.00 % |
| jitter, far `--player-height 0.35` (body / wrists) | 0.54 / 1.09 % | 0.54 / 1.09 % | **0.45 / 0.72 %** |
| shown / slot switches | 0.998 / 0 | 0.998 / 0 | 0.999 / 0¹ |
| S1 adapter | 923/923 | 961/961 | 961/961¹ |

¹ with `--player-height 0.35`.

- **TensorRT FP16 makes the model three times faster with the same accuracy** (identical jitter, recall and shown share). The whole frame now takes ~9 ms of the 16.7 ms budget even with window and recording, leaving room for the real camera, the network sender and the game.
- Unpaced fps on this test (~79) is now limited by the source thread that composes each 1080p frame, not by the model.
- **960 helps only for small players.** With players at 35 % of the frame height, 960 cuts wrist jitter from 1.09 % to 0.72 %. With large players (70 %) it is clearly worse (wrists 2.0 %): they then fill much of the input, larger than the model was trained for. Choose by how big the players appear in the real camera image: below roughly 40 % of the frame height, use `--imgsz 960`.

### Keypoint smoothing

`motion_yolo/smoothing.py`: a One-Euro filter (Casiez et al., CHI 2012) whose cutoff frequency rises with speed, so a still player gets strong smoothing and a fast swing gets little. It works per slot, so it survives occlusion recovery and restarts when a different person takes the slot. Joints below confidence 0.5 pass through untouched and restart after a gap of more than 0.25 s. It costs under 1 ms per frame.

Two filters per person:
- **Body center** (mean of shoulders and hips): light and fast, cutoff 2 Hz at rest, beta 100 (`root_*` in `SmoothingConfig`).
- **Each joint's offset from the center**: cutoff 2 Hz at rest, beta 10 (`--smooth-min-cutoff`, `--smooth-beta`). Beta is in Hz per body height per second, so the same values fit near and far players.

A single filter on absolute joint positions, the textbook setup, made the crossing test *worse* at every setting (jitter 0.39 → 0.63–4.7 %): walking-speed lag outweighed the model's small noise. Splitting off the body center removed that.

`scripts/tune_smoothing.py` runs the model once over the crossing test, replays the recorded joints through a grid of settings, and adds two synthetic lag checks: a forehand wrist (0.6 body heights in 0.2 s, peak ~8.5 m/s for a 1.8 m player) and a short sprint of the whole body (peak ~7 m/s). Chosen settings, yolo26x TensorRT:

| | raw | smoothed |
| --- | --- | --- |
| shake, body / wrists (640, players 70 % of frame) | 0.31 / 0.45 % | **0.17 / 0.20 %** |
| jitter, body / wrists (640) | 0.39 / 0.56 % | 0.38 / 0.49 % |
| shake, body / wrists (960, players 35 % of frame) | 0.43 / 0.72 % | **0.26 / 0.30 %** |
| delay in the forehand at peak speed | | 4.6 ms (largest error 2.4 % of body height) |
| delay in the sprint | | 0.7 ms |

Frame-to-frame shake roughly halves (wrists to less than half), overall jitter does not get worse, and the delay stays well under one frame (16.7 ms). Settings tried:
- **Stronger limb smoothing** (beta 3): about the same shake, but 10 ms forehand delay.
- **Slower body center** (beta 10–30): a little less shake, but up to 4 ms sprint delay and clearly more jitter.

Live check, paced at 60 fps with window and MP4: 60.0 fps, 0 skipped, e2e p95 9.5 ms, shake 0.31 → 0.17 % and wrists 0.45 → 0.20 %. The S1 export carries the smoothed joints, and the adapter accepted 961/961 frames.

Real swings move limbs in ways the photos cannot: re-check the delay with `tune_smoothing.py`-style replay on a real clip before relying on it for hit timing.

## Contract check with the S1 adapter

`--export` writes `manifest.json` and `poses.jsonl` in the `motion-tennis-tracking-fixture-v1` format. Each visible slot becomes `person_id` 1–4, with 17 COCO joints normalized to the frame. Joints with confidence < 0.5 are `UNAVAILABLE`; Ultralytics zeroes their coordinates. Replay with the existing adapter, which also applies the 80 ms pose-age gate to every frame:

```powershell
cd ..\..
python -B -m tracking_adapter experiments\motion_yolo\reports\<run>\poses.jsonl --manifest experiments\motion_yolo\reports\<run>\manifest.json
```

`uv run pytest` includes this replay as a test, using the adapter at the repository root. Another test fails if the contract profile ID and schema/profile hashes pinned in `motion_yolo/export.py` drift from the adapter's. A blank-image warm-up once left the first real frame at 131.7 ms, and the adapter rejected it as stale. Warm-up now runs on a real source frame.

## Limits

- Demo and quad inputs are recorded or generated; this is **not** camera, exposure-time, rectification or network evidence. `synthetic: true` is set in the export manifest; calibration ID 1 is a placeholder.
- The `demo` motion is synthetic sway, bob and scale of photo crops. It exercises detection, tracking and frame rate, but not tennis poses, crossing or occlusion.
- `--motion cross` covers crossing and occlusion with exact ground truth, but the players are still photos: no limbs move, so jitter measures per-frame estimation noise only. Real swings will add motion blur on the racket arm and poses the photos do not contain.
- Occlusion recovery uses torso colors. In doubles, partners often wear the same kit; two same-colored players crossing could then swap slots. The rebind only fills a slot that is reserved and nearby, which limits this, but it was tuned on this crossing test and needs a check on real footage.
- Capture time is when the source thread released the frame, not a sensor timestamp.
- TensorRT numbers are for this RTX 5080 laptop. Engines are GPU-specific; the Pi side of the system is not covered here.
- Slot identity is per session only; it is not team or controller assignment, which belongs to physics on the Pi.

## Layout

```text
HANDOFF.md      scope, evidence limits, license question and next tasks
motion_yolo/
  __main__.py   CLI: run, bench, report summary
  sources.py    demo lanes, crossing, quad, video, still, webcam, input degradation
  photos.py     automatic full-body person selection for photo lanes
  capture.py    paced source thread + latest-frame slot
  pose.py       Ultralytics YOLO pose + tracker wrapper, warm-up, timings
  slots.py      four stable slots (Kinect testenv rules) + occlusion recovery
  smoothing.py  One-Euro keypoint smoothing per slot (body center + joint offsets)
  truth.py      ground-truth scoring: recall, shown, switches, jitter
  metrics.py    statistics and gates
  display.py    render thread (window + MP4), latest result only
  overlay.py    OpenCV skeleton/HUD drawing
  export.py     S1 recorded-pose export
tests/          unit tests (no GPU needed) + S1 adapter replay
trackers/       tracker variants (longer memory, re-ID) for --tracker / --trackers
scripts/        fetch_tennis_photos.py (pinned Commons photos + attribution)
                export_tensorrt.py (build a TensorRT engine by hand)
                tune_smoothing.py (jitter/shake vs swing and sprint lag for smoothing settings)
```
