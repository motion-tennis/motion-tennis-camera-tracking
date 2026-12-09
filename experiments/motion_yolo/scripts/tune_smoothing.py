"""Tune the One-Euro keypoint smoothing: jitter on the crossing test vs lag in a swing.

    uv run python scripts/tune_smoothing.py [--model yolo26x-pose.pt] [--player-height 0.35]

1. Runs the model once over the crossing test and records, per frame, each
   player's raw keypoints (matched by ground truth).
2. Replays those keypoints through every (min_cutoff, beta) pair and measures
   jitter inside the photo, exactly like the ground-truth report.
3. Feeds a synthetic forehand wrist path (0.6 body heights in 0.2 s, peak
   4.7 body heights/s, about 8.5 m/s for a 1.8 m player) plus model-sized noise
   through the same filter, and measures the largest position error during the
   swing and the equivalent delay at peak speed.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from motion_yolo.pose import PoseConfig, PoseTracker  # noqa: E402
from motion_yolo.smoothing import OneEuroJoints, PoseFilter, SmoothingConfig  # noqa: E402
from motion_yolo.sources import open_source  # noqa: E402
from motion_yolo.truth import JITTER_VISIBLE, WRISTS, _Shake, _Welford, match  # noqa: E402

FPS = 60.0


def record(args) -> list[list[tuple]]:
    source = open_source("tennis", fps=FPS, loop=True, expect=None, quad_layout="1x4", tile_height=540,
                         motion="cross", player_height=args.player_height)
    tracker = PoseTracker(PoseConfig(model=args.model, imgsz=args.imgsz, trt=args.trt))
    tracker.warmup(source.read(), 10)
    frames = []
    for _ in range(args.frames):
        image = source.read()
        truth = source.truth
        people, _ = tracker(image)
        matched, _ = match(people, truth.id_map)
        frames.append([(state, people[matched[state.actor]]) for state in truth.actors if state.actor in matched])
    return frames


def crossing_jitter(frames, config: SmoothingConfig | None) -> tuple[float, float, float, float]:
    """(jitter, wrist jitter, shake, wrist shake), % of body height."""
    filters, stats, shake = {}, {}, {}
    for index, entries in enumerate(frames):
        t = index / FPS
        for state, person in entries:
            valid = person.keypoint_scores >= 0.5
            points = person.keypoints
            if config is not None:
                f = filters.setdefault(state.actor, PoseFilter(config))
                points = f(t, points, valid, person.box)
            if state.visible < JITTER_VISIBLE:
                continue
            for j in np.flatnonzero(valid):
                u = (points[j, 0] - state.x0) / state.sx / state.crop_h
                v = (points[j, 1] - state.y0) / state.sy / state.crop_h
                stats.setdefault((state.actor, j), _Welford()).add(float(u), float(v))
                shake.setdefault((state.actor, j), _Shake()).add(index, float(u), float(v))

    def med(store, attr, joints=None):
        return float(np.median([getattr(w, attr) * 100 for (_, j), w in store.items()
                                if w.n >= 30 and (joints is None or j in joints)]))
    return med(stats, "std"), med(stats, "std", WRISTS), med(shake, "rms"), med(shake, "rms", WRISTS)


def swing_lag(config: SmoothingConfig, noise_pct: float, seed: int = 0, amplitude: float = 0.6,
              duration: float = 0.2) -> tuple[float, float]:
    """Largest error (% body height) during a move, and delay (ms) at peak speed.

    Default: a forehand wrist. With the root config, amplitude 1.5 and duration
    0.6 it is a short sprint of the whole body (peak 3.9 body heights/s, ~7 m/s).
    """
    rng = np.random.default_rng(seed)
    height_px = 400.0
    t = np.arange(0, 0.4 + duration + 0.4, 1 / FPS)
    phase = np.clip((t - 0.2) / duration, 0, 1)
    truth = amplitude * (1 - np.cos(math.pi * phase)) / 2 * height_px    # rest, swing, rest
    peak_speed = amplitude * math.pi / (2 * duration)                    # body heights/s
    errors_clean, errors_noisy = [], []
    for noisy in (False, True):
        f = OneEuroJoints(1, config)
        for k, (tk, xk) in enumerate(zip(t, truth)):
            n = rng.normal(0, noise_pct / 100 * height_px, 2) if noisy else np.zeros(2)
            out = f(tk, np.array([[xk, 0.0]]) + n, np.array([True]), height_px)
            if 0.2 <= tk <= 0.2 + duration + 0.1:
                (errors_noisy if noisy else errors_clean).append(abs(out[0, 0] - xk) / height_px * 100)
    max_lag_pct = max(errors_clean)
    return max(errors_noisy), max_lag_pct / 100 / peak_speed * 1000


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="yolo26x-pose.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--no-trt", dest="trt", action="store_false")
    parser.add_argument("--player-height", type=float, default=None)
    parser.add_argument("--frames", type=int, default=960)
    parser.add_argument("--min-cutoffs", type=float, nargs="+", default=[0.3, 0.5, 1.0, 1.5, 2.5, 4.0])
    parser.add_argument("--betas", type=float, nargs="+", default=[1.0, 3.0, 10.0])
    parser.add_argument("--root-min-cutoffs", type=float, nargs="+", default=[2.0])
    parser.add_argument("--root-betas", type=float, nargs="+", default=[10.0])
    args = parser.parse_args()

    frames = record(args)
    raw_body, raw_wrist, raw_shake, raw_wshake = crossing_jitter(frames, None)
    # Frame-to-frame noise: for independent per-frame errors, step RMS = sqrt(2) * per-frame RMS (2-D).
    noise = raw_wshake / 2     # per-axis std of the raw wrist noise
    print(f"raw: jitter {raw_body:.3f} % / wrists {raw_wrist:.3f} %, shake {raw_shake:.3f} % / wrists "
          f"{raw_wshake:.3f} % of body height (swing noise per axis {noise:.3f} %)\n")
    print(f"{'root_mc':>7} {'root_b':>6} {'min_cutoff':>10} {'beta':>6} {'jitter%':>8} {'wrist%':>7} {'shake%':>7} {'w_shake%':>8} "
          f"{'kept':>5}   {'swing err%':>10} {'lag ms':>6}   {'sprint err%':>11} {'lag ms':>6}")
    for rmc, rb, mc, beta in itertools.product(args.root_min_cutoffs, args.root_betas, args.min_cutoffs, args.betas):
        config = SmoothingConfig(min_cutoff=mc, beta=beta, root_min_cutoff=rmc, root_beta=rb)
        body, wrist, shake, wshake = crossing_jitter(frames, config)
        err, lag = swing_lag(config, noise)
        run_err, run_lag = swing_lag(config.root(), raw_shake / 4, amplitude=1.5, duration=0.6)
        print(f"{rmc:>7} {rb:>6} {mc:>10} {beta:>6} {body:>8.3f} {wrist:>7.3f} {shake:>7.3f} {wshake:>8.3f} "
              f"{shake / raw_shake:>5.0%}   {err:>10.2f} {lag:>6.1f}   {run_err:>11.2f} {run_lag:>6.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
