"""Keypoint smoothing per slot with a One-Euro filter.

One-Euro (Casiez, Roussel, Vogel, CHI 2012) is a low-pass filter whose cutoff
rises with speed: a player standing still gets strong smoothing (little
jitter), a fast swing gets almost none (little lag).

Two filters per person: the body center (mean of the valid shoulders and hips)
gets a light, fast filter, and each joint's offset from the center gets the
main one. Walking and zooming then barely lag, while limb noise is smoothed.
Filtering absolute positions with a single filter made the crossing test
*worse*: walking-speed lag outweighed the model's small noise.

Filter details, per joint as a 2-D point:

* cutoff = ``min_cutoff + beta * speed``, with speed in body heights per second
  (body height = the person's box height), so the same settings fit near and
  far players.
* Time steps come from capture timestamps, so skipped frames are handled.
* Joints below confidence 0.5 are passed through untouched (Ultralytics zeroes
  their coordinates) and keep no history; a joint that was missing for more
  than ``reset_gap_s`` restarts from its new position.
* State belongs to a slot, so it survives occlusion recovery (the same player
  rebound to their slot) and is reset when a different person takes the slot.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from .pose import Person

JOINT_MIN_CONF = 0.5

# Tuned on the crossing test (jitter) and a synthetic forehand (lag); see README.
DEFAULT_MIN_CUTOFF = 2.0   # Hz at rest
DEFAULT_BETA = 10.0        # Hz added per body height per second of joint speed
DEFAULT_D_CUTOFF = 4.0     # Hz, smoothing of the speed estimate itself
RESET_GAP_S = 0.25
DEFAULT_ROOT_MIN_CUTOFF = 2.0
DEFAULT_ROOT_BETA = 100.0


def _alpha(dt: float | np.ndarray, cutoff: float | np.ndarray) -> np.ndarray:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


@dataclass(frozen=True)
class SmoothingConfig:
    min_cutoff: float = DEFAULT_MIN_CUTOFF
    beta: float = DEFAULT_BETA
    d_cutoff: float = DEFAULT_D_CUTOFF
    reset_gap_s: float = RESET_GAP_S
    # Body center (mean of shoulders and hips): its own, lighter filter, because
    # lag here shifts the whole skeleton while the player runs.
    root_min_cutoff: float = DEFAULT_ROOT_MIN_CUTOFF
    root_beta: float = DEFAULT_ROOT_BETA

    def root(self) -> "SmoothingConfig":
        return SmoothingConfig(min_cutoff=self.root_min_cutoff, beta=self.root_beta, d_cutoff=self.d_cutoff,
                               reset_gap_s=self.reset_gap_s, root_min_cutoff=self.root_min_cutoff,
                               root_beta=self.root_beta)


class OneEuroJoints:
    """One-Euro filter for N 2-D points with per-point validity."""

    def __init__(self, n: int, config: SmoothingConfig) -> None:
        self.config = config
        self.x = np.zeros((n, 2))
        self.dx = np.zeros((n, 2))
        self.t = np.full(n, -np.inf)

    def __call__(self, t: float, points: np.ndarray, valid: np.ndarray, scale: float) -> np.ndarray:
        c = self.config
        out = points.astype(float).copy()
        dt = t - self.t
        fresh = valid & ~(dt <= c.reset_gap_s)          # first sight, or back after a long gap
        live = valid & ~fresh & (dt > 0)
        self.x[fresh] = out[fresh]
        self.dx[fresh] = 0.0
        if live.any():
            d = dt[live][:, None]
            a_d = _alpha(d, c.d_cutoff)
            self.dx[live] = a_d * (out[live] - self.x[live]) / d + (1 - a_d) * self.dx[live]
            speed = np.linalg.norm(self.dx[live], axis=1, keepdims=True) / max(scale, 1.0)
            a = _alpha(d, c.min_cutoff + c.beta * speed)
            self.x[live] = a * out[live] + (1 - a) * self.x[live]
        out[valid] = self.x[valid]
        self.t[valid] = t
        return out


TORSO = (5, 6, 11, 12)


def body_center(points: np.ndarray, valid: np.ndarray, box) -> np.ndarray:
    torso = [j for j in TORSO if valid[j]]
    if len(torso) >= 2:
        return points[torso].astype(float).mean(axis=0)
    x0, y0, x1, y1 = box
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2])


class PoseFilter:
    """Root-relative One-Euro filter for one person's 17 joints."""

    def __init__(self, config: SmoothingConfig) -> None:
        self.offsets = OneEuroJoints(17, config)
        self.center = OneEuroJoints(1, config.root())

    def __call__(self, t: float, points: np.ndarray, valid: np.ndarray, box) -> np.ndarray:
        raw_center = body_center(points, valid, box)
        scale = box[3] - box[1]
        center = self.center(t, raw_center[None], np.array([True]), scale)[0]
        return self.offsets(t, points - raw_center, valid, scale) + center


class PoseSmoother:
    """Smooths the keypoints of every visible slot in place and returns them by track ID."""

    def __init__(self, config: SmoothingConfig | None = None) -> None:
        self.config = config or SmoothingConfig()
        self._filters: dict[int, tuple[int, PoseFilter]] = {}   # slot -> (occupant number, filter)

    def apply(self, slots, now: float) -> dict[int, Person]:
        smoothed: dict[int, Person] = {}
        for slot in slots:
            occupant = slot.assignments - slot.rebinds   # changes only when a different person takes the slot
            entry = self._filters.get(slot.number)
            if entry is None or entry[0] != occupant:
                entry = (occupant, PoseFilter(self.config))
                self._filters[slot.number] = entry
            person = slot.person
            if not slot.visible or person is None:
                continue
            valid = person.keypoint_scores >= JOINT_MIN_CONF
            keypoints = entry[1](now, person.keypoints, valid, person.box)
            slot.person = replace(person, keypoints=keypoints.astype(person.keypoints.dtype))
            smoothed[person.track_id] = slot.person
        return smoothed
