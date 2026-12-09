"""Run statistics and acceptance gates.

Default targets come from the camera-tracking reference profile: at least 30
pose updates/s for four people (60 preferred) and a pose age of at most 80 ms.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import math

from .pose import Person, PoseTiming
from .sources import Lane
from .truth import TruthScore


def summarize(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    ordered = sorted(values)

    def pct(p: float) -> float:
        k = (len(ordered) - 1) * p / 100
        lo, hi = math.floor(k), math.ceil(k)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)

    return {"count": len(ordered), "mean": round(sum(ordered) / len(ordered), 3),
            "p50": round(pct(50), 3), "p95": round(pct(95), 3), "p99": round(pct(99), 3),
            "max": round(ordered[-1], 3)}


@dataclass
class Targets:
    min_fps: float = 30.0
    preferred_fps: float = 60.0
    max_e2e_p95_ms: float = 80.0
    min_exact_count_rate: float = 0.95
    max_skip_rate: float = 0.05
    max_id_switches: int = 0


class RollingRate:
    """Frames per second over a short window, for the live HUD."""

    def __init__(self, window_s: float = 1.0) -> None:
        self.window_ns = int(window_s * 1e9)
        self._stamps: deque[int] = deque()

    def tick(self, now_ns: int) -> float:
        self._stamps.append(now_ns)
        while self._stamps and now_ns - self._stamps[0] > self.window_ns:
            self._stamps.popleft()
        if len(self._stamps) < 2:
            return 0.0
        return (len(self._stamps) - 1) * 1e9 / max(1, self._stamps[-1] - self._stamps[0])


@dataclass
class LaneState:
    lane: Lane
    frames_exact: int = 0
    frames_missing: int = 0
    frames_crowded: int = 0
    last_track_id: int | None = None
    id_switches: int = 0
    track_ids: set = field(default_factory=set)


class RunMetrics:
    def __init__(self, expected_people: int | None = None, lanes: list[Lane] | None = None,
                 settle_frames: int = 10) -> None:
        self.expected = expected_people
        self.settle = settle_frames
        self.startup_e2e_ms: list[float] = []
        self.frames = 0
        self.series: dict[str, list[float]] = {name: [] for name in (
            "e2e_ms", "queue_ms", "pose_call_ms", "preprocess_ms", "inference_ms", "postprocess_ms",
            "tracking_ms", "slots_ms", "render_ms", "loop_ms")}
        self.detected_hist: Counter = Counter()
        self.visible_hist: Counter = Counter()
        self.exact_frames = 0
        self.extra_frames = 0
        self.untracked_detections = 0
        self.track_ids: set[int] = set()
        self.lanes = [LaneState(lane) for lane in lanes or []]
        self.truth: TruthScore | None = None

    def record(self, *, capture_ns: int, arrival_ns: int, complete_ns: int, loop_ns: int,
               people: list[Person], pose: PoseTiming, slots_ms: float, render_ms: float | None,
               visible: int, extra: int, untracked: int, truth=None,
               slot_of: dict[int, int] | None = None, shown_people: list[Person] | None = None) -> None:
        """``shown_people``: ``people`` with the displayed (smoothed) keypoints, same order."""
        if truth is not None:
            if self.truth is None:
                self.truth = TruthScore()
            if shown_people is not None:
                self.truth.update(shown_people, slot_of or {}, truth, raw=people)
            else:
                self.truth.update(people, slot_of or {}, truth)
        self.frames += 1
        if self.frames <= self.settle:
            self.startup_e2e_ms.append(round((complete_ns - capture_ns) / 1e6, 3))
        if self.frames > self.settle:
            s = self.series
            s["e2e_ms"].append((complete_ns - capture_ns) / 1e6)
            s["queue_ms"].append((arrival_ns - capture_ns) / 1e6)
            s["pose_call_ms"].append(pose.call_ms)
            s["preprocess_ms"].append(pose.preprocess_ms)
            s["inference_ms"].append(pose.inference_ms)
            s["postprocess_ms"].append(pose.postprocess_ms)
            s["tracking_ms"].append(pose.tracking_ms)
            s["slots_ms"].append(slots_ms)
            s["loop_ms"].append(loop_ns / 1e6)
            if render_ms is not None:
                s["render_ms"].append(render_ms)
        tracked = [p for p in people if p.track_id is not None]
        self.detected_hist[len(people)] += 1
        self.visible_hist[visible] += 1
        self.untracked_detections += untracked
        self.track_ids.update(p.track_id for p in tracked)
        if self.expected is not None and visible == self.expected and extra == 0:
            self.exact_frames += 1
        if extra:
            self.extra_frames += 1
        for state in self.lanes:
            inside = [p for p in tracked if state.lane.contains(*p.center)]
            if not inside:
                state.frames_missing += 1
                continue
            if len(inside) > 1:
                state.frames_crowded += 1
                continue
            state.frames_exact += 1
            track_id = inside[0].track_id
            state.track_ids.add(track_id)
            if state.last_track_id is not None and track_id != state.last_track_id:
                state.id_switches += 1
            state.last_track_id = track_id

    def report(self, *, wall_s: float, produced: int, skipped: int, late: int,
               slot_assignments: list[int], targets: Targets, paced: bool = True) -> dict:
        processed_fps = self.frames / wall_s if wall_s > 0 else 0.0
        source_fps = produced / wall_s if wall_s > 0 else 0.0
        skip_rate = skipped / produced if produced else 0.0
        timing = {name: summarize(values) for name, values in self.series.items() if values}
        people = {
            "expected": self.expected,
            "detected_per_frame": dict(sorted(self.detected_hist.items())),
            "visible_slots_per_frame": dict(sorted(self.visible_hist.items())),
            "frames_with_extra_people": self.extra_frames,
            "untracked_detections": self.untracked_detections,
            "unique_track_ids": len(self.track_ids),
            "slot_assignments": slot_assignments,
        }
        if self.expected is not None and self.frames:
            people["exact_count_rate"] = round(self.exact_frames / self.frames, 4)
        lanes = [{
            "lane": s.lane.number,
            "exact_rate": round(s.frames_exact / self.frames, 4) if self.frames else 0.0,
            "missing_frames": s.frames_missing,
            "crowded_frames": s.frames_crowded,
            "id_switches": s.id_switches,
            "track_ids": sorted(s.track_ids),
        } for s in self.lanes]

        gates = []

        def gate(name: str, value, target, passed: bool, note: str = "") -> None:
            gates.append({"gate": name, "value": value, "target": target, "pass": bool(passed),
                          **({"note": note} if note else {})})

        gate("processed_fps >= min", round(processed_fps, 2), targets.min_fps, processed_fps >= targets.min_fps)
        note = "Preferred, not required. 1% tolerance: a paced source cannot exceed its own rate."
        if paced and source_fps < targets.preferred_fps * 0.99:
            note += f" Source-limited: it delivers {source_fps:.0f} fps; use --fps 60 or --unpaced."
        gate("processed_fps >= preferred", round(processed_fps, 2), targets.preferred_fps,
             processed_fps >= targets.preferred_fps * 0.99, note)
        e2e = timing.get("e2e_ms", {})
        if e2e.get("count"):
            gate("e2e p95 ms <= pose age limit", e2e["p95"], targets.max_e2e_p95_ms,
                 e2e["p95"] <= targets.max_e2e_p95_ms, "Capture to processing complete; excludes network.")
        if paced:
            gate("skip rate <= max", round(skip_rate, 4), targets.max_skip_rate, skip_rate <= targets.max_skip_rate,
                 "Frames replaced in the latest-frame slot before inference took them.")
        if "exact_count_rate" in people:
            gate("exact person count rate", people["exact_count_rate"], targets.min_exact_count_rate,
                 people["exact_count_rate"] >= targets.min_exact_count_rate)
        if lanes:
            switches = sum(lane["id_switches"] for lane in lanes)
            gate("lane identity switches", switches, targets.max_id_switches, switches <= targets.max_id_switches)
        elif self.expected is not None and self.truth is None:
            excess = max(0, len(self.track_ids) - self.expected)
            gate("extra track IDs beyond expected", excess, targets.max_id_switches,
                 excess <= targets.max_id_switches, "Proxy for identity switches when no lanes are known.")
        ground_truth = self.truth.report() if self.truth else None
        if ground_truth and ground_truth["recall_visible"] is not None:
            gate("recall of visible people", ground_truth["recall_visible"], targets.min_exact_count_rate,
                 ground_truth["recall_visible"] >= targets.min_exact_count_rate,
                 "Ground truth: people at least 60 % visible.")
            gate("shown share of visible people", ground_truth["shown_visible"], targets.min_exact_count_rate,
                 ground_truth["shown_visible"] >= targets.min_exact_count_rate,
                 "Detected and displayed in a slot P1..P4.")
            gate("tracker ID switches (ground truth)", ground_truth["id_switches"], targets.max_id_switches,
                 ground_truth["id_switches"] <= targets.max_id_switches,
                 "Informational: slot rebinding hides tracker-internal switches; slot switches are the gate.")
            gate("slot switches (ground truth)", ground_truth["slot_switches"], targets.max_id_switches,
                 ground_truth["slot_switches"] <= targets.max_id_switches, "Displayed P1..P4 changed for a person.")

        return {
            "frames_processed": self.frames,
            "frames_produced": produced,
            "frames_skipped": skipped,
            "source_late_frames": late,
            "wall_seconds": round(wall_s, 3),
            "processed_fps": round(processed_fps, 2),
            "source_fps": round(source_fps, 2),
            "skip_rate": round(skip_rate, 4),
            "timing_ms": timing,
            "timing_note": f"First {self.settle} frames excluded from timing; see startup_e2e_ms.",
            "startup_e2e_ms": self.startup_e2e_ms,
            "people": people,
            "lanes": lanes,
            "ground_truth": ground_truth,
            "gates": gates,
            "passed": all(g["pass"] for g in gates
                          if "Preferred" not in g.get("note", "") and "Informational" not in g.get("note", "")),
        }
