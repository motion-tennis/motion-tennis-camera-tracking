"""Score tracking against the exact ground truth of synthetic sources.

Matching: each detected joint (confidence >= 0.5) votes for the actor whose
*visible* pixels it lands on (``FrameTruth.id_map``). A detection belongs to the
actor with the most votes (at least ``MIN_VOTES``). This stays correct while
people overlap, where box overlap would be ambiguous.

Identity: per actor, a change of track ID between consecutive matched frames is
an ID switch; a change of the displayed slot (P1..P4) is a slot switch.

Jitter: every actor is a rigidly moved photo, so each joint has one fixed true
position inside its photo. Detected joints are mapped back into photo
coordinates; their spread over time (std, as % of the photo height) is pure
estimation noise. Only frames where the actor is >= 95 % visible are used, so
occlusion does not count as jitter. When keypoint smoothing is on, jitter is
measured on the smoothed (displayed) joints and ``raw_*`` on the model output.
Players move, so smoothing lag also shows up here: a lagging joint sits at a
speed-dependent offset inside the photo, which adds to the spread.

Shake: jitter includes slow drift (the error changes as a player moves and
changes size), which no filter can remove without lag. What a viewer sees as
shaking is the frame-to-frame part: the RMS distance a joint moves inside its
photo between two consecutive frames. For a rigid photo the true value is 0.
"""

from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from .pose import Person

MIN_VOTES = 3
JOINT_MIN_CONF = 0.5
RECALL_VISIBLE = 0.6     # an actor at least this visible should be detected
JITTER_VISIBLE = 0.95    # only nearly unoccluded actors count for jitter
JITTER_MIN_SAMPLES = 30
WRISTS = (9, 10)


class _Welford:
    __slots__ = ("n", "mean_u", "mean_v", "m2")

    def __init__(self) -> None:
        self.n = 0
        self.mean_u = self.mean_v = self.m2 = 0.0

    def add(self, u: float, v: float) -> None:
        self.n += 1
        du, dv = u - self.mean_u, v - self.mean_v
        self.mean_u += du / self.n
        self.mean_v += dv / self.n
        self.m2 += du * (u - self.mean_u) + dv * (v - self.mean_v)

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else 0.0


def match(people: list[Person], id_map: np.ndarray) -> tuple[dict[int, int], int]:
    """Return ({actor: detection index}, unmatched detection count)."""
    h, w = id_map.shape
    best: dict[int, tuple[int, int]] = {}   # actor -> (votes, detection index)
    unmatched = 0
    for index, person in enumerate(people):
        ok = person.keypoint_scores >= JOINT_MIN_CONF
        pts = person.keypoints[ok].astype(int)
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        pts = pts[inside]
        labels = id_map[pts[:, 1], pts[:, 0]] if len(pts) else np.zeros(0, np.uint8)
        labels = labels[labels > 0]
        if len(labels) == 0:
            unmatched += 1
            continue
        counts = np.bincount(labels)
        actor = int(np.argmax(counts))
        votes = int(counts[actor])
        if votes < MIN_VOTES:
            unmatched += 1
        elif actor not in best:
            best[actor] = (votes, index)
        else:
            unmatched += 1   # a second detection on the same actor (duplicate)
            if votes > best[actor][0]:
                best[actor] = (votes, index)
    return {actor: index for actor, (_, index) in best.items()}, unmatched


class _Shake:
    __slots__ = ("last_frame", "last", "n", "sq")

    def __init__(self) -> None:
        self.last_frame, self.last, self.n, self.sq = -2, (0.0, 0.0), 0, 0.0

    def add(self, frame: int, u: float, v: float) -> None:
        if frame == self.last_frame + 1:
            self.n += 1
            self.sq += (u - self.last[0]) ** 2 + (v - self.last[1]) ** 2
        self.last_frame, self.last = frame, (u, v)

    @property
    def rms(self) -> float:
        return math.sqrt(self.sq / self.n) if self.n else 0.0


def _median_of(store, attr: str, joints=None) -> float | None:
    values = [getattr(w, attr) * 100 for (_, j), w in store.items()
              if w.n >= JITTER_MIN_SAMPLES and (joints is None or j in joints)]
    return round(float(np.median(values)), 3) if values else None


class TruthScore:
    def __init__(self) -> None:
        self.frames = 0
        self.false_people = 0
        self.visible_frames = defaultdict(int)   # actor -> frames with visible >= RECALL_VISIBLE
        self.hits = defaultdict(int)
        self.shown = defaultdict(int)   # matched and displayed in a slot (not waiting)
        self.occluded_hits = defaultdict(int)    # matched while less than RECALL_VISIBLE visible
        self.id_switches = defaultdict(int)
        self.slot_switches = defaultdict(int)
        self.track_ids = defaultdict(set)
        self.slots = defaultdict(set)
        self._last_track: dict[int, int] = {}
        self._last_slot: dict[int, int] = {}
        self._jitter: dict[tuple[int, int], _Welford] = defaultdict(_Welford)
        self._raw_jitter: dict[tuple[int, int], _Welford] = defaultdict(_Welford)
        self._shake: dict[tuple[int, int], _Shake] = defaultdict(_Shake)
        self._raw_shake: dict[tuple[int, int], _Shake] = defaultdict(_Shake)
        self.min_visible = defaultdict(lambda: 1.0)

    def update(self, people: list[Person], slot_of: dict[int, int], truth,
               raw: list[Person] | None = None) -> None:
        """``slot_of`` maps every track ID that holds a slot to its slot number.

        ``raw``: the same detections before smoothing, same order as ``people``.
        """
        self.frames += 1
        matched, unmatched = match(raw if raw is not None else people, truth.id_map)
        self.false_people += unmatched
        for state in truth.actors:
            actor = state.actor
            self.min_visible[actor] = min(self.min_visible[actor], state.visible)
            index = matched.get(actor)
            if state.visible >= RECALL_VISIBLE:
                self.visible_frames[actor] += 1
                if index is not None:
                    self.hits[actor] += 1
                    if people[index].track_id in slot_of:
                        self.shown[actor] += 1
            elif index is not None:
                self.occluded_hits[actor] += 1
            if index is None:
                continue
            person = people[index]
            if person.track_id is not None:
                self.track_ids[actor].add(person.track_id)
                last = self._last_track.get(actor)
                if last is not None and last != person.track_id:
                    self.id_switches[actor] += 1
                self._last_track[actor] = person.track_id
                slot = slot_of.get(person.track_id)
                if slot is not None:
                    self.slots[actor].add(slot)
                    last_slot = self._last_slot.get(actor)
                    if last_slot is not None and last_slot != slot:
                        self.slot_switches[actor] += 1
                    self._last_slot[actor] = slot
            if state.visible >= JITTER_VISIBLE:
                self._add_jitter(self._jitter, self._shake, self.frames, actor, person, state)
                if raw is not None:
                    self._add_jitter(self._raw_jitter, self._raw_shake, self.frames, actor, raw[index], state)

    @staticmethod
    def _add_jitter(store, shake, frame: int, actor: int, person: Person, state) -> None:
        for j in range(17):
            if person.keypoint_scores[j] < JOINT_MIN_CONF:
                continue
            u = float((person.keypoints[j, 0] - state.x0) / state.sx / state.crop_h)
            v = float((person.keypoints[j, 1] - state.y0) / state.sy / state.crop_h)
            store[(actor, j)].add(u, v)
            shake[(actor, j)].add(frame, u, v)

    def report(self) -> dict:
        actors = sorted(set(self.min_visible))
        per_actor = []
        for actor in actors:
            visible = self.visible_frames[actor]
            joints = [w.std * 100 for (a, _), w in self._jitter.items() if a == actor and w.n >= JITTER_MIN_SAMPLES]
            per_actor.append({
                "actor": actor,
                "recall_visible": round(self.hits[actor] / visible, 4) if visible else None,
                "shown_visible": round(self.shown[actor] / visible, 4) if visible else None,
                "visible_frames": visible,
                "detected_while_occluded": self.occluded_hits[actor],
                "min_visible": round(self.min_visible[actor], 3),
                "id_switches": self.id_switches[actor],
                "slot_switches": self.slot_switches[actor],
                "track_ids": sorted(self.track_ids[actor]),
                "slots": sorted(self.slots[actor]),
                "jitter_median_pct": round(float(np.median(joints)), 3) if joints else None,
            })
        all_joints = [w.std * 100 for w in self._jitter.values() if w.n >= JITTER_MIN_SAMPLES]
        wrists = [w.std * 100 for (_, j), w in self._jitter.items() if j in WRISTS and w.n >= JITTER_MIN_SAMPLES]
        visible_total = sum(self.visible_frames.values())
        return {
            "frames": self.frames,
            "recall_visible": round(sum(self.hits.values()) / visible_total, 4) if visible_total else None,
            "shown_visible": round(sum(self.shown.values()) / visible_total, 4) if visible_total else None,
            "false_people_per_frame": round(self.false_people / self.frames, 4) if self.frames else 0.0,
            "id_switches": sum(self.id_switches.values()),
            "slot_switches": sum(self.slot_switches.values()),
            "jitter_median_pct": round(float(np.median(all_joints)), 3) if all_joints else None,
            "jitter_p90_pct": round(float(np.percentile(all_joints, 90)), 3) if all_joints else None,
            "wrist_jitter_median_pct": round(float(np.median(wrists)), 3) if wrists else None,
            "shake_median_pct": _median_of(self._shake, "rms"),
            "wrist_shake_median_pct": _median_of(self._shake, "rms", WRISTS),
            "raw_jitter_median_pct": _median_of(self._raw_jitter, "std"),
            "raw_wrist_jitter_median_pct": _median_of(self._raw_jitter, "std", WRISTS),
            "raw_shake_median_pct": _median_of(self._raw_shake, "rms"),
            "raw_wrist_shake_median_pct": _median_of(self._raw_shake, "rms", WRISTS),
            "actors": per_actor,
            "definitions": {
                "recall_visible": f"matched / frames where the actor is >= {RECALL_VISIBLE:.0%} visible",
                "shown_visible": "like recall_visible, but the person must also be displayed in a slot "
                                 "(not waiting behind a reserved slot)",
                "jitter": f"std of joint position inside the photo, % of photo height, actor >= {JITTER_VISIBLE:.0%} visible",
                "shake": "RMS movement of a joint inside the photo between consecutive frames, % of photo height "
                         "(true value 0); the visible frame-to-frame part of jitter",
            },
        }
