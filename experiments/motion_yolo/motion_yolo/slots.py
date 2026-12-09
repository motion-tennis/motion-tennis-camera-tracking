"""Four stable person slots keyed by track ID, with occlusion recovery.

Base rules match ``testenv/src/PersonTracking.cs`` so YOLO and Kinect runs can
be compared directly:

* A slot keeps its track ID while the tracker reports it.
* A vanished ID keeps its slot reserved for ``grace_s`` seconds; its skeleton is
  hidden immediately.
* Free slots are filled by newcomers ordered left to right.
* Extra people wait without displacing an active assignment.

Rebinding (on by default, ``rebind=False`` gives the plain Kinect rules): the
crossing test showed that trackers often return a person with a *new* track ID
after even a short partial occlusion. Under the base rules that person then
waits behind their own reserved slot for up to 3 s and is not shown. With
rebinding, a new track ID takes over a reserved slot when it appears close to
where that slot's person was last seen *and* its torso colors match. Only
reserved (lost) slots can be taken over, never a visible one.

This is session-scoped display identity, not team or controller assignment.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .pose import Person

CAPACITY = 4
GRACE_SECONDS = 3.0
# BGR. Kinect testenv palette: cyan, orange, green, magenta.
PALETTE = ((255, 207, 54), (64, 171, 255), (83, 230, 126), (234, 112, 237))

REBIND_MAX_DISTANCE = 1.0     # center distance in units of the newcomer's box height
REBIND_MAX_COLOR_DIST = 0.45  # Bhattacharyya distance of torso HSV histograms (0 = identical)
APPEARANCE_EMA = 0.1          # update weight of a new torso histogram
OVERLAP_FREEZE = 0.05         # do not learn appearance while boxes overlap (occluder colors)


def _iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def torso_histogram(image: np.ndarray, person: Person) -> np.ndarray | None:
    """Normalized hue/saturation histogram of the shoulder-hip region."""
    torso = [5, 6, 11, 12]
    ok = person.keypoint_scores[torso] >= 0.5
    bx0, by0, bx1, by1 = person.box
    region = None
    if ok.sum() >= 3:
        pts = person.keypoints[torso][ok]
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        pad = 0.1 * max(x1 - x0, y1 - y0)
        if min(x1 - x0, y1 - y0) >= 0.1 * (by1 - by0):   # torso joints span a real area
            region = (x0 - pad, y0, x1 + pad, y1)
    if region is None:   # no usable torso joints: middle of the box
        w, h = bx1 - bx0, by1 - by0
        region = (bx0 + 0.25 * w, by0 + 0.2 * h, bx1 - 0.25 * w, by0 + 0.6 * h)
    x0, y0, x1, y1 = region
    h, w = image.shape[:2]
    x0, y0 = int(max(0, x0)), int(max(0, y0))
    x1, y1 = int(min(w, x1)), int(min(h, y1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    hsv = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, None).flatten()


@dataclass
class Slot:
    number: int
    track_id: int | None = None
    visible: bool = False
    last_seen: float = -1.0
    person: Person | None = None
    assignments: int = 0       # how many different track IDs this slot has held
    rebinds: int = 0           # how many of those came from occlusion recovery
    last_center: tuple[float, float] | None = None
    appearance: np.ndarray | None = None

    @property
    def color(self) -> tuple[int, int, int]:
        return PALETTE[self.number - 1]


class SlotAssigner:
    def __init__(self, capacity: int = CAPACITY, grace_s: float = GRACE_SECONDS, rebind: bool = True) -> None:
        self.capacity = capacity
        self.grace_s = grace_s
        self.rebind = rebind
        self.slots = [Slot(i + 1) for i in range(capacity)]
        self.visible_count = 0
        self.extra_people = 0
        self.untracked = 0   # detections without a track ID in the last update

    def update(self, people: list[Person], now: float, image: np.ndarray | None = None) -> None:
        unique: dict[int, Person] = {}
        self.untracked = 0
        for person in people:
            if person.track_id is None:
                self.untracked += 1
            elif person.track_id not in unique:
                unique[person.track_id] = person

        assigned: set[int] = set()
        for slot in self.slots:
            if slot.track_id is None:
                continue
            person = unique.get(slot.track_id)
            if person is not None:
                self._set(slot, person, now)
                assigned.add(slot.track_id)
            else:
                slot.visible = False
                slot.person = None
                if now - slot.last_seen >= self.grace_s:
                    self._clear(slot)

        newcomers = [p for tid, p in unique.items() if tid not in assigned]
        histograms = {}
        if image is not None:
            for person in unique.values():
                histograms[person.track_id] = torso_histogram(image, person)
        if self.rebind and newcomers and image is not None:
            newcomers = self._rebind(newcomers, histograms, now)

        queue = iter(sorted(newcomers, key=lambda p: (p.center[0], p.track_id)))
        for slot in self.slots:
            if slot.track_id is not None:
                continue
            person = next(queue, None)
            if person is None:
                break
            slot.assignments += 1
            slot.appearance = None
            self._set(slot, person, now)

        if image is not None:
            self._learn_appearance(people, histograms)
        self.visible_count = sum(slot.visible for slot in self.slots)
        self.extra_people = len(unique) - self.visible_count

    def _rebind(self, newcomers: list[Person], histograms: dict, now: float) -> list[Person]:
        """Give reserved slots to newcomers that are near and look alike; return the rest."""
        candidates = []
        for person in newcomers:
            hist = histograms.get(person.track_id)
            height = max(1.0, person.box[3] - person.box[1])
            for slot in self.slots:
                if slot.track_id is None or slot.visible or slot.last_center is None:
                    continue
                distance = np.hypot(person.center[0] - slot.last_center[0],
                                    person.center[1] - slot.last_center[1]) / height
                if distance > REBIND_MAX_DISTANCE:
                    continue
                color = (cv2.compareHist(hist, slot.appearance, cv2.HISTCMP_BHATTACHARYYA)
                         if hist is not None and slot.appearance is not None else 1.0)
                if color > REBIND_MAX_COLOR_DIST:
                    continue
                candidates.append((color + 0.5 * distance, person.track_id, slot.number))
        taken_people, taken_slots = set(), set()
        for _, track_id, number in sorted(candidates):
            if track_id in taken_people or number in taken_slots:
                continue
            taken_people.add(track_id)
            taken_slots.add(number)
            slot = self.slots[number - 1]
            person = next(p for p in newcomers if p.track_id == track_id)
            slot.assignments += 1
            slot.rebinds += 1
            self._set(slot, person, now)
        return [p for p in newcomers if p.track_id not in taken_people]

    def _learn_appearance(self, people: list[Person], histograms: dict) -> None:
        for slot in self.slots:
            if not slot.visible or slot.person is None:
                continue
            hist = histograms.get(slot.track_id)
            if hist is None:
                continue
            overlapped = any(other is not slot.person and _iou(other.box, slot.person.box) > OVERLAP_FREEZE
                             for other in people)
            if slot.appearance is None:
                slot.appearance = hist.copy()
            elif not overlapped:
                slot.appearance = (1 - APPEARANCE_EMA) * slot.appearance + APPEARANCE_EMA * hist

    @staticmethod
    def _set(slot: Slot, person: Person, now: float) -> None:
        slot.track_id = person.track_id
        slot.person = person
        slot.visible = True
        slot.last_seen = now
        slot.last_center = person.center

    @staticmethod
    def _clear(slot: Slot) -> None:
        slot.track_id = None
        slot.last_seen = -1.0
        slot.last_center = None
        slot.appearance = None

    def visible(self) -> list[Slot]:
        return [slot for slot in self.slots if slot.visible and slot.person is not None]
