"""Fast OpenCV overlay: downscale first, then draw, so drawing cost stays flat."""

from __future__ import annotations

import cv2
import numpy as np

from .pose import COCO17_EDGES
from .slots import Slot
from .sources import Lane

# Ultralytics zeroes the coordinates of keypoints below 0.5 confidence, so never
# draw those: they would all point at the image origin.
KEYPOINT_MIN_SCORE = 0.5   # below this a joint is not drawn
CONFIDENT_SCORE = 0.75     # at or above this a bone is drawn thick


def render(image: np.ndarray, slots: list[Slot], lanes: list[Lane], hud: list[str],
           max_width: int = 1280) -> np.ndarray:
    scale = min(1.0, max_width / image.shape[1])
    if scale < 1.0:
        view = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)),
                          interpolation=cv2.INTER_LINEAR)
    else:
        view = image.copy()
    ui = max(1.0, view.shape[1] / 1280)   # text and line size follow the render width
    for lane in lanes:
        p0 = (int(lane.x0 * scale), int(lane.y0 * scale))
        p1 = (int(lane.x1 * scale) - 1, int(lane.y1 * scale) - 1)
        cv2.rectangle(view, p0, p1, (90, 90, 90), 1)
        cv2.putText(view, f"lane {lane.number}", (p0[0] + 6, p1[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * ui, (170, 170, 170), round(ui), cv2.LINE_AA)
    for slot in slots:
        person = slot.person
        if person is None:
            continue
        color = slot.color
        pts = person.keypoints * scale
        conf = person.keypoint_scores
        for a, b in COCO17_EDGES:
            if conf[a] < KEYPOINT_MIN_SCORE or conf[b] < KEYPOINT_MIN_SCORE:
                continue
            thick = round((4 if min(conf[a], conf[b]) >= CONFIDENT_SCORE else 2) * ui)
            cv2.line(view, (int(pts[a, 0]), int(pts[a, 1])), (int(pts[b, 0]), int(pts[b, 1])),
                     color, thick, cv2.LINE_AA)
        for j in range(len(pts)):
            if conf[j] >= KEYPOINT_MIN_SCORE:
                cv2.circle(view, (int(pts[j, 0]), int(pts[j, 1])), round(4 * ui), color, -1, cv2.LINE_AA)
        x0, y0 = int(person.box[0] * scale), int(person.box[1] * scale)
        label = f"P{slot.number}  id {person.track_id}"
        org = (x0, max(int(20 * ui), y0 - int(8 * ui)))
        cv2.putText(view, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * ui, (0, 0, 0), round(4 * ui), cv2.LINE_AA)
        cv2.putText(view, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * ui, color, round(1.5 * ui), cv2.LINE_AA)
    if not hud:
        return view
    # Status text gets its own bar above the image so it never covers a skeleton.
    line_h = int(30 * ui)
    bar = np.full((line_h * len(hud) + int(14 * ui), view.shape[1], 3), 24, np.uint8)
    y = int(24 * ui)
    for line in hud:
        cv2.putText(bar, line, (int(12 * ui), y), cv2.FONT_HERSHEY_SIMPLEX, 0.65 * ui, (235, 235, 235),
                    round(1.5 * ui), cv2.LINE_AA)
        y += line_h
    return np.vstack((bar, view))
