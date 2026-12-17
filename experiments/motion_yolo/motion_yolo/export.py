"""Export slot observations in the camera-tracking S1 recorded-pose format.

The output can be replayed through the existing adapter, which then checks the
real YOLO output against the contract (17 joints, normalized coordinates, at
most four people, ordered timestamps and the 80 ms pose-age gate)::

    cd ../..        # repository root of motion-tennis-camera-tracking
    python -B -m tracking_adapter <run>/poses.jsonl --manifest <run>/manifest.json

Limits: demo video is not rectified and the calibration ID is a placeholder,
so coordinates are normalized to the raw frame. Capture time is the host time
at which the frame became available, not a sensor exposure time.
"""

from __future__ import annotations

import json
from pathlib import Path
import uuid

from .slots import Slot

# Pinned contract identity, copied from tracking_adapter/adapter.py at the repository root
# (tests/test_sources_export.py fails if they drift apart).
PROFILE_ID = "webcam-pi3-doubles-v3"
SCHEMA_SHA256 = "b6728e240316e957f5c5addb973f12f9a57fffbcdacc4331f3db5e06895f360b"
PROFILE_SHA256 = "a3533462fdebfd4c7c2f87eaa3bd579d3056170e3dcfc6a6c68ed34474c1d969"
TRACKED_MIN_SCORE = 0.5
CAPTURE_UNCERTAINTY_US = 1000
TIME_ORIGIN_US = 1_000_000


def pose_observations(slots: list[Slot], width: int, height: int) -> list[dict]:
    """Normalize the same visible COCO joints for file and UDP output."""
    people = []
    for slot in slots:
        person = slot.person
        if person is None:
            continue
        joints = []
        for index in range(17):
            score = float(min(1.0, max(0.0, person.keypoint_scores[index])))
            x = float(min(1.0, max(0.0, person.keypoints[index, 0] / width)))
            y = float(min(1.0, max(0.0, person.keypoints[index, 1] / height)))
            joints.append({"coco_joint_index": index, "x_normalized": round(x, 6),
                           "y_normalized": round(y, 6), "score": round(score, 4),
                           "state": "TRACKED" if score >= TRACKED_MIN_SCORE else "UNAVAILABLE"})
        people.append({"person_id": slot.number, "state": "TRACKED", "joints": joints})
    return people


class PoseExporter:
    def __init__(self, directory: Path, *, width: int, height: int, model_id: str, source_name: str,
                 origin_ns: int) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.width, self.height = width, height
        self.origin_ns = origin_ns
        self.session_id = uuid.uuid4().hex
        manifest = {
            "format": "motion-tennis-tracking-fixture-v1",
            "synthetic": True,   # recorded/generated demo input, not a live calibrated camera
            "profile_id": PROFILE_ID,
            "schema_sha256": SCHEMA_SHA256,
            "profile_sha256": PROFILE_SHA256,
            "sender_id": 301,
            "sender_session_id": self.session_id,
            "run_id": uuid.uuid4().hex,
            "clock_id": 1,
            "calibration_id": 1,
            "image_width": width,
            "image_height": height,
            "coordinate_space": "rectified_normalized_coco17",
            "preprocessing_id": f"motion-yolo-unrectified:{source_name}"[:128],
            "model_id": model_id[:128],
        }
        (self.directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        self._stream = (self.directory / "poses.jsonl").open("w", encoding="utf-8", newline="\n")

    def _us(self, ns: int) -> str:
        return str(TIME_ORIGIN_US + max(0, ns - self.origin_ns) // 1000)

    def write(self, *, frame_id: int, capture_ns: int, arrival_ns: int, complete_ns: int,
              dropped_total: int, slots: list[Slot]) -> None:
        record = {
            "sender_session_id": self.session_id,
            "frame_id": str(frame_id),
            "calibration_id": 1,
            "capture": {"value_us": self._us(capture_ns), "clock_id": 1, "kind": "DRIVER_FRAME",
                        "uncertainty_us": CAPTURE_UNCERTAINTY_US, "timing_valid": True},
            "arrival_us": self._us(arrival_ns),
            "processing_complete_us": self._us(complete_ns),
            "frames_dropped_total": str(dropped_total),
            "camera_ready": True,
            "people": pose_observations(slots, self.width, self.height),
        }
        self._stream.write(json.dumps(record, separators=(",", ":")) + "\n")

    def close(self) -> None:
        self._stream.close()
