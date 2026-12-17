"""Opt-in pose datagrams for the Pi integration prototype."""

from __future__ import annotations

import hashlib
from importlib.util import find_spec, module_from_spec, spec_from_file_location
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from types import ModuleType
import uuid

from .export import pose_observations
from .slots import Slot

POSE_PORT = 41020
UDP_LIMIT_BYTES = 1200
MAX_POSE_AGE_US = 80_000
CAMERA_SENDER_ID = 301
CAMERA_CLOCK_ID = 1
BENCH_CALIBRATION_ID = 1
DEFAULT_SCHEMA = Path(__file__).resolve().parents[4] / "documentation" / "spec" / "motion.proto"


def _protoc() -> list[str]:
    if find_spec("grpc_tools") is not None:
        return [sys.executable, "-m", "grpc_tools.protoc"]
    exe = shutil.which("protoc")
    if exe:
        return [exe]
    torch = find_spec("torch")
    if torch and torch.origin:
        bundled = Path(torch.origin).parent / "bin" / ("protoc.exe" if os.name == "nt" else "protoc")
        if bundled.is_file():
            return [str(bundled)]
    raise ValueError("Install requirements-codec.txt or make protoc available on PATH for UDP output.")


def load_motion_codec(schema: Path) -> ModuleType:
    """Load bindings generated from the team-owned v0.3 schema."""
    schema = schema.resolve()
    if not schema.is_file():
        raise ValueError(f"Motion Tennis schema not found at {schema}. "
                         "Use --motion-schema to point at the shared v0.3 .proto file.")
    with tempfile.TemporaryDirectory(prefix="motion-yolo-proto-") as directory:
        compiled = subprocess.run(
            [*_protoc(), f"-I{schema.parent}", f"--python_out={directory}", str(schema)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        if compiled.returncode:
            raise ValueError(f"Protobuf generation failed: {compiled.stderr.strip()}")
        generated = Path(directory) / f"{schema.stem.replace('-', '_')}_pb2.py"
        spec = spec_from_file_location("motion_yolo_live_wire", generated)
        if spec is None or spec.loader is None:
            raise ValueError(f"Unable to load bindings for {schema.name}")
        codec = module_from_spec(spec)
        try:
            spec.loader.exec_module(codec)
        except ImportError as error:
            raise ValueError("Install requirements-codec.txt to load the Protobuf bindings.") from error

    if codec.DESCRIPTOR.package != "motion.v03":
        raise ValueError("UDP pose output requires a motion.v03 schema.")
    body = codec.Envelope.DESCRIPTOR.oneofs_by_name["body"].fields
    if {field.name: field.number for field in body if field.name in ("skeleton_frame", "frame_status")} != {
        "skeleton_frame": 21, "frame_status": 22,
    }:
        raise ValueError("The schema is missing the expected v0.3 pose message fields.")
    return codec


class PoseUdpSender:
    """Send at most four pose packets plus one status on a nonblocking socket."""

    def __init__(self, schema: Path, codec: ModuleType, host: str, port: int, *, width: int, height: int):
        self._codec = codec
        self._schema_sha256 = hashlib.sha256(schema.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self._endpoint = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_DGRAM)[0][4]
        self._width, self._height = width, height
        self._session_id = uuid.uuid4().bytes
        self._run_id = uuid.uuid4().bytes
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._sequence = 0
        self._last_frame_id = 0
        self._source_drops = 0
        self._closed = False
        self._counts = dict(
            frames=0, pose_packets_sent=0, status_packets_sent=0, stale_frames=0,
            dropped_frames=0, send_errors=0, oversized_packets=0,
        )

    def _envelope(self):
        self._sequence += 1
        return self._codec.Envelope(
            major=0, minor=3, sender_id=CAMERA_SENDER_ID,
            sender_session_id=self._session_id, run_id=self._run_id,
            message_seq=self._sequence, sent_time_us=time.perf_counter_ns() // 1000,
            clock_id=CAMERA_CLOCK_ID,
        )

    def _send(self, envelope, counter: str) -> bool:
        data = envelope.SerializeToString(deterministic=True)
        if len(data) > UDP_LIMIT_BYTES:
            self._counts["oversized_packets"] += 1
            return False
        try:
            self._sock.sendto(data, self._endpoint)
        except OSError:
            self._counts["send_errors"] += 1
            return False
        self._counts[counter] += 1
        return True

    def _send_pose(self, frame_id: int, capture_us: int, complete_us: int, person: dict) -> bool:
        envelope = self._envelope()
        pose = envelope.skeleton_frame
        pose.frame_id = frame_id
        pose.person_id = person["person_id"]
        # The bench stamps frame delivery on the host. The exposure time is unknown.
        pose.capture.value_us = capture_us
        pose.capture.clock_id = CAMERA_CLOCK_ID
        pose.capture.kind = self._codec.TIME_UNKNOWN
        pose.capture.timing_valid = False
        pose.processing_complete_us = complete_us
        pose.processing_clock_id = CAMERA_CLOCK_ID
        pose.image_width, pose.image_height = self._width, self._height
        pose.calibration_id = BENCH_CALIBRATION_ID
        pose.state = self._codec.TrackingState.Value(person["state"])
        for joint in person["joints"]:
            pose.joints.add(
                coco_joint_index=joint["coco_joint_index"], x_normalized=joint["x_normalized"],
                y_normalized=joint["y_normalized"], score=joint["score"],
                state=self._codec.TrackingState.Value(joint["state"]),
            )
        return self._send(envelope, "pose_packets_sent")

    def _send_status(self, frame_id: int, person_ids: list[int], ready: bool) -> bool:
        envelope = self._envelope()
        envelope.frame_status.frame_id = frame_id
        envelope.frame_status.person_ids.extend(person_ids)
        envelope.frame_status.frames_dropped_total = self._source_drops + self._counts["dropped_frames"]
        envelope.frame_status.camera_ready = ready
        return self._send(envelope, "status_packets_sent")

    def publish(self, *, frame_id: int, capture_ns: int, complete_ns: int,
                dropped_total: int, slots: list[Slot]) -> None:
        if self._closed or frame_id <= self._last_frame_id:
            raise ValueError("UDP output requires an open session and increasing frame IDs.")
        if len(slots) > 4:
            raise ValueError("The v0.3 pose stream supports at most four people.")
        self._last_frame_id = frame_id
        self._source_drops = dropped_total
        self._counts["frames"] += 1

        capture_us = capture_ns // 1000
        complete_us = complete_ns // 1000
        stale = time.perf_counter_ns() // 1000 - capture_us > MAX_POSE_AGE_US
        people = [] if stale else pose_observations(slots, self._width, self._height)
        sent = sum(self._send_pose(frame_id, capture_us, complete_us, person) for person in people)
        dropped = stale or sent != len(people)
        self._counts["stale_frames"] += int(stale)
        self._counts["dropped_frames"] += int(dropped)
        # Advertise the expected people even when a local send fails. The receiver can
        # then distinguish an incomplete frame from a frame with no visible people.
        person_ids = [person["person_id"] for person in people]
        if not self._send_status(frame_id, person_ids, ready=not stale) and not dropped:
            self._counts["dropped_frames"] += 1

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._last_frame_id:
                self._send_status(self._last_frame_id + 1, [], ready=False)
        finally:
            self._sock.close()
            self._closed = True

    def report(self) -> dict:
        return {
            "host": self._endpoint[0], "port": self._endpoint[1], "wire_version": "0.3",
            "schema_sha256": self._schema_sha256, "sender_id": CAMERA_SENDER_ID,
            "sender_session_id": self._session_id.hex(), "run_id": self._run_id.hex(),
            "clock_id": CAMERA_CLOCK_ID, "capture_timing_valid": False,
            "source_frames_dropped": self._source_drops, **self._counts,
        }
