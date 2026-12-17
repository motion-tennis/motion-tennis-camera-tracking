"""Verify the live sender with the shared schema and a real loopback socket."""

import socket
import time

import pytest

from helpers import person
from motion_yolo.slots import SlotAssigner
from motion_yolo.udp import DEFAULT_SCHEMA, UDP_LIMIT_BYTES, PoseUdpSender, _protoc, load_motion_codec


@pytest.fixture(scope="module")
def codec():
    if not DEFAULT_SCHEMA.is_file():
        pytest.skip("The UDP tests need the shared schema in the sibling documentation checkout")
    pytest.importorskip("google.protobuf")
    try:
        _protoc()
    except ValueError as error:
        pytest.skip(str(error))
    return load_motion_codec(DEFAULT_SCHEMA)


@pytest.fixture()
def pair(codec):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(1)
        host, port = receiver.getsockname()
        sender = PoseUdpSender(DEFAULT_SCHEMA, codec, host, port, width=640, height=480)
        try:
            yield sender, receiver
        finally:
            sender.close()


def receive(receiver, codec):
    data, _ = receiver.recvfrom(2048)
    assert len(data) <= UDP_LIMIT_BYTES
    return codec.Envelope.FromString(data)


def test_four_person_frame_and_shutdown_status(codec, pair):
    sender, receiver = pair
    assigner = SlotAssigner()
    assigner.update([person(i, i * 120.0) for i in range(1, 5)], now=0.1)
    captured = time.perf_counter_ns()
    sender.publish(frame_id=7, capture_ns=captured, complete_ns=captured,
                   dropped_total=2, slots=assigner.visible())
    packets = [receive(receiver, codec) for _ in range(5)]

    assert [packet.message_seq for packet in packets] == [1, 2, 3, 4, 5]
    assert len({packet.sender_session_id for packet in packets}) == 1
    assert len(packets[0].sender_session_id) == len(packets[0].run_id) == 16
    assert [packet.WhichOneof("body") for packet in packets] == ["skeleton_frame"] * 4 + ["frame_status"]
    for i, packet in enumerate(packets[:4], start=1):
        assert (packet.major, packet.minor) == (0, 3)
        pose = packet.skeleton_frame
        assert (pose.frame_id, pose.person_id) == (7, i)
        assert pose.capture.value_us == captured // 1000
        assert pose.capture.clock_id == pose.processing_clock_id == packet.clock_id
        assert not pose.capture.timing_valid and pose.capture.kind == codec.TIME_UNKNOWN
        assert [joint.coco_joint_index for joint in pose.joints] == list(range(17))
        assert all(0 <= joint.x_normalized <= 1 and 0 <= joint.y_normalized <= 1 for joint in pose.joints)
    status = packets[-1].frame_status
    assert status.frame_id == 7 and status.camera_ready
    assert list(status.person_ids) == [1, 2, 3, 4]
    assert status.frames_dropped_total == 2

    sender.close()
    stopped = receive(receiver, codec)
    assert stopped.message_seq == 6 and stopped.sender_session_id == packets[0].sender_session_id
    assert stopped.frame_status.frame_id == 8
    assert not stopped.frame_status.camera_ready and not stopped.frame_status.person_ids


def test_empty_frame_and_stale_pose_are_distinct(codec, pair):
    sender, receiver = pair
    captured = time.perf_counter_ns()
    sender.publish(frame_id=1, capture_ns=captured, complete_ns=captured, dropped_total=0, slots=[])
    empty = receive(receiver, codec).frame_status
    assert empty.camera_ready and not empty.person_ids and empty.frames_dropped_total == 0

    assigner = SlotAssigner()
    assigner.update([person(1, 100.0)], now=0.2)
    sender.publish(frame_id=2, capture_ns=captured - 100_000_000, complete_ns=captured,
                   dropped_total=0, slots=assigner.visible())
    stale = receive(receiver, codec)
    assert stale.WhichOneof("body") == "frame_status"
    assert not stale.frame_status.camera_ready and not stale.frame_status.person_ids
    assert stale.frame_status.frames_dropped_total == 1
    assert sender.report()["pose_packets_sent"] == 0


def test_a_failed_pose_send_remains_an_expected_person(codec, pair, monkeypatch):
    sender, receiver = pair
    assigner = SlotAssigner()
    assigner.update([person(1, 100.0), person(2, 300.0)], now=0.1)
    original_socket = sender._sock

    class BusyOnce:
        def sendto(self, data, address):
            envelope = codec.Envelope.FromString(data)
            if envelope.WhichOneof("body") == "skeleton_frame" and envelope.skeleton_frame.person_id == 1:
                raise BlockingIOError
            return original_socket.sendto(data, address)

        def close(self):
            original_socket.close()

    monkeypatch.setattr(sender, "_sock", BusyOnce())
    captured = time.perf_counter_ns()
    sender.publish(frame_id=1, capture_ns=captured, complete_ns=captured, dropped_total=0,
                   slots=assigner.visible())
    received, status = receive(receiver, codec), receive(receiver, codec)
    assert received.skeleton_frame.person_id == 2
    assert list(status.frame_status.person_ids) == [1, 2]
    assert status.frame_status.frames_dropped_total == 1
    assert sender.report()["send_errors"] == 1
