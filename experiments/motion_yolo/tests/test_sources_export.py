import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
from helpers import person

from motion_yolo.export import PoseExporter
from motion_yolo.slots import SlotAssigner
from motion_yolo.sources import QuadSource, StillSource, open_source

# experiments/motion_yolo/tests/ -> repository root holding tracking_adapter/
ADAPTER_REPO = Path(__file__).resolve().parents[3]


def write_video(path, frames=12, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, size)
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), i * 10, np.uint8))
    writer.release()


@pytest.mark.parametrize("layout,shape", [("1x4", (96, 512)), ("2x2", (192, 256))])
def test_quad_source_tiles_four_lanes(tmp_path, layout, shape):
    video = tmp_path / "one.avi"
    write_video(video)
    source = QuadSource(video, layout=layout, tile_height=96)
    try:
        image = source.read()
        assert image.shape[:2] == shape
        assert source.info.expected_people == 4 and len(source.info.lanes) == 4
        for _ in range(30):            # loops past the clip end without failing
            assert source.read() is not None
    finally:
        source.close()


def test_photo_lanes_keep_each_person_inside_its_lane(tmp_path):
    from motion_yolo.sources import PhotoLanesSource

    image_path = tmp_path / "people.png"
    cv2.imwrite(str(image_path), np.zeros((300, 400, 3), np.uint8))
    boxes = ((10, 10, 60, 200, False), (100, 10, 150, 200, False), (200, 10, 250, 200, True),
             (300, 10, 350, 200, False))
    source = PhotoLanesSource.from_boxes(image_path, people=boxes, width=800, height=360)
    assert source.info.expected_people == 4 and len(source.info.lanes) == 4
    for _ in range(200):
        frame = source.read()
        for lane in source.info.lanes:
            dark = (frame[:, lane.x0:lane.x1] == 0).all(axis=2)
            assert dark.any()                      # the sprite is in its lane
        background = (frame == 96).all(axis=2)
        for lane in source.info.lanes[1:]:
            assert background[:, lane.x0].any()    # lanes are separated by background


def test_still_source_keeps_image_inside_canvas(tmp_path):
    image_path = tmp_path / "still.png"
    cv2.imwrite(str(image_path), np.full((100, 60, 3), 255, np.uint8))
    source = StillSource(image_path, width=320, height=180, expected_people=2, period_frames=16)
    whites = {int((source.read() == 255).all(axis=2).sum()) for _ in range(16)}
    assert len(whites) == 1          # the whole photo is visible in every frame


def test_open_video_spec(tmp_path):
    video = tmp_path / "clip.avi"
    write_video(video, frames=3)
    source = open_source(str(video), loop=False, expect=1)
    frames = 0
    while source.read() is not None:
        frames += 1
    assert frames == 3 and source.info.expected_people == 1


def test_export_replays_through_camera_tracking_adapter(tmp_path):
    if not (ADAPTER_REPO / "tracking_adapter").is_dir():
        pytest.skip("tracking_adapter not found at the repository root")
    assigner = SlotAssigner()
    exporter = PoseExporter(tmp_path, width=640, height=480, model_id="test", source_name="unit", origin_ns=0)
    for i in range(1, 6):
        assigner.update([person(1, 100.0 + i), person(2, 300.0)], now=i * 0.033)
        base = i * 33_000_000
        exporter.write(frame_id=i, capture_ns=base, arrival_ns=base + 2_000_000, complete_ns=base + 20_000_000,
                       dropped_total=0, slots=assigner.visible())
    exporter.close()
    sys.path.insert(0, str(ADAPTER_REPO))
    try:
        from tracking_adapter.__main__ import main as replay
    finally:
        sys.path.remove(str(ADAPTER_REPO))
    assert replay([str(tmp_path / "poses.jsonl"), "--manifest", str(tmp_path / "manifest.json")]) == 0
    record = json.loads((tmp_path / "poses.jsonl").read_text().splitlines()[0])
    assert [p["person_id"] for p in record["people"]] == [1, 2]


def test_export_pins_the_adapter_contract():
    if not (ADAPTER_REPO / "tracking_adapter").is_dir():
        pytest.skip("tracking_adapter not found at the repository root")
    from motion_yolo import export

    sys.path.insert(0, str(ADAPTER_REPO))
    try:
        from tracking_adapter import adapter
    finally:
        sys.path.remove(str(ADAPTER_REPO))
    assert (export.PROFILE_ID, export.SCHEMA_SHA256, export.PROFILE_SHA256) == (
        adapter.PROFILE_ID, adapter.SCHEMA_SHA256, adapter.PROFILE_SHA256)
