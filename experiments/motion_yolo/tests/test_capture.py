import threading
import time

import numpy as np

from motion_yolo.capture import Frame, LatestFrameSlot, SourceReader
from motion_yolo.sources import Source, SourceInfo


class CountingSource(Source):
    def __init__(self, frames, fps=500.0):
        self.left = frames
        self.info = SourceInfo("count", "test", 4, 4, fps)

    def read(self):
        if self.left <= 0:
            return None
        self.left -= 1
        return np.zeros((4, 4, 3), np.uint8)


def frame(i):
    return Frame(i, np.zeros((1, 1, 3), np.uint8), time.perf_counter_ns())


def test_newer_frame_replaces_waiting_frame_and_is_counted():
    slot = LatestFrameSlot()
    slot.put(frame(1))
    slot.put(frame(2))
    taken = slot.take(timeout=0.1)
    assert taken.frame_id == 2 and slot.replaced == 1
    assert taken.arrival_ns >= taken.capture_ns
    assert slot.take(timeout=0.01) is None


def test_blocking_put_waits_for_consumer():
    slot = LatestFrameSlot()
    slot.put(frame(1))
    done = threading.Event()
    threading.Thread(target=lambda: (slot.put(frame(2), block=True), done.set()), daemon=True).start()
    assert not done.wait(0.1)
    assert slot.take(timeout=0.1).frame_id == 1
    assert done.wait(1.0)
    assert slot.take(timeout=0.1).frame_id == 2 and slot.replaced == 0


def test_closed_slot_still_hands_out_last_frame():
    slot = LatestFrameSlot()
    slot.put(frame(5))
    slot.close()
    assert slot.take(timeout=0.1).frame_id == 5
    assert slot.take(timeout=0.1) is None


def test_unpaced_reader_delivers_every_frame():
    slot = LatestFrameSlot()
    reader = SourceReader(CountingSource(50), slot, paced=False)
    reader.start()
    seen = []
    while (f := slot.take(timeout=1.0)) is not None:
        seen.append(f.frame_id)
    reader.join(1.0)
    assert seen == list(range(1, 51)) and slot.replaced == 0


def test_paced_reader_skips_when_consumer_is_slow():
    slot = LatestFrameSlot()
    reader = SourceReader(CountingSource(40, fps=400.0), slot, paced=True)
    reader.start()
    taken = 0
    while slot.take(timeout=1.0) is not None:
        taken += 1
        time.sleep(0.01)   # consumer at ~100 fps against a 400 fps source
    reader.join(1.0)
    assert reader.produced == 40
    assert slot.replaced > 0 and taken + slot.replaced == 40
