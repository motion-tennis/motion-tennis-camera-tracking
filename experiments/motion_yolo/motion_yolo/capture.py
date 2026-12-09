"""Continuous capture thread with a single latest-frame slot.

This mirrors the camera-node contract: capture never waits for inference, only
one frame waits, and a newer frame replaces an older waiting one. Replacements
are counted as skipped frames instead of growing a backlog. The Kinect viewer
in ``testenv`` did capture, conversion and drawing on one UI timer, so any slow
step stalled everything; here the stages are separate and individually timed.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time

import numpy as np

from .sources import Source


@dataclass
class Frame:
    frame_id: int          # 1-based, continuous across loops
    image: np.ndarray
    capture_ns: int        # perf_counter_ns when the frame became available
    arrival_ns: int = 0    # perf_counter_ns when the pipeline took it
    truth: object = None   # sources.FrameTruth for synthetic sources, else None


class LatestFrameSlot:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._closed = False
        self.replaced = 0

    def put(self, frame: Frame, block: bool = False) -> bool:
        """Offer a frame. With ``block`` wait until the slot is free (no drops)."""
        with self._cond:
            while block and self._frame is not None and not self._closed:
                self._cond.wait(0.05)
            if self._closed:
                return False
            if self._frame is not None:
                self.replaced += 1
            self._frame = frame
            self._cond.notify_all()
            return True

    def take(self, timeout: float | None = None) -> Frame | None:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._frame is None and not self._closed:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(remaining if remaining is not None else 0.1)
            frame, self._frame = self._frame, None
            self._cond.notify_all()
            if frame is not None:
                frame.arrival_ns = time.perf_counter_ns()
            return frame

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def closed(self) -> bool:
        return self._closed


class SourceReader(threading.Thread):
    """Read a source into a ``LatestFrameSlot``.

    ``paced=True`` emulates a camera: frames are released on the source's frame
    clock whether or not inference keeps up, so slow inference shows up as
    skipped frames and latency. ``paced=False`` is a throughput benchmark: every
    frame is processed and nothing is skipped.
    """

    def __init__(self, source: Source, slot: LatestFrameSlot, paced: bool = True,
                 max_frames: int | None = None) -> None:
        super().__init__(name="source-reader", daemon=True)
        self.source = source
        self.slot = slot
        self.paced = paced
        self.max_frames = max_frames
        self.produced = 0
        self.late = 0          # paced frames the decoder could not deliver on time
        self.exhausted = False
        self.error: BaseException | None = None
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        try:
            period_ns = int(1e9 / self.source.info.fps)
            start_ns = time.perf_counter_ns()
            while not self._stop_event.is_set() and not self.slot.closed:
                if self.max_frames is not None and self.produced >= self.max_frames:
                    break
                image = self.source.read()
                if image is None:
                    break
                if self.paced:
                    due_ns = start_ns + self.produced * period_ns
                    wait_ns = due_ns - time.perf_counter_ns()
                    if wait_ns > 0:
                        time.sleep(wait_ns / 1e9)
                    elif wait_ns < -period_ns // 2:
                        self.late += 1
                self.produced += 1
                frame = Frame(self.produced, image, time.perf_counter_ns(),
                              truth=getattr(self.source, "truth", None))
                if not self.slot.put(frame, block=not self.paced):
                    break
            self.exhausted = True
        except BaseException as error:  # surfaced by the pipeline
            self.error = error
        finally:
            self.slot.close()
