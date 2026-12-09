"""Display and recording on their own thread.

Drawing inside the inference loop cost ~19 ms per frame (resize, overlay,
``imshow`` and MP4 encoding) and cut a 60 fps pipeline to 33 fps: the same
coupling that slowed the Kinect viewer, whose capture and GDI drawing shared one
UI timer. Here the renderer takes only the newest result and drops older ones,
so a slow window or encoder can never slow tracking down.

The thread owns the OpenCV window: create, show and pump it only from here.
"""

from __future__ import annotations

import copy
import threading
import time
from pathlib import Path

import cv2

from .overlay import render


def fit_to_screen(width: int, height: int, fraction: float = 0.9) -> tuple[int, int]:
    """Largest window size with the view's aspect ratio inside ``fraction`` of the screen."""
    try:
        import ctypes

        screen_w = ctypes.windll.user32.GetSystemMetrics(0)
        screen_h = ctypes.windll.user32.GetSystemMetrics(1)
    except Exception:   # not Windows
        screen_w, screen_h = 1920, 1080
    scale = min(screen_w * fraction / width, screen_h * fraction / height)
    return max(320, int(width * scale)), max(180, int(height * scale))


class LatestItem:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._item = None
        self.replaced = 0

    def put(self, item) -> None:
        with self._cond:
            if self._item is not None:
                self.replaced += 1
            self._item = item
            self._cond.notify()

    def take(self, timeout: float):
        with self._cond:
            if self._item is None:
                self._cond.wait(timeout)
            item, self._item = self._item, None
            return item


class RenderWorker(threading.Thread):
    def __init__(self, *, window: str | None, video_path: Path | None, video_fps: float, lanes, max_width: int):
        super().__init__(name="render", daemon=True)
        self.window = window
        self.video_path = video_path
        self.video_fps = video_fps
        self.lanes = lanes
        self.max_width = max_width
        self.inbox = LatestItem()
        self.quit_requested = threading.Event()
        self.render_ms: list[float] = []
        self.rendered = 0
        self.error: BaseException | None = None
        self._stop_event = threading.Event()

    def submit(self, image, slots, hud: list[str]) -> None:
        # Shallow slot copies: the assigner mutates its slots on the next frame.
        self.inbox.put((image, [copy.copy(s) for s in slots], hud))

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        writer = None
        try:
            if self.window:
                cv2.namedWindow(self.window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                self._sized = False
            while not self._stop_event.is_set():
                item = self.inbox.take(0.02)
                if item is None:
                    if self.window:
                        self._pump()
                    continue
                start = time.perf_counter_ns()
                image, slots, hud = item
                view = render(image, slots, self.lanes, hud, max_width=self.max_width)
                if self.video_path is not None:
                    if writer is None:
                        writer = cv2.VideoWriter(str(self.video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 self.video_fps, (view.shape[1], view.shape[0]))
                    writer.write(view)
                if self.window:
                    if not self._sized:
                        cv2.resizeWindow(self.window, *fit_to_screen(view.shape[1], view.shape[0]))
                        self._sized = True
                    cv2.imshow(self.window, view)
                    self._pump()
                self.render_ms.append((time.perf_counter_ns() - start) / 1e6)
                self.rendered += 1
        except BaseException as error:
            self.error = error
            self.quit_requested.set()
        finally:
            if writer is not None:
                writer.release()
            if self.window:
                cv2.destroyWindow(self.window)
                cv2.waitKey(1)

    def _pump(self) -> None:
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
            self.quit_requested.set()
