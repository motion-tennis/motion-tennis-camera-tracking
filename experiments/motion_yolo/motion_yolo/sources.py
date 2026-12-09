"""Frame sources: recorded video, a four-lane mosaic, an animated still and a webcam.

Every source returns BGR ``numpy`` images from ``read()`` and ``None`` once it is
exhausted. Sources do not pace themselves; ``capture.SourceReader`` does that so
the same pacing rules apply to every input.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Lane:
    """A ground-truth region that is expected to contain exactly one person."""

    number: int
    x0: int
    y0: int
    x1: int
    y1: int

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1


@dataclass
class SourceInfo:
    name: str
    kind: str
    width: int
    height: int
    fps: float
    expected_people: int | None = None
    lanes: list[Lane] = field(default_factory=list)
    notes: str = ""


@dataclass
class ActorState:
    """Where one synthetic person is in a frame: exact, because the source drew it."""

    actor: int            # 1-based actor number (fixed per photo crop)
    x0: int               # sprite top-left in frame pixels
    y0: int
    sx: float             # sprite pixels per crop pixel
    sy: float
    crop_w: int
    crop_h: int
    visible: float        # fraction of the actor's body pixels not covered by actors in front

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x0 + round(self.crop_w * self.sx), self.y0 + round(self.crop_h * self.sy))


@dataclass
class FrameTruth:
    actors: list[ActorState]
    id_map: np.ndarray    # uint8 per pixel: visible actor number, 0 = background


@dataclass
class Degrade:
    """Harder-input options applied after composition (ground truth is unaffected)."""

    blur: int = 0         # horizontal motion-blur length in pixels (0 = off)
    jpeg: int = 0         # JPEG quality 1..100 (0 = off)
    dim: float = 1.0      # brightness factor (<1 darker)

    @property
    def active(self) -> bool:
        return self.blur > 1 or 0 < self.jpeg < 100 or self.dim != 1.0

    def describe(self) -> str:
        parts = [f"blur{self.blur}" if self.blur > 1 else "", f"jpeg{self.jpeg}" if 0 < self.jpeg < 100 else "",
                 f"dim{self.dim:g}" if self.dim != 1.0 else ""]
        return "+".join(p for p in parts if p) or "clean"

    def apply(self, frame: np.ndarray) -> np.ndarray:
        if self.dim != 1.0:
            frame = cv2.convertScaleAbs(frame, alpha=self.dim)
        if self.blur > 1:
            frame = cv2.blur(frame, (self.blur, 1))   # box filter: horizontal motion blur, cheap
        if 0 < self.jpeg < 100:
            ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg])
            if ok:
                frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return frame


class Source:
    info: SourceInfo

    def read(self) -> np.ndarray | None:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        pass


def _open_video(path: str | Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    return capture


def _video_fps(capture: cv2.VideoCapture, fallback: float = 30.0) -> float:
    fps = capture.get(cv2.CAP_PROP_FPS)
    return fps if fps and math.isfinite(fps) and 1.0 <= fps <= 480.0 else fallback


class VideoSource(Source):
    """A recorded video, optionally looped. Loop restarts are counted."""

    def __init__(self, path: str | Path, loop: bool = True, fps: float | None = None,
                 expected_people: int | None = None):
        self.path = Path(path)
        self.loop = loop
        self.loops = 0
        self._capture = _open_video(self.path)
        width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.info = SourceInfo(self.path.name, "video", width, height,
                               fps or _video_fps(self._capture), expected_people)

    def read(self) -> np.ndarray | None:
        ok, image = self._capture.read()
        if ok:
            return image
        if not self.loop:
            return None
        self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, image = self._capture.read()
        if not ok:
            return None
        self.loops += 1
        return image

    def close(self) -> None:
        self._capture.release()


class QuadSource(Source):
    """Tile one single-person clip four times with different time offsets.

    Each tile is a ground-truth lane that should hold exactly one person, so the
    run can count missed people, extra detections and identity switches per lane
    without any manual labeling. Tiles 2 and 4 are mirrored so the four bodies do
    not move identically.
    """

    LAYOUTS = {"2x2": (2, 2), "1x4": (1, 4)}

    def __init__(self, path: str | Path, layout: str = "1x4", tile_height: int = 540,
                 fps: float | None = None):
        if layout not in self.LAYOUTS:
            raise ValueError(f"Unknown quad layout {layout!r}; use one of {sorted(self.LAYOUTS)}")
        self.path = Path(path)
        rows, cols = self.LAYOUTS[layout]
        self._captures = [_open_video(self.path) for _ in range(4)]
        first = self._captures[0]
        total = int(first.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        src_w = int(first.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(first.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if src_w <= 0 or src_h <= 0:
            raise ValueError(f"Video has no readable size: {path}")
        self._tile_h = int(tile_height)
        self._tile_w = max(2, int(round(src_w * self._tile_h / src_h)) // 2 * 2)
        for index, capture in enumerate(self._captures[1:], start=1):
            if total > 4:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index * total // 4)
        lanes = []
        for index in range(4):
            r, c = divmod(index, cols)
            x0, y0 = c * self._tile_w, r * self._tile_h
            lanes.append(Lane(index + 1, x0, y0, x0 + self._tile_w, y0 + self._tile_h))
        self._layout = (rows, cols)
        self.info = SourceInfo(f"quad[{layout}]:{self.path.name}", "quad", cols * self._tile_w,
                               rows * self._tile_h, fps or _video_fps(first), 4, lanes,
                               "Ground truth assumes the source clip shows exactly one person.")

    def _tile(self, index: int) -> np.ndarray | None:
        capture = self._captures[index]
        ok, image = capture.read()
        if not ok:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, image = capture.read()
            if not ok:
                return None
        image = cv2.resize(image, (self._tile_w, self._tile_h), interpolation=cv2.INTER_AREA)
        return cv2.flip(image, 1) if index % 2 else image

    def read(self) -> np.ndarray | None:
        tiles = [self._tile(index) for index in range(4)]
        if any(tile is None for tile in tiles):
            return None
        rows, cols = self._layout
        return np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])

    def close(self) -> None:
        for capture in self._captures:
            capture.release()


class StillSource(Source):
    """Animate one photo on a larger canvas so trackers see continuous motion.

    The photo is scaled to fit the canvas and drifts on a smooth Lissajous path
    while always staying fully visible, so the person count never changes.
    """

    def __init__(self, path: str | Path, width: int = 1920, height: int = 1080, fps: float = 60.0,
                 expected_people: int | None = None, period_frames: int = 240):
        self.path = Path(path)
        image = cv2.imread(str(self.path))
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        scale = min(width * 0.8 / image.shape[1], height * 0.9 / image.shape[0])
        self._image = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)),
                                 interpolation=cv2.INTER_AREA)
        self._canvas = np.full((height, width, 3), 32, np.uint8)
        self._period = max(2, period_frames)
        self._index = 0
        self.info = SourceInfo(f"still:{self.path.name}", "still", width, height, fps, expected_people,
                               notes="Animated still image: tests throughput and identity under motion, not pose dynamics.")

    def read(self) -> np.ndarray | None:
        h, w = self._image.shape[:2]
        free_x = self.info.width - w
        free_y = self.info.height - h
        phase = 2 * math.pi * self._index / self._period
        x = int(free_x * (0.5 + 0.5 * math.sin(phase)))
        y = int(free_y * (0.5 + 0.5 * math.sin(2 * phase + 0.7)))
        self._index += 1
        frame = self._canvas.copy()
        frame[y:y + h, x:x + w] = self._image
        return frame


class WebcamSource(Source):
    """A live camera through Media Foundation, for later comparison runs."""

    def __init__(self, index: int = 0, width: int = 1920, height: int = 1080, fps: float = 60.0,
                 expected_people: int | None = None):
        self._capture = cv2.VideoCapture(index, cv2.CAP_MSMF)
        if not self._capture.isOpened():
            raise ValueError(f"Cannot open webcam {index}")
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._capture.set(cv2.CAP_PROP_FPS, fps)
        actual_w = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.info = SourceInfo(f"webcam:{index}", "webcam", actual_w, actual_h,
                               _video_fps(self._capture, fps), expected_people,
                               notes="Live device; capture time is host read time, not exposure time.")

    def read(self) -> np.ndarray | None:
        ok, image = self._capture.read()
        return image if ok else None

    def close(self) -> None:
        self._capture.release()


class PhotoLanesSource(Source):
    """Four people cut from photos, moving in lanes or crossing each other.

    ``motion="lanes"``: one person per lane, never overlapping.
    ``motion="cross"``: everyone walks across the full width and changes depth
    (nearer = larger and drawn in front), so people pass in front of each other
    and get partly or fully occluded.

    Every frame carries exact ground truth in ``self.truth``: each actor's
    placement and a per-pixel map of which actor is visible where. Motion and
    occlusion are synthetic; the poses are the still poses of the photos.
    """

    # Full-body person boxes in Ultralytics ``bus.jpg`` (810x1080), measured with
    # yolo11s-pose and trimmed so no neighbor fragments remain (each crop alone: exactly
    # one person, confidence >= 0.93). The fourth lane reuses the first person mirrored.
    BUS_PEOPLE = ((72, 399, 226, 905, False), (245, 405, 347, 862, False),
                  (669, 388, 810, 882, False), (72, 399, 226, 905, True))
    MOTIONS = ("lanes", "cross")

    def __init__(self, crops: list[np.ndarray], name: str, masks: list[np.ndarray] | None = None,
                 motion: str = "lanes", player_height: float | None = None, degrade: Degrade | None = None,
                 width: int = 1920, height: int = 1080, fps: float = 60.0, period_frames: int | None = None,
                 notes: str = ""):
        if not crops:
            raise ValueError("PhotoLanesSource needs at least one person crop")
        if motion not in self.MOTIONS:
            raise ValueError(f"motion must be one of {self.MOTIONS}")
        self.motion = motion
        self.degrade = degrade or Degrade()
        n = len(crops)
        self._lane_w = width // n
        fraction = player_height or (0.85 if motion == "lanes" else 0.70)
        self._crops = crops
        self._masks = [m > 0 for m in masks] if masks else [np.ones(c.shape[:2], bool) for c in crops]
        self._base = []
        for crop in crops:
            scale = height * fraction / crop.shape[0]
            if motion == "lanes":   # as large as possible, but never wider than the lane
                scale = min(scale, self._lane_w * 0.88 / crop.shape[1])
            self._base.append(scale)
        background = (96, 96, 96) if motion == "lanes" else (70, 125, 80)
        self._canvas = np.full((height, width, 3), background, np.uint8)
        self._period = max(2, period_frames or (180 if motion == "lanes" else 480))
        self._index = 0
        self.truth: FrameTruth | None = None
        lanes = ([Lane(i + 1, i * self._lane_w, 0, (i + 1) * self._lane_w, height) for i in range(n)]
                 if motion == "lanes" else [])
        suffix = "" if motion == "lanes" else "-cross"
        suffix += "" if not self.degrade.active else f"-{self.degrade.describe()}"
        # Crossing legitimately hides people, so a fixed per-frame count is not expected.
        self.info = SourceInfo(name + suffix, f"photo-{motion}", width, height, fps,
                               n if motion == "lanes" else None, lanes,
                               notes or "Synthetic motion of photo crops with exact ground truth.")

    @classmethod
    def from_boxes(cls, path: str | Path, people=BUS_PEOPLE, **kwargs) -> "PhotoLanesSource":
        path = Path(path)
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        crops = []
        for x0, y0, x1, y1, mirror in people:
            crop = image[max(0, y0 - 8):y1 + 8, max(0, x0):x1]
            crops.append(cv2.flip(crop, 1) if mirror else crop)
        return cls(crops, f"demo-lanes:{path.name}", **kwargs)

    def _placements(self, t: float) -> list[tuple[int, int, int, int, int, float]]:
        """(actor index, x0, y0, w, h, depth) per actor; drawn in ascending depth."""
        W, H = self.info.width, self.info.height
        out = []
        for i, crop in enumerate(self._crops):
            ch, cw = crop.shape[:2]
            if self.motion == "lanes":
                phase = 1.7 * (i + 1)
                zoom = 1.0 + 0.08 * math.sin(0.5 * t + phase)
                h = min(int(ch * self._base[i] * zoom), H - 4)
                w = min(int(cw * self._base[i] * zoom), self._lane_w - 4)
                x = i * self._lane_w + int((self._lane_w - w) * (0.5 + 0.45 * math.sin(t + phase)))
                y = int((H - h) * (0.5 + 0.4 * math.sin(2 * t + phase)))
                out.append((i, x, y, w, h, 0.0))
                continue
            # Crossing: shared frequency, quarter-period phase offsets, so every pair
            # passes each other; depth runs at twice the rate so the order keeps changing.
            phase = i * math.pi / 2
            depth = math.sin(2 * t + 1.1 * i)
            zoom = 1.0 + 0.14 * depth
            h = min(int(ch * self._base[i] * zoom), H - 4)
            w = min(int(cw * self._base[i] * zoom), W - 4)
            amplitude = (W - w) / 2 * (0.95 if i % 2 == 0 else 0.7)
            x = int((W - w) / 2 + amplitude * math.sin(t + phase))
            bottom = int(H * (0.95 + 0.035 * depth))
            y = max(0, min(H - h, bottom - h))
            out.append((i, x, y, w, h, depth))
        return sorted(out, key=lambda p: p[5])

    def read(self) -> np.ndarray | None:
        frame = self._canvas.copy()
        id_map = np.zeros(frame.shape[:2], np.uint8)
        t = 2 * math.pi * self._index / self._period
        self._index += 1
        states = []
        for i, x, y, w, h, _ in self._placements(t):
            sprite = cv2.resize(self._crops[i], (w, h), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(self._masks[i].view(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            region = frame[y:y + h, x:x + w]
            region[mask] = sprite[mask]
            id_map[y:y + h, x:x + w][mask] = i + 1
            ch, cw = self._crops[i].shape[:2]
            states.append((i, x, y, w / cw, h / ch, cw, ch, mask))
        actors = []
        for i, x, y, sx, sy, cw, ch, mask in states:
            area = int(mask.sum())
            h, w = mask.shape
            seen = int(np.count_nonzero(id_map[y:y + h, x:x + w][mask] == i + 1))
            actors.append(ActorState(i + 1, x, y, sx, sy, cw, ch, seen / area if area else 0.0))
        actors.sort(key=lambda a: a.actor)
        self.truth = FrameTruth(actors, id_map)
        return self.degrade.apply(frame) if self.degrade.active else frame


def default_demo_image() -> Path:
    """The street photo that ships inside the Ultralytics package (no download)."""
    from ultralytics.utils import ASSETS

    return Path(ASSETS) / "bus.jpg"


def open_source(spec: str, *, fps: float | None = None, loop: bool = True, expect: int | None = None,
                quad_layout: str = "1x4", tile_height: int = 540, motion: str = "lanes",
                player_height: float | None = None, degrade: Degrade | None = None) -> Source:
    """Build a source from a short spec.

    ``demo``                 four people from Ultralytics ``bus.jpg`` in four moving lanes (no download)
    ``tennis``               four tennis players from ``media/tennis`` (scripts/fetch_tennis_photos.py)
    ``photos:<dir>``         four full-body people picked automatically from a folder of photos

    ``demo``/``tennis``/``photos:`` accept ``motion="cross"`` (people cross and occlude each
    other), ``player_height`` (fraction of the frame; smaller = farther away) and ``degrade``.
    ``still:<image>``        animated still image (use ``--expect``)
    ``quad:<video>``         one single-person clip tiled into four ground-truth lanes
    ``webcam:<index>``       live camera
    ``<video path>``         recorded video (use ``--expect``)
    """
    photo_options = dict(fps=fps or 60.0, motion=motion, player_height=player_height, degrade=degrade)
    if spec == "demo":
        return PhotoLanesSource.from_boxes(default_demo_image(), **photo_options)
    if spec == "tennis" or spec.startswith("photos:"):
        from .photos import photo_lanes   # needs Ultralytics for automatic person selection

        folder = Path(__file__).resolve().parent.parent / "media" / "tennis" if spec == "tennis" else Path(spec[7:])
        return photo_lanes(folder, **photo_options)
    if spec.startswith("still:"):
        return StillSource(spec[6:], fps=fps or 60.0, expected_people=expect)
    if spec.startswith("quad:"):
        return QuadSource(spec[5:], layout=quad_layout, tile_height=tile_height, fps=fps)
    if spec.startswith("webcam:"):
        return WebcamSource(int(spec[7:] or 0), fps=fps or 60.0, expected_people=expect)
    return VideoSource(spec, loop=loop, fps=fps, expected_people=expect)
