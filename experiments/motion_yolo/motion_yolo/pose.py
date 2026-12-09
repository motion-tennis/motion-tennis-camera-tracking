"""YOLO pose estimation with temporal tracking (Ultralytics ByteTrack/BoT-SORT)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time

import numpy as np

# COCO-17 keypoint order, identical to the camera-tracking contract.
COCO17 = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
COCO17_EDGES = (
    (5, 7), (7, 9), (6, 8), (8, 10),          # arms
    (5, 6), (5, 11), (6, 12), (11, 12),       # torso
    (11, 13), (13, 15), (12, 14), (14, 16),   # legs
    (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),  # head
)


@dataclass
class Person:
    track_id: int | None
    box: tuple[float, float, float, float]   # x0, y0, x1, y1 in source pixels
    score: float
    keypoints: np.ndarray                    # (17, 2) source pixels
    keypoint_scores: np.ndarray              # (17,)

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2, (y0 + y1) / 2


@dataclass
class PoseTiming:
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    call_ms: float = 0.0   # wall time of the whole call, including tracking and GPU->CPU copies

    @property
    def tracking_ms(self) -> float:
        """Wall time not covered by the model stages: tracker update and overhead."""
        return max(0.0, self.call_ms - self.preprocess_ms - self.inference_ms - self.postprocess_ms)


@dataclass
class PoseConfig:
    model: str = "yolo26x-pose.pt"
    imgsz: int = 640
    device: str | None = None      # None = Ultralytics default (first CUDA GPU if available)
    half: bool = True
    conf: float = 0.35
    tracker: str = "bytetrack.yaml"
    max_det: int = 10
    trt: bool = False              # use (and if needed build) a TensorRT engine for a .pt model
    extra: dict = field(default_factory=dict)


def _disable_ultralytics_telemetry() -> None:
    """Keep inference local: no anonymous usage events for this process."""
    try:
        from ultralytics.utils import SETTINGS
        from ultralytics.utils import events

        # dict.__setitem__ skips SettingsManager persistence: the user's global
        # settings.json stays untouched, only this process opts out.
        dict.__setitem__(SETTINGS, "sync", False)
        events.events.enabled = False
    except Exception:
        pass


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def resolve_model(name: str) -> str:
    """Keep bare weight names (``yolo11s-pose.pt``) in the project's ``models/`` folder.

    Ultralytics downloads a missing official weight file to the path it is given,
    so this also decides where a first-run download lands.
    """
    path = Path(name)
    if path.parent != Path(".") or path.exists() or path.suffix not in (".pt", ".engine", ".onnx"):
        return name
    MODELS_DIR.mkdir(exist_ok=True)
    return str(MODELS_DIR / path.name)


def engine_path(weights: str, imgsz: int, half: bool = True) -> Path:
    """Where the TensorRT engine for ``weights`` at ``imgsz`` lives: ``models/<stem>-<imgsz>-fp16.engine``."""
    path = Path(resolve_model(weights))
    return path.with_name(f"{path.stem}-{imgsz}-{'fp16' if half else 'fp32'}.engine")


def build_engine(weights: str, imgsz: int, half: bool = True, workspace: float = 4.0) -> Path:
    """Export ``weights`` to a TensorRT engine (needs ``uv sync --extra tensorrt``; ~1-2 min).

    An engine is tied to this GPU, TensorRT version and input size.
    """
    from ultralytics import YOLO

    _disable_ultralytics_telemetry()
    target = engine_path(weights, imgsz, half)
    model = YOLO(resolve_model(weights), task="pose")
    # simplify=False: TensorRT optimizes the graph itself, and ONNX simplification
    # would pull in onnxruntime-gpu (~230 MB) only for this step.
    built = Path(model.export(format="engine", imgsz=imgsz, quantize=16 if half else 32, batch=1,
                              dynamic=False, simplify=False, workspace=workspace, device=0, verbose=False))
    built.replace(target)
    built.with_suffix(".onnx").unlink(missing_ok=True)   # intermediate file
    return target


TRACKERS_DIR = Path(__file__).resolve().parent.parent / "trackers"


def resolve_tracker(name: str) -> str:
    """Project variants in ``trackers/`` by bare name, else Ultralytics built-ins or a path."""
    if Path(name).exists():
        return name
    local = TRACKERS_DIR / (name if name.endswith(".yaml") else name + ".yaml")
    if local.exists():
        return str(local)
    return name if name.endswith(".yaml") else name + ".yaml"


class PoseTracker:
    def __init__(self, config: PoseConfig) -> None:
        from ultralytics import YOLO

        _disable_ultralytics_telemetry()
        self.config = config
        self.tracker_path = resolve_tracker(config.tracker)
        model = resolve_model(config.model)
        if config.trt and Path(model).suffix == ".pt":
            engine = engine_path(config.model, config.imgsz, config.half)
            if not engine.exists():
                print(f"[pose] building TensorRT engine {engine.name} (one-off, about 1-2 minutes) ...", flush=True)
                build_engine(config.model, config.imgsz, config.half)
            model = str(engine)
        self.model_path = model
        self.model = YOLO(model, task="pose")
        self.device_name = "unknown"

    def _kwargs(self) -> dict:
        c = self.config
        # Ultralytics 8.4 replaced ``half`` with ``quantize`` (16 = FP16, 32 = FP32).
        kwargs = dict(imgsz=c.imgsz, conf=c.conf, quantize=16 if c.half else 32, classes=[0],
                      max_det=c.max_det, verbose=False)
        if c.device is not None:
            kwargs["device"] = c.device
        kwargs.update(c.extra)
        return kwargs

    def warmup(self, image: np.ndarray, iterations: int = 10) -> None:
        """Set up the tracking predictor and GPU kernels, then start from a clean tracker.

        Warming up through ``predict()`` is not enough: the first ``track()`` call
        still builds the tracker predictor, which stalled the first timed frame by
        about 3 s and showed up as ~175 skipped frames at 60 fps.
        """
        for _ in range(iterations):
            self.model.track(image, persist=True, tracker=self.tracker_path, **self._kwargs())
        for tracker in getattr(self.model.predictor, "trackers", []):
            tracker.reset()
        self.device_name = self._describe_device()
        # A TensorRT engine has a fixed input size; Ultralytics silently uses it.
        actual = getattr(self.model.predictor, "imgsz", None)
        if actual and actual[0] != self.config.imgsz:
            print(f"[pose] {Path(self.model_path).name} was built for imgsz {actual[0]}; "
                  f"using that instead of {self.config.imgsz}", flush=True)
            self.config.imgsz = int(actual[0])

    def _describe_device(self) -> str:
        try:
            import torch

            device = torch.device(self.model.predictor.device)
            if device.type == "cuda":
                index = device.index or 0
                return f"cuda:{index} {torch.cuda.get_device_name(index)}"
            return str(device)
        except Exception:
            return "unknown"

    def __call__(self, image: np.ndarray) -> tuple[list[Person], PoseTiming]:
        start = time.perf_counter_ns()
        results = self.model.track(image, persist=True, tracker=self.tracker_path, **self._kwargs())
        result = results[0]
        people: list[Person] = []
        boxes = result.boxes
        keypoints = result.keypoints
        if boxes is not None and len(boxes) and keypoints is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            scores = boxes.conf.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)
            kxy = keypoints.xy.cpu().numpy()
            kconf = (keypoints.conf.cpu().numpy() if keypoints.conf is not None
                     else np.ones(kxy.shape[:2], dtype=np.float32))
            for i in range(len(xyxy)):
                track_id = None if ids[i] is None else int(ids[i])
                people.append(Person(track_id, tuple(float(v) for v in xyxy[i]), float(scores[i]),
                                     kxy[i].astype(np.float32), kconf[i].astype(np.float32)))
        call_ms = (time.perf_counter_ns() - start) / 1e6
        speed = result.speed or {}
        timing = PoseTiming(float(speed.get("preprocess") or 0.0), float(speed.get("inference") or 0.0),
                            float(speed.get("postprocess") or 0.0), call_ms)
        return people, timing
