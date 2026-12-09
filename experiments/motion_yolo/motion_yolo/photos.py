"""Pick one full-body person per photo for the four-lane demo.

A photo qualifies when its largest person has both ankles visible (full body)
and no other detected person overlaps the crop (no spectators or partner
fragments that would break the one-person-per-lane ground truth). Selections
are cached in ``<folder>/.lanes.json`` so later runs start instantly.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .pose import resolve_model
from .sources import PhotoLanesSource

SELECTION_MODEL = "yolo11s-pose.pt"
CACHE_VERSION = 1
MARGIN = 0.04            # crop margin as a fraction of the person box size
OTHER_MIN_CONF = 0.25    # any other detection at least this confident disqualifies an overlapping crop
ANKLES = (15, 16)
SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _overlaps(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def select_person(image: np.ndarray, model) -> tuple[list[int] | None, str]:
    """Return ``([x0, y0, x1, y1], reason)`` for a usable crop, or ``(None, reason)``."""
    result = model.predict(image, conf=OTHER_MIN_CONF, verbose=False)[0]
    if result.boxes is None or not len(result.boxes):
        return None, "no person detected"
    boxes = result.boxes.xyxy.cpu().numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    main = int(np.argmax(areas))
    kconf = result.keypoints.conf.cpu().numpy()[main] if result.keypoints.conf is not None else None
    if kconf is None or min(kconf[j] for j in ANKLES) < 0.5:
        return None, "not full body (ankles not visible)"
    x0, y0, x1, y1 = boxes[main]
    mx, my = (x1 - x0) * MARGIN, (y1 - y0) * MARGIN
    h, w = image.shape[:2]
    crop = [int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(w, x1 + mx)), int(min(h, y1 + my))]
    for i, other in enumerate(boxes):
        if i != main and _overlaps(crop, other):
            return None, "another person overlaps the crop"
    return crop, f"person conf {float(result.boxes.conf[main]):.2f}"


def _load_cache(folder: Path) -> dict:
    try:
        cache = json.loads((folder / ".lanes.json").read_text(encoding="utf-8"))
        return cache if cache.get("version") == CACHE_VERSION else {}
    except (OSError, ValueError):
        return {}


def select_folder(folder: Path, verbose: bool = True) -> list[tuple[Path, list[int]]]:
    folder = Path(folder)
    photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUFFIXES)
    if not photos:
        raise ValueError(f"No photos in {folder}. For the tennis set run: uv run python scripts/fetch_tennis_photos.py")
    cache = _load_cache(folder)
    entries = cache.get("photos", {})
    model = None
    chosen = []
    for photo in photos:
        key = f"{photo.name}:{photo.stat().st_size}"
        if key not in entries:
            if model is None:
                from ultralytics import YOLO

                model = YOLO(resolve_model(SELECTION_MODEL), task="pose")
            image = cv2.imread(str(photo))
            box, reason = select_person(image, model) if image is not None else (None, "unreadable")
            entries[key] = {"box": box, "reason": reason}
        entry = entries[key]
        if verbose:
            print(f"[photos] {photo.name}: {'use' if entry['box'] else 'skip'} ({entry['reason']})")
        if entry["box"]:
            chosen.append((photo, entry["box"]))
    (folder / ".lanes.json").write_text(json.dumps({"version": CACHE_VERSION, "photos": entries}, indent=1),
                                        encoding="utf-8")
    return chosen


def cutout_mask(crop: np.ndarray) -> np.ndarray:
    """Foreground mask of the one person in ``crop`` (GrabCut, largest component).

    Good enough for synthetic occlusion: people overlap body-on-body instead of
    one photo rectangle hiding another. Small background scraps may remain.
    """
    h, w = crop.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * 0.02), int(h * 0.01), max(1, int(w * 0.96)), max(1, int(h * 0.98)))
    cv2.grabCut(crop, mask, rect, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if count <= 1:
        return np.full((h, w), 255, np.uint8)
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == keep, 255, 0).astype(np.uint8)


def _cached_cutout(folder: Path, photo: Path, box: list[int], crop: np.ndarray) -> np.ndarray:
    path = folder / ".cutouts" / f"{photo.stem}-{'-'.join(map(str, box))}.png"
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None
    if mask is None or mask.shape != crop.shape[:2]:
        mask = cutout_mask(crop)
        path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(path), mask)
    return mask


def photo_lanes(folder: Path, lanes: int = 4, **kwargs) -> PhotoLanesSource:
    folder = Path(folder)
    chosen = select_folder(folder)
    if not chosen:
        raise ValueError(f"No photo in {folder} shows a single full-body person")
    crops, masks = [], []
    for i in range(lanes):
        # Fewer usable photos than lanes: reuse them mirrored.
        photo, box = chosen[i % len(chosen)]
        x0, y0, x1, y1 = box
        crop = cv2.imread(str(photo))[y0:y1, x0:x1]
        mask = _cached_cutout(folder, photo, box, crop)
        if i >= len(chosen):
            crop, mask = cv2.flip(crop, 1), cv2.flip(mask, 1)
        crops.append(crop)
        masks.append(mask)
    names = ", ".join(p.stem for p, _ in chosen[:lanes])
    return PhotoLanesSource(crops, f"photos:{folder.name}", masks=masks,
                            notes=f"Photo cutouts: {names}. Synthetic motion and occlusion.", **kwargs)
