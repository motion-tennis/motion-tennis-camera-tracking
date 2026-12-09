"""Build a TensorRT engine from a YOLO pose weight file.

    uv sync --extra tensorrt
    uv run python scripts/export_tensorrt.py yolo26x-pose.pt --imgsz 640

Writes ``models/<stem>-<imgsz>-fp16.engine`` (or ``-fp32``). An engine is tied to
this GPU, this TensorRT version and the input size it was built for: rebuild it
after a driver, TensorRT or GPU change, and pass the same ``--imgsz`` to
``motion-yolo run``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from motion_yolo.pose import build_engine  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="Weight file, e.g. yolo26x-pose.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--fp32", action="store_true", help="Build an FP32 engine instead of FP16")
    parser.add_argument("--workspace", type=float, default=4.0, help="TensorRT builder workspace in GB")
    args = parser.parse_args()

    start = time.perf_counter()
    target = build_engine(args.model, args.imgsz, half=not args.fp32, workspace=args.workspace)
    print(f"engine: {target}  ({target.stat().st_size / 1e6:.0f} MB, built in {time.perf_counter() - start:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
