"""Command line: ``run`` one validation pass, or ``bench`` a model/size sweep."""

from __future__ import annotations

import argparse
import itertools
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import platform
import re
import sys
import time

import cv2
import numpy as np

from . import __version__
from .capture import LatestFrameSlot, SourceReader
from .export import PoseExporter
from .display import RenderWorker
from .metrics import RollingRate, RunMetrics, Targets, summarize
from .pose import PoseConfig, PoseTracker
from .slots import SlotAssigner
from .smoothing import PoseSmoother, SmoothingConfig
from .sources import Degrade, open_source
from .udp import DEFAULT_SCHEMA, POSE_PORT, PoseUdpSender, load_motion_codec

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WINDOW = "motion-yolo  |  q / Esc to stop"


def environment() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "opencv": cv2.__version__, "motion_yolo": __version__}
    try:
        import torch
        import ultralytics

        info.update(torch=torch.__version__, cuda_available=torch.cuda.is_available(),
                    torch_cuda=torch.version.cuda, ultralytics=ultralytics.__version__)
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    except Exception as error:  # report, never hide
        info["torch_error"] = repr(error)
    return info


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")[:60] or "run"


def run_pipeline(args: argparse.Namespace, *, model: str | None = None, imgsz: int | None = None,
                 quiet: bool = False) -> dict:
    model = model or args.model
    imgsz = imgsz or args.imgsz
    pi_host = getattr(args, "pi_host", None)
    codec = load_motion_codec(args.motion_schema) if pi_host else None
    source = open_source(args.source, fps=args.fps, loop=not args.no_loop, expect=args.expect,
                         quad_layout=args.quad_layout, tile_height=args.tile_height, motion=args.motion,
                         player_height=args.player_height,
                         degrade=Degrade(blur=args.blur, jpeg=args.jpeg, dim=args.dim))
    info = source.info
    config = PoseConfig(model=model, imgsz=imgsz, device=args.device, half=not args.fp32,
                        conf=args.conf, tracker=args.tracker, trt=args.trt)
    targets = Targets(min_fps=args.min_fps, preferred_fps=args.preferred_fps,
                      max_e2e_p95_ms=args.max_e2e_ms, min_exact_count_rate=args.min_exact_rate)

    if not quiet:
        print(f"[motion-yolo] source {info.name}: {info.width}x{info.height} @ {info.fps:.1f} fps, "
              f"expected people {info.expected_people}, {'paced (camera-like)' if args.paced else 'unpaced benchmark'}")
        print(f"[motion-yolo] loading {model} imgsz={imgsz} half={config.half} tracker={config.tracker}")
    tracker = PoseTracker(config)
    # Warm up on real content: a blank image never exercises keypoint decoding or
    # tracker association, and the first real frame then took ~130 ms.
    sample = source.read()
    tracker.warmup(sample if sample is not None else np.zeros((info.height, info.width, 3), np.uint8),
                   iterations=args.warmup)
    if not quiet:
        print(f"[motion-yolo] device {tracker.device_name}")
    # Engines carry their own input size; label them "<model>-trt".
    imgsz = config.imgsz
    label = re.sub(r"-\d+-fp(16|32)$", "", Path(tracker.model_path).stem)
    if Path(tracker.model_path).suffix == ".engine":
        label += "-trt"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(args.report_dir) / f"{stamp}-{_slug(info.name)}-{_slug(label)}-{imgsz}"
    run_dir.mkdir(parents=True, exist_ok=True)

    slot = LatestFrameSlot()
    max_frames = args.frames if args.frames else None
    reader = SourceReader(source, slot, paced=args.paced, max_frames=max_frames)
    assigner = SlotAssigner(rebind=not args.no_rebind)
    smoothing = None if args.no_smooth else SmoothingConfig(min_cutoff=args.smooth_min_cutoff, beta=args.smooth_beta)
    smoother = PoseSmoother(smoothing) if smoothing else None
    metrics = RunMetrics(info.expected_people, info.lanes)
    rate = RollingRate()
    display = not args.no_display
    renderer = None
    if display or args.save_video:
        renderer = RenderWorker(window=WINDOW if display else None,
                                video_path=run_dir / "annotated.mp4" if args.save_video else None,
                                video_fps=info.fps, lanes=info.lanes, max_width=args.display_width)
    exporter = None
    sender = None
    origin_ns = time.perf_counter_ns()
    if args.export:
        exporter = PoseExporter(run_dir, width=info.width, height=info.height,
                                model_id=f"ultralytics:{label}:{imgsz}", source_name=info.name,
                                origin_ns=origin_ns)
    stopped_by_user = False
    last_e2e = last_call = last_infer = 0.0
    if renderer:
        renderer.start()
    reader.start()
    try:
        if codec is not None:
            sender = PoseUdpSender(args.motion_schema, codec, pi_host, args.pi_port,
                                   width=info.width, height=info.height)
            if not quiet:
                print(f"[motion-yolo] sending v0.3 poses to {pi_host}:{args.pi_port} (UDP)")
        while True:
            frame = slot.take(timeout=5.0)
            if frame is None:
                if not slot.closed and not quiet:
                    print("[motion-yolo] source stalled for 5 s; stopping")
                break
            loop_start = time.perf_counter_ns()
            people, timing = tracker(frame.image)
            slots_start = time.perf_counter_ns()
            now = (frame.capture_ns - origin_ns) / 1e9
            assigner.update(people, now=now, image=frame.image)
            shown_people = None
            if smoother:
                smoothed = smoother.apply(assigner.slots, now)
                shown_people = [smoothed.get(p.track_id, p) for p in people]
            complete_ns = time.perf_counter_ns()
            slots_ms = (complete_ns - slots_start) / 1e6
            visible_slots = assigner.visible()
            if sender:
                sender.publish(frame_id=frame.frame_id, capture_ns=frame.capture_ns, complete_ns=complete_ns,
                               dropped_total=slot.replaced, slots=visible_slots)
            if exporter:
                exporter.write(frame_id=frame.frame_id, capture_ns=frame.capture_ns, arrival_ns=frame.arrival_ns,
                               complete_ns=complete_ns, dropped_total=slot.replaced, slots=visible_slots)

            fps_now = rate.tick(complete_ns)
            if renderer:
                hud = [
                    f"{info.name} | {label} {imgsz} {'fp16' if config.half else 'fp32'} | "
                    f"{'paced' if args.paced else 'unpaced'}",
                    f"pipeline {fps_now:5.1f} fps   source {info.fps:.0f} fps   skipped {slot.replaced}",
                    f"infer {last_infer:5.1f} ms   pose+track {last_call:5.1f} ms   e2e {last_e2e:5.1f} ms",
                    f"people {assigner.visible_count}/4   waiting {assigner.extra_people}   "
                    f"track ids {len(metrics.track_ids)}   display {renderer.rendered} drawn, "
                    f"{renderer.inbox.replaced} dropped",
                ]
                renderer.submit(frame.image, visible_slots, hud)
                stopped_by_user = renderer.quit_requested.is_set()

            loop_ns = time.perf_counter_ns() - loop_start
            metrics.record(capture_ns=frame.capture_ns, arrival_ns=frame.arrival_ns, complete_ns=complete_ns,
                           loop_ns=loop_ns, people=people, pose=timing, slots_ms=slots_ms, render_ms=None,
                           visible=assigner.visible_count, extra=assigner.extra_people,
                           untracked=assigner.untracked, truth=frame.truth,
                           slot_of={s.track_id: s.number for s in assigner.slots if s.track_id is not None},
                           shown_people=shown_people)
            last_e2e = (complete_ns - frame.capture_ns) / 1e6
            last_call, last_infer = timing.call_ms, timing.inference_ms
            if stopped_by_user:
                break
            if args.seconds and (time.perf_counter_ns() - origin_ns) / 1e9 >= args.seconds:
                break
    finally:
        if sender:
            sender.close()
        reader.stop()
        slot.close()
        reader.join(timeout=5)
        end_ns = time.perf_counter_ns()
        source.close()
        if renderer:
            renderer.stop()
            renderer.join(timeout=10)
        if exporter:
            exporter.close()
    if reader.error is not None:
        raise reader.error
    if renderer and renderer.error is not None:
        raise renderer.error

    results = metrics.report(wall_s=(end_ns - origin_ns) / 1e9, produced=reader.produced, skipped=slot.replaced,
                             late=reader.late, slot_assignments=[s.assignments for s in assigner.slots],
                             targets=targets, paced=args.paced)
    if sender:
        udp = sender.report()
        results["pose_udp"] = udp
        if not quiet:
            print(f"[motion-yolo] UDP sent {udp['pose_packets_sent']} poses and "
                  f"{udp['status_packets_sent']} statuses, "
                  f"send errors {udp['send_errors']}, stale frames {udp['stale_frames']}, "
                  f"dropped frames {udp['dropped_frames']}")
    if renderer:
        wall_s = (end_ns - origin_ns) / 1e9
        results["display"] = {
            "rendered": renderer.rendered, "dropped": renderer.inbox.replaced,
            "display_fps": round(renderer.rendered / wall_s, 2) if wall_s > 0 else 0.0,
            "render_ms": summarize(renderer.render_ms),
            "note": "Separate thread, latest result only: display drops never slow tracking.",
        }
    report = {
        "tool": "motion-yolo",
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": {"spec": args.source, **asdict(info)},
        "mode": "paced" if args.paced else "unpaced",
        "stopped_by_user": stopped_by_user,
        "pose": {**asdict(config), "label": label, "model_path": tracker.model_path},
        "slots": {"rebind": not args.no_rebind, "rebinds": [s.rebinds for s in assigner.slots]},
        "smoothing": asdict(smoothing) if smoothing else None,
        "device": tracker.device_name,
        "targets": asdict(targets),
        "environment": environment(),
        "results": results,
        "limits": "Bench timing on this host uses frame delivery timestamps. "
                  "UDP counts record local sends. Pi receipt and exposure time require separate evidence.",
    }
    if exporter:
        report["export"] = {"manifest": str(run_dir / "manifest.json"), "poses": str(run_dir / "poses.jsonl")}
    (run_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(run_dir / "report.json")
    if not quiet:
        print_summary(report)
    return report


def print_summary(report: dict) -> None:
    r = report["results"]
    t = r["timing_ms"]

    def stat(name: str, key: str = "p50") -> str:
        return f"{t[name][key]:.1f}" if name in t else "-"

    print()
    print(f"  frames {r['frames_processed']} processed / {r['frames_produced']} produced, "
          f"skipped {r['frames_skipped']}, wall {r['wall_seconds']} s")
    print(f"  pipeline {r['processed_fps']} fps (source {r['source_fps']} fps) | "
          f"startup e2e ms (first frames) {r['startup_e2e_ms']}")
    print(f"  inference p50 {stat('inference_ms')} ms | pose+track p50 {stat('pose_call_ms')} / "
          f"p95 {stat('pose_call_ms', 'p95')} ms | e2e p50 {stat('e2e_ms')} / p95 {stat('e2e_ms', 'p95')} ms"
          )
    if "display" in r:
        d = r["display"]
        print(f"  display thread {d['display_fps']} fps ({d['rendered']} drawn, {d['dropped']} dropped), "
              f"render p50 {d['render_ms'].get('p50')} / p95 {d['render_ms'].get('p95')} ms")
    p = r["people"]
    print(f"  people/frame {p['visible_slots_per_frame']} | unique track ids {p['unique_track_ids']} | "
          f"slot assignments {p['slot_assignments']}"
          + (f" | exact-count rate {p['exact_count_rate']}" if "exact_count_rate" in p else ""))
    for lane in r["lanes"]:
        print(f"  lane {lane['lane']}: exact {lane['exact_rate']}, missing {lane['missing_frames']}, "
              f"crowded {lane['crowded_frames']}, id switches {lane['id_switches']} {lane['track_ids']}")
    gt = r.get("ground_truth")
    if gt:
        print(f"  ground truth: recall {gt['recall_visible']} | shown {gt['shown_visible']} | false people/frame {gt['false_people_per_frame']} | "
              f"id switches {gt['id_switches']} | slot switches {gt['slot_switches']} | "
              f"jitter median {gt['jitter_median_pct']} % / p90 {gt['jitter_p90_pct']} % / "
              f"wrists {gt['wrist_jitter_median_pct']} % of body height")
        print(f"  shake (frame-to-frame) median {gt['shake_median_pct']} % / wrists {gt['wrist_shake_median_pct']} %")
        if gt.get("raw_jitter_median_pct") is not None:
            print(f"  before smoothing: jitter {gt['raw_jitter_median_pct']} % / wrists {gt['raw_wrist_jitter_median_pct']} %, "
                  f"shake {gt['raw_shake_median_pct']} % / wrists {gt['raw_wrist_shake_median_pct']} %")
        for a in gt["actors"]:
            print(f"    actor {a['actor']}: recall {a['recall_visible']} shown {a['shown_visible']} (min visible {a['min_visible']}), "
                  f"id sw {a['id_switches']} {a['track_ids']}, slot sw {a['slot_switches']} {a['slots']}, "
                  f"jitter {a['jitter_median_pct']} %")
    for g in r["gates"]:
        note = g.get("note", "")
        tag = "PASS" if g["pass"] else "info" if ("Preferred" in note or "Informational" in note) else "FAIL"
        extra = "  (" + g["note"].split("rate. ")[-1] + ")" if "Source-limited" in g.get("note", "") else ""
        print(f"  [{tag}] {g['gate']}: {g['value']} (target {g['target']}){extra}")
    print(f"  overall: {'PASS' if r['passed'] else 'FAIL'}   report: {report['report_path']}")


def bench(args: argparse.Namespace) -> int:
    rows = []
    for model, imgsz, tracker in itertools.product(args.models, args.sizes, args.trackers or [args.tracker]):
        print(f"[bench] {model} @ {imgsz}, {tracker} ...", flush=True)
        args.tracker = tracker
        report = run_pipeline(args, model=model, imgsz=imgsz, quiet=True)
        r = report["results"]
        t = r["timing_ms"]
        rows.append({
            "model": report["pose"]["label"], "imgsz": report["pose"]["imgsz"], "fps": r["processed_fps"],
            "infer_p50": t.get("inference_ms", {}).get("p50"),
            "call_p95": t.get("pose_call_ms", {}).get("p95"),
            "e2e_p95": t.get("e2e_ms", {}).get("p95"),
            "exact_rate": r["people"].get("exact_count_rate"),
            "track_ids": r["people"]["unique_track_ids"],
            "lane_switches": sum(l["id_switches"] for l in r["lanes"]) if r["lanes"] else None,
            "tracker": Path(report["pose"]["tracker"]).stem + ("" if report["slots"]["rebind"] else "/norebind"),
            "recall": (r.get("ground_truth") or {}).get("recall_visible"),
            "shown": (r.get("ground_truth") or {}).get("shown_visible"),
            "false_pp": (r.get("ground_truth") or {}).get("false_people_per_frame"),
            "id_sw": (r.get("ground_truth") or {}).get("id_switches"),
            "slot_sw": (r.get("ground_truth") or {}).get("slot_switches"),
            "jitter%": (r.get("ground_truth") or {}).get("jitter_median_pct"),
            "wrist_jit%": (r.get("ground_truth") or {}).get("wrist_jitter_median_pct"),
            "shake%": (r.get("ground_truth") or {}).get("shake_median_pct"),
            "wrist_shake%": (r.get("ground_truth") or {}).get("wrist_shake_median_pct"),
            "raw_shake%": (r.get("ground_truth") or {}).get("raw_shake_median_pct"),
            "pass": r["passed"], "report": report["report_path"],
        })
    header = ("model", "imgsz", "tracker", "fps", "call_p95", "e2e_p95", "recall", "shown", "false_pp", "id_sw",
              "slot_sw", "jitter%", "wrist_jit%", "shake%", "wrist_shake%", "raw_shake%", "track_ids", "pass")
    print()
    print(" ".join(f"{h:>12}" for h in header))
    for row in rows:
        print(" ".join(f"{str(row[h]):>12}" for h in header))
    out = Path(args.report_dir) / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-bench.json"
    out.write_text(json.dumps({"source": args.source, "mode": "paced" if args.paced else "unpaced",
                               "environment": environment(), "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"\n  bench summary: {out}")
    return 0 if all(row["pass"] for row in rows) else 1


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    s = common.add_argument_group("source")
    s.add_argument("--source", default="demo",
                   help="demo | tennis | photos:<dir> | still:<image> | quad:<single-person video> | "
                        "webcam:<n> | <video file>")
    s.add_argument("--fps", type=float, help="Override the source frame rate (pacing and video writer)")
    s.add_argument("--expect", type=int, help="Expected people per frame (quad and demo set this to 4)")
    s.add_argument("--quad-layout", choices=("1x4", "2x2"), default="1x4")
    s.add_argument("--tile-height", type=int, default=540, help="Quad tile height in pixels")
    s.add_argument("--no-loop", action="store_true", help="Stop at the end of a video instead of looping")
    s.add_argument("--motion", choices=("lanes", "cross"), default="lanes",
                   help="demo/tennis/photos: separate lanes, or people crossing and occluding each other")
    s.add_argument("--player-height", type=float,
                   help="demo/tennis/photos: person height as a fraction of the frame (smaller = farther away)")
    h = common.add_argument_group("harder input (demo/tennis/photos; ground truth unaffected)")
    h.add_argument("--blur", type=int, default=0, help="Horizontal motion blur length in pixels")
    h.add_argument("--jpeg", type=int, default=0, help="JPEG quality 1..100 (0 = off)")
    h.add_argument("--dim", type=float, default=1.0, help="Brightness factor, e.g. 0.4 for a dark hall")
    m = common.add_argument_group("model")
    m.add_argument("--device", help="e.g. 0, cuda:0 or cpu (default: Ultralytics picks the GPU)")
    m.add_argument("--fp32", action="store_true", help="Disable FP16 inference")
    m.add_argument("--trt", dest="trt", action="store_const", const=True, default=None,
                   help="Run .pt models as TensorRT engines (models/<name>-<imgsz>-fp16.engine), building "
                        "the engine on first use. Default when TensorRT is installed (uv sync --extra tensorrt)")
    m.add_argument("--no-trt", dest="trt", action="store_const", const=False, help="Plain PyTorch inference")
    m.add_argument("--conf", type=float, default=0.35, help="Person detection confidence")
    m.add_argument("--tracker", default="bytetrack.yaml",
                   help="Ultralytics built-in (bytetrack, botsort, ocsort, ...) or a variant in trackers/ "
                        "(bytetrack-long, botsort-reid, ...)")
    m.add_argument("--no-rebind", action="store_true",
                   help="Plain Kinect slot rules: no occlusion recovery of reserved slots")
    m.add_argument("--no-smooth", action="store_true", help="Show raw model keypoints (no One-Euro smoothing)")
    m.add_argument("--smooth-min-cutoff", type=float, default=SmoothingConfig.min_cutoff,
                   help="One-Euro cutoff at rest in Hz: lower = steadier when still")
    m.add_argument("--smooth-beta", type=float, default=SmoothingConfig.beta,
                   help="One-Euro speed coefficient (Hz per body height/s): higher = less lag in fast motion")
    m.add_argument("--warmup", type=int, default=10, help="Untimed warm-up inferences")
    r = common.add_argument_group("run")
    pacing = r.add_mutually_exclusive_group()
    # Defaults are resolved per subcommand in main(): parent-parser actions are shared
    # objects, so set_defaults() on one subparser would leak into the other.
    pacing.add_argument("--paced", dest="paced", action="store_const", const=True, default=None,
                        help="Release frames on the source clock like a camera; slow inference skips frames "
                             "(default for run)")
    pacing.add_argument("--unpaced", dest="paced", action="store_const", const=False,
                        help="Process every frame as fast as possible (default for bench)")
    r.add_argument("--frames", type=int, default=0, help="Stop after this many source frames (0 = no limit)")
    r.add_argument("--seconds", type=float, default=0, help="Stop after this many seconds (0 = no limit)")
    r.add_argument("--no-display", action="store_true", help="Headless run")
    r.add_argument("--display-width", type=int, default=1920,
                   help="Render width in pixels (window opens at ~90%% of the screen)")
    r.add_argument("--save-video", action="store_true", help="Write annotated.mp4 into the run folder")
    r.add_argument("--export", action="store_true", help="Write S1 manifest.json + poses.jsonl for tracking_adapter")
    r.add_argument("--report-dir", default=str(PROJECT_ROOT / "reports"))
    g = common.add_argument_group("acceptance targets")
    g.add_argument("--min-fps", type=float, default=30.0)
    g.add_argument("--preferred-fps", type=float, default=60.0)
    g.add_argument("--max-e2e-ms", type=float, default=80.0)
    g.add_argument("--min-exact-rate", type=float, default=0.95)

    parser = argparse.ArgumentParser(prog="motion-yolo", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", parents=[common], help="One validation run with live overlay")
    # Default from the crossing/jitter benchmark: steadiest joints of all models tested;
    # still fits a 60 fps frame budget on the RTX 5080 laptop (yolo26m: more headroom).
    run_p.add_argument("--model", default="yolo26x-pose.pt")
    run_p.add_argument("--imgsz", type=int, default=640)
    udp = run_p.add_argument_group("Pi pose output (opt-in)")
    udp.add_argument("--pi-host", help="Pi IPv4 address or host name for v0.3 pose datagrams")
    udp.add_argument("--pi-port", type=int, default=POSE_PORT, help="Pi pose input port (default 41020)")
    udp.add_argument("--motion-schema", type=Path, default=DEFAULT_SCHEMA,
                     help="Shared motion.v03 .proto file (default: sibling documentation checkout)")
    bench_p = sub.add_parser("bench", parents=[common], help="Headless sweep over models and input sizes")
    bench_p.add_argument("--models", nargs="+", default=["yolo26s-pose.pt", "yolo26m-pose.pt", "yolo26x-pose.pt"])
    bench_p.add_argument("--sizes", nargs="+", type=int, default=[640])
    bench_p.add_argument("--trackers", nargs="+", help="Tracker configs to compare (names in trackers/ or built-in)")
    return parser


def tensorrt_available() -> bool:
    import importlib.util

    try:
        import torch

        return importlib.util.find_spec("tensorrt") is not None and torch.cuda.is_available()
    except ImportError:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.paced is None:
        args.paced = args.command == "run"
    if args.command == "run" and args.pi_host:
        if not args.paced:
            parser.error("--pi-host requires paced capture")
        if not 1 <= args.pi_port <= 65535:
            parser.error("--pi-port must be between 1 and 65535")
    if args.trt is None:
        args.trt = tensorrt_available()
        if not args.trt:
            print("[motion-yolo] TensorRT not installed (uv sync --extra tensorrt); using PyTorch inference")
    if not args.frames and not args.seconds and (args.command == "bench" or args.no_display):
        args.frames = 600   # headless runs must end on their own
    if args.command == "bench":
        args.no_display = True
        args.model, args.imgsz = args.models[0], args.sizes[0]
        return bench(args)
    try:
        report = run_pipeline(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"motion-yolo: {error}\n")
    return 0 if report["results"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
