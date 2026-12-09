from motion_yolo.__main__ import build_parser


def parse(*argv):
    args = build_parser().parse_args(list(argv))
    if args.paced is None:
        args.paced = args.command == "run"
    return args


def test_run_defaults_are_camera_like_with_display():
    args = parse("run")
    assert args.paced is True and args.no_display is False


def test_bench_defaults_do_not_leak_into_run():
    parse("bench")
    args = parse("run")
    assert args.paced is True and args.no_display is False
    assert parse("bench").paced is False


def test_explicit_pacing_flags():
    assert parse("run", "--unpaced").paced is False
    assert parse("bench", "--paced").paced is True


def test_engine_path_and_trt_flag():
    from motion_yolo.__main__ import build_parser
    from motion_yolo.pose import MODELS_DIR, engine_path

    assert engine_path("yolo26x-pose.pt", 960) == MODELS_DIR / "yolo26x-pose-960-fp16.engine"
    assert engine_path("yolo26x-pose.pt", 640, half=False).name == "yolo26x-pose-640-fp32.engine"
    args = build_parser().parse_args(["run", "--trt"])
    assert args.trt is True and args.model == "yolo26x-pose.pt"
    assert build_parser().parse_args(["run", "--no-trt"]).trt is False
    assert build_parser().parse_args(["bench"]).trt is None   # resolved in main()
