from helpers import person

from motion_yolo.metrics import RunMetrics, Targets, summarize
from motion_yolo.pose import PoseTiming
from motion_yolo.sources import Lane


def record(m, people, visible, extra=0, e2e_ms=20.0):
    m.record(capture_ns=0, arrival_ns=1_000_000, complete_ns=int(e2e_ms * 1e6), loop_ns=10_000_000,
             people=people, pose=PoseTiming(1, 5, 1, 9), slots_ms=0.1, render_ms=None,
             visible=visible, extra=extra, untracked=0)


def test_summarize_percentiles():
    s = summarize([float(v) for v in range(1, 101)])
    assert s["count"] == 100 and s["p50"] == 50.5 and s["max"] == 100.0
    assert summarize([]) == {"count": 0}


def test_lane_identity_switch_and_exact_count():
    lanes = [Lane(1, 0, 0, 100, 200), Lane(2, 100, 0, 200, 200)]
    m = RunMetrics(expected_people=2, lanes=lanes, settle_frames=0)
    record(m, [person(1, 50), person(2, 150)], visible=2)
    record(m, [person(1, 50), person(3, 150)], visible=2)     # lane 2 switched 2 -> 3
    record(m, [person(1, 50)], visible=1)                     # lane 2 missing
    r = m.report(wall_s=0.1, produced=3, skipped=0, late=0, slot_assignments=[1, 2], targets=Targets())
    lane2 = r["lanes"][1]
    assert lane2["id_switches"] == 1 and lane2["missing_frames"] == 1 and lane2["track_ids"] == [2, 3]
    assert r["people"]["exact_count_rate"] == round(2 / 3, 4)
    gates = {g["gate"]: g for g in r["gates"]}
    assert not gates["lane identity switches"]["pass"]
    assert not r["passed"]


def test_clean_run_passes_required_gates():
    m = RunMetrics(expected_people=1, settle_frames=0)
    for _ in range(60):
        record(m, [person(1, 50)], visible=1)
    r = m.report(wall_s=1.0, produced=60, skipped=0, late=0, slot_assignments=[1, 0, 0, 0], targets=Targets())
    assert r["processed_fps"] == 60.0
    assert r["passed"], r["gates"]


def test_skip_gate_only_in_paced_mode():
    m = RunMetrics(settle_frames=0)
    for _ in range(40):
        record(m, [], visible=0)
    paced = m.report(wall_s=1.0, produced=100, skipped=60, late=0, slot_assignments=[0] * 4, targets=Targets())
    unpaced = m.report(wall_s=1.0, produced=100, skipped=60, late=0, slot_assignments=[0] * 4,
                       targets=Targets(), paced=False)
    assert any(g["gate"].startswith("skip") and not g["pass"] for g in paced["gates"])
    assert not any(g["gate"].startswith("skip") for g in unpaced["gates"])
