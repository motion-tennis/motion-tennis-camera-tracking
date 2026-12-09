import numpy as np

from motion_yolo.pose import Person
from motion_yolo.slots import Slot
from motion_yolo.smoothing import PoseFilter, PoseSmoother, SmoothingConfig

HEIGHT = 400.0
# A standing skeleton: joints spread over the body, shoulders/hips around the center.
BASE = np.array([[0, -180], [-8, -185], [8, -185], [-15, -180], [15, -180],
                 [-40, -120], [40, -120], [-60, -50], [60, -50], [-70, 10], [70, 10],
                 [-25, 0], [25, 0], [-25, 90], [25, 90], [-25, 180], [25, 180]], float)


def skeleton(cx, cy=300.0, noise=None):
    points = BASE + [cx, cy]
    if noise is not None:
        points = points + noise
    return points, (cx - 80, cy - 200, cx + 80, cy + 200)


def test_still_player_noise_is_reduced():
    rng = np.random.default_rng(1)
    f = PoseFilter(SmoothingConfig())
    raw_steps, out_steps, last_raw, last_out = [], [], None, None
    for k in range(300):
        points, box = skeleton(500, noise=rng.normal(0, 2.0, (17, 2)))
        out = f(k / 60, points, np.ones(17, bool), box)
        if last_out is not None:
            raw_steps.append(np.linalg.norm(points - last_raw, axis=1))
            out_steps.append(np.linalg.norm(out - last_out, axis=1))
        last_raw, last_out = points, out
    assert np.sqrt(np.mean(np.square(out_steps))) < 0.6 * np.sqrt(np.mean(np.square(raw_steps)))


def test_running_player_has_almost_no_lag():
    f = PoseFilter(SmoothingConfig())
    speed = 3.0 * HEIGHT          # 3 body heights per second, a sprint
    errors = []
    for k in range(60):
        points, box = skeleton(100 + speed * k / 60)
        out = f(k / 60, points, np.ones(17, bool), box)
        if k > 10:
            errors.append(np.abs(out - points).max())
    assert max(errors) < 0.01 * HEIGHT     # < 1 % of body height


def test_missing_joints_pass_through_and_restart():
    f = PoseFilter(SmoothingConfig())
    valid = np.ones(17, bool)
    points, box = skeleton(300)
    f(0.0, points, valid, box)
    hidden = valid.copy()
    hidden[9] = False
    zeroed = points.copy()
    zeroed[9] = 0.0                        # Ultralytics zeroes low-confidence joints
    out = f(1 / 60, zeroed, hidden, box)
    assert (out[9] == 0).all()
    moved = points.copy()
    moved[9] += 150                        # back after a long gap, somewhere else
    out = f(1.0, moved, valid, box)
    assert np.allclose(out[9], moved[9])   # restarted, not dragged from the old position


def test_smoother_follows_slot_occupant():
    smoother = PoseSmoother(SmoothingConfig(min_cutoff=0.5, beta=0.0, root_min_cutoff=0.5, root_beta=0.0))
    slot = Slot(1, track_id=7, visible=True, assignments=1)

    def put(cx):
        points, box = skeleton(cx)
        slot.person = Person(slot.track_id, box, 0.9, points.astype(np.float32), np.full(17, 0.9, np.float32))

    put(300)
    smoother.apply([slot], 0.0)
    put(330)
    lagging = smoother.apply([slot], 1 / 60)[7]
    assert lagging.keypoints[0, 0] < 329            # heavy smoothing: still behind
    slot.track_id, slot.assignments = 8, 2          # a different person takes the slot
    put(900)
    fresh = smoother.apply([slot], 2 / 60)[8]
    assert np.allclose(fresh.keypoints, slot.person.keypoints)
    assert np.allclose(fresh.keypoints[0], BASE[0] + [900, 300])
    slot.track_id, slot.assignments, slot.rebinds = 9, 3, 1   # same person rebound: history kept
    put(905)
    kept = smoother.apply([slot], 3 / 60)[9]
    assert kept.keypoints[0, 0] < 904
