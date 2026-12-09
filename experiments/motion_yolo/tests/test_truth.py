import numpy as np
from helpers import person

from motion_yolo.sources import ActorState, Degrade, FrameTruth, PhotoLanesSource
from motion_yolo.truth import TruthScore, match


def truth_two_actors(x1=100, x2=300, visible2=1.0):
    id_map = np.zeros((240, 400), np.uint8)
    id_map[:, x1 - 30:x1 + 30] = 1
    id_map[:, x2 - 30:x2 + 30] = 2
    actors = [ActorState(1, x1 - 30, 0, 1.0, 1.0, 60, 240, 1.0),
              ActorState(2, x2 - 30, 0, 1.0, 1.0, 60, 240, visible2)]
    return FrameTruth(actors, id_map)


def test_match_votes_by_visible_pixels_and_flags_duplicates():
    truth = truth_two_actors()
    matched, unmatched = match([person(5, 100), person(6, 300), person(7, 302), person(8, 200)], truth.id_map)
    assert matched == {1: 0, 2: 1}
    assert unmatched == 2      # duplicate on actor 2 + detection on background


def test_score_counts_switches_shown_and_zero_jitter_for_exact_joints():
    score = TruthScore()
    truth = truth_two_actors()
    for frame in range(40):
        track_2 = 6 if frame < 20 else 9            # actor 2 changes track ID once
        slot_of = {5: 1, 6: 2} if frame < 20 else {5: 1}   # new ID 9 is waiting, not shown
        score.update([person(5, 100), person(track_2, 300)], slot_of, truth)
    r = score.report()
    assert r["recall_visible"] == 1.0
    assert r["shown_visible"] == 0.75
    assert r["id_switches"] == 1 and r["slot_switches"] == 0
    assert r["jitter_median_pct"] == 0.0     # joints never move inside the photo
    assert r["shake_median_pct"] == 0.0
    assert r["raw_jitter_median_pct"] is None   # no smoothing: no separate raw numbers


def test_cross_motion_truth_matches_drawn_pixels():
    crops = [np.full((200, 80, 3), 40 * (i + 1), np.uint8) for i in range(4)]
    source = PhotoLanesSource(crops, "t", motion="cross", width=640, height=360, period_frames=60)
    saw_occlusion = False
    for _ in range(60):
        frame = source.read()
        truth = source.truth
        for actor in truth.actors:
            pixels = frame[truth.id_map == actor.actor]
            assert len(pixels) == 0 or (pixels == 40 * actor.actor).all()
            saw_occlusion |= actor.visible < 0.99
    assert saw_occlusion
    assert source.info.expected_people is None and source.info.lanes == []


def test_degrade_changes_pixels_only_when_active():
    frame = np.tile(np.arange(64, dtype=np.uint8)[None, :, None], (32, 1, 3))
    assert not Degrade().active
    out = Degrade(blur=9, jpeg=30, dim=0.5).apply(frame.copy())
    assert out.shape == frame.shape and out.mean() < frame.mean()
