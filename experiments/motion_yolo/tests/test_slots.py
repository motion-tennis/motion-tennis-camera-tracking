from helpers import person

from motion_yolo.slots import SlotAssigner


def ids(assigner):
    return [slot.track_id for slot in assigner.slots]


def test_four_newcomers_fill_slots_left_to_right():
    a = SlotAssigner()
    a.update([person(7, 400), person(3, 100), person(9, 300), person(5, 200)], now=0.0)
    assert ids(a) == [3, 5, 9, 7]
    assert a.visible_count == 4 and a.extra_people == 0


def test_identity_survives_position_swap():
    a = SlotAssigner()
    a.update([person(1, 100), person(2, 200)], now=0.0)
    a.update([person(1, 250), person(2, 50)], now=0.1)
    assert ids(a)[:2] == [1, 2]
    assert [s.assignments for s in a.slots[:2]] == [1, 1]


def test_vanished_id_is_hidden_but_reserved_until_grace_expires():
    a = SlotAssigner(grace_s=3.0)
    a.update([person(1, 100), person(2, 200)], now=0.0)
    a.update([person(2, 200), person(8, 100)], now=1.0)
    # Slot 1 stays reserved for ID 1; the newcomer takes the next free slot.
    assert ids(a)[:3] == [1, 2, 8]
    assert not a.slots[0].visible and a.slots[0].person is None
    a.update([person(2, 200), person(8, 100)], now=3.5)
    assert a.slots[0].track_id is None
    a.update([person(2, 200), person(8, 100), person(11, 50)], now=3.6)
    assert ids(a)[:3] == [11, 2, 8]
    assert a.slots[0].assignments == 2


def test_extra_people_wait_without_displacing():
    a = SlotAssigner()
    a.update([person(i, i * 100.0) for i in range(1, 5)], now=0.0)
    a.update([person(i, i * 100.0) for i in range(1, 7)], now=0.1)
    assert ids(a) == [1, 2, 3, 4]
    assert a.extra_people == 2


def test_untracked_detections_are_counted_not_assigned():
    a = SlotAssigner()
    a.update([person(None, 100), person(4, 200)], now=0.0)
    assert ids(a) == [4, None, None, None]
    assert a.untracked == 1


def _image_with_shirts(colors_at):
    import numpy as np

    image = np.zeros((300, 800, 3), np.uint8)
    for x, color in colors_at:
        image[40:160, int(x) - 20:int(x) + 20] = color
    return image


def test_rebind_gives_reserved_slot_to_nearby_lookalike():
    red, blue = (0, 0, 255), (255, 0, 0)
    a = SlotAssigner()
    image = _image_with_shirts([(100, red), (400, blue)])
    a.update([person(1, 100), person(2, 400)], now=0.0, image=image)
    # Person 1 is hidden for a moment, then returns nearby with a new track ID.
    a.update([person(2, 400)], now=0.1, image=_image_with_shirts([(400, blue)]))
    image = _image_with_shirts([(110, red), (400, blue)])
    a.update([person(7, 110), person(2, 400)], now=0.2, image=image)
    assert ids(a)[:2] == [7, 2]
    assert a.slots[0].rebinds == 1 and a.visible_count == 2


def test_rebind_rejects_different_colors_and_far_away():
    red, blue, green = (0, 0, 255), (255, 0, 0), (0, 255, 0)
    a = SlotAssigner()
    a.update([person(1, 100), person(2, 400)], now=0.0, image=_image_with_shirts([(100, red), (400, blue)]))
    a.update([person(2, 400)], now=0.1, image=_image_with_shirts([(400, blue)]))
    # Same place, other shirt: a different person, so the reserved slot stays reserved.
    a.update([person(8, 105), person(2, 400)], now=0.2, image=_image_with_shirts([(105, green), (400, blue)]))
    assert ids(a)[:3] == [1, 2, 8] and a.slots[0].rebinds == 0
    # Same shirt but far away: also not rebound.
    a.update([person(9, 700), person(2, 400), person(8, 105)], now=0.3,
             image=_image_with_shirts([(700, red), (400, blue), (105, green)]))
    assert a.slots[0].track_id == 1 and a.slots[3].track_id == 9


def test_rebind_off_keeps_kinect_rules():
    red, blue = (0, 0, 255), (255, 0, 0)
    a = SlotAssigner(rebind=False)
    a.update([person(1, 100), person(2, 400)], now=0.0, image=_image_with_shirts([(100, red), (400, blue)]))
    a.update([person(2, 400)], now=0.1, image=_image_with_shirts([(400, blue)]))
    a.update([person(7, 110), person(2, 400)], now=0.2, image=_image_with_shirts([(110, red), (400, blue)]))
    assert ids(a)[:3] == [1, 2, 7]
