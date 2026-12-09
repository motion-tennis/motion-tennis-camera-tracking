import numpy as np

from motion_yolo.pose import Person


def person(track_id, x, y=100.0, w=40.0, h=120.0, score=0.9):
    keypoints = np.tile(np.array([[x, y]], dtype=np.float32), (17, 1))
    return Person(track_id, (x - w / 2, y - h / 2, x + w / 2, y + h / 2), score, keypoints,
                  np.full(17, 0.9, dtype=np.float32))
