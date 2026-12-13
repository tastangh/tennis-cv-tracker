"""2D constant-velocity OpenCV Kalman filter tracker for tennis players."""

from __future__ import annotations

import cv2
import numpy as np


class PlayerKalmanTracker:
    """Tracks a player bounding box center [x, y, vx, vy] across frames."""

    def __init__(self, initial_box: tuple[int, int, int, int], court_side: str | None = None) -> None:
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
        )
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5

        x, y, w, h = initial_box
        self.kf.statePost = np.array([[x + w / 2.0], [y + h / 2.0], [0.0], [0.0]], np.float32)
        self.box = initial_box
        self.age = 0
        self.consecutive_invisible_count = 0
        self.court_side = court_side

    def predict(self) -> tuple[int, int, int, int]:
        state = self.kf.predict()
        self.age += 1
        self.consecutive_invisible_count += 1
        cx, cy = int(state[0, 0]), int(state[1, 0])
        w, h = self.box[2], self.box[3]
        self.box = (cx - w // 2, cy - h // 2, w, h)
        return self.box

    def update(self, box: tuple[int, int, int, int]) -> None:
        x, y, w, h = box
        meas = np.array([[x + w / 2.0], [y + h / 2.0]], np.float32)
        self.kf.correct(meas)
        self.box = box
        self.consecutive_invisible_count = 0
