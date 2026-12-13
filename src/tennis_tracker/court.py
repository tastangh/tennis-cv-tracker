"""Tennis court line detection (CLAHE + HoughLinesP) and geometric validation."""

from __future__ import annotations

import math

import cv2
import numpy as np

from tennis_tracker.config import CourtGeometryConfig


class CourtDetector:
    """Detects tennis court corners in an ROI and validates trapezoidal perspective geometry."""

    def __init__(self, config: CourtGeometryConfig | None = None) -> None:
        self.config = config or CourtGeometryConfig()

    @staticmethod
    def _line_params(line: np.ndarray) -> tuple[float, float]:
        x1, y1, x2, y2 = line[0]
        if x1 == x2:
            return float("inf"), float(x1)
        m = (y2 - y1) / (x2 - x1)
        return m, y1 - m * x1

    @staticmethod
    def _intersection(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[int, int] | None:
        m1, c1 = p1
        m2, c2 = p2
        if m1 == m2:
            return None
        if math.isinf(m1):
            return int(c1), int(m2 * c1 + c2)
        if math.isinf(m2):
            return int(c2), int(m1 * c2 + c1)
        x = (c2 - c1) / (m1 - m2)
        return int(x), int(m1 * x + c1)

    def detect_in_roi(self, roi_frame: np.ndarray) -> np.ndarray | None:
        gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
        _, line_mask = cv2.threshold(enhanced, 210, 255, cv2.THRESH_BINARY)

        _, w = roi_frame.shape[:2]
        lines = cv2.HoughLinesP(
            line_mask, 1, np.pi / 180, threshold=30, minLineLength=int(w * 0.10), maxLineGap=int(w * 0.05)
        )
        if lines is None:
            return None

        horizontal, vertical = [], []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
            if angle < 45 or angle > 135:
                horizontal.append(line)
            else:
                vertical.append(line)

        if len(horizontal) < 2 or len(vertical) < 2:
            return None

        horizontal.sort(key=lambda l: (l[0][1] + l[0][3]) / 2.0)
        vertical.sort(key=lambda l: (l[0][0] + l[0][2]) / 2.0)

        p_top = self._line_params(horizontal[0])
        p_bot = self._line_params(horizontal[-1])
        p_left = self._line_params(vertical[0])
        p_right = self._line_params(vertical[-1])

        tl = self._intersection(p_top, p_left)
        tr = self._intersection(p_top, p_right)
        bl = self._intersection(p_bot, p_left)
        br = self._intersection(p_bot, p_right)
        if not all([tl, tr, bl, br]):
            return None
        return np.array([tl, tr, br, bl], dtype=np.int32)

    def is_geometry_valid(self, corners: np.ndarray | None) -> bool:
        if corners is None or len(corners) != 4:
            return False
        sorted_y = sorted(corners, key=lambda p: p[1])
        top = sorted(sorted_y[:2], key=lambda p: p[0])
        bot = sorted(sorted_y[2:], key=lambda p: p[0])
        tl, tr, bl, br = top[0], top[1], bot[0], bot[1]

        top_w = float(np.linalg.norm(tl - tr))
        bot_w = float(np.linalg.norm(bl - br))
        left_h = float(np.linalg.norm(tl - bl))
        right_h = float(np.linalg.norm(tr - br))
        if bot_w < 1.0 or left_h < 1.0 or right_h < 1.0:
            return False

        cfg = self.config
        if not (cfg.top_bottom_ratio_range[0] < (top_w / bot_w) < cfg.top_bottom_ratio_range[1]):
            return False
        if not (cfg.aspect_ratio_range[0] < (bot_w / ((left_h + right_h) / 2.0)) < cfg.aspect_ratio_range[1]):
            return False

        angle_l = abs(math.degrees(math.atan2(tl[1] - bl[1], tl[0] - bl[0])))
        angle_r = abs(math.degrees(math.atan2(tr[1] - br[1], tr[0] - br[0])))
        lo, hi = cfg.vertical_line_angle_range
        if not (lo < angle_l < hi and lo < angle_r < hi):
            return False
        h_ratio = left_h / right_h
        return cfg.side_height_ratio_range[0] < h_ratio < cfg.side_height_ratio_range[1]
