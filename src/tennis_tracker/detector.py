"""Motion-based player contour merging and solidity-filtered ball detection."""

from __future__ import annotations

import cv2
import numpy as np

from tennis_tracker.config import TrackerConfig


class MotionObjectDetector:
    """Detects players and tennis ball candidates from court-masked MOG2 foreground."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()

    @staticmethod
    def merge_overlapping_boxes(
        boxes: list[tuple[int, int, int, int]], proximity_thresh: int = 50
    ) -> list[tuple[int, int, int, int]]:
        boxes = list(boxes)
        merged = True
        while merged:
            merged = False
            i = 0
            while i < len(boxes):
                j = i + 1
                while j < len(boxes):
                    b1, b2 = boxes[i], boxes[j]
                    dx = max(0, max(b1[0], b2[0]) - min(b1[0] + b1[2], b2[0] + b2[2]))
                    dy = max(0, max(b1[1], b2[1]) - min(b1[1] + b1[3], b2[1] + b2[3]))
                    if dx < proximity_thresh and dy < proximity_thresh:
                        x1, y1 = min(b1[0], b2[0]), min(b1[1], b2[1])
                        x2 = max(b1[0] + b1[2], b2[0] + b2[2])
                        y2 = max(b1[1] + b1[3], b2[1] + b2[3])
                        boxes[i] = (x1, y1, x2 - x1, y2 - y1)
                        boxes.pop(j)
                        merged = True
                        break
                    j += 1
                if merged:
                    break
                i += 1
        return boxes

    def detect_players(
        self, fg_mask: np.ndarray, court_polygon: np.ndarray, court_y_bounds: tuple[int, int]
    ) -> list[tuple[int, int, int, int]]:
        top_y, bot_y = court_y_bounds
        court_h = max(bot_y - top_y, 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        proc = cv2.erode(cv2.dilate(fg_mask, kernel, iterations=2), kernel, iterations=1)
        contours, _ = cv2.findContours(proc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates: list[tuple[int, int, int, int]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if cv2.pointPolygonTest(court_polygon, (x + w // 2, y + h // 2), False) < 0:
                continue
            if cv2.contourArea(cnt) < self.config.min_player_area or w > h * 1.5 or h > w * 8:
                continue
            y_ratio = float(np.clip((y + h / 2.0 - top_y) / court_h, 0.0, 1.0))
            max_h = self.config.max_player_height_top + y_ratio * (
                self.config.max_player_height_bottom - self.config.max_player_height_top
            )
            if h > max_h:
                continue
            candidates.append((x, y, w, h))

        merged = self.merge_overlapping_boxes(candidates, proximity_thresh=50)
        return [b for b in merged if b[2] * b[3] > 500]

    def detect_ball(
        self,
        fg_mask: np.ndarray,
        last_center: tuple[int, int] | None,
        lost_frames: int,
        court_hull: np.ndarray,
        player_boxes: list[tuple[int, int, int, int]],
    ) -> tuple[tuple[int, int, int, int], tuple[int, int]] | None:
        cfg = self.config
        if last_center is not None and lost_frames < cfg.max_ball_lost_frames:
            mask = np.zeros_like(fg_mask)
            pad = cfg.ball_search_padding
            cv2.rectangle(mask, (last_center[0] - pad, last_center[1] - pad), (last_center[0] + pad, last_center[1] + pad), 255, -1)
            area_img = cv2.bitwise_and(fg_mask, fg_mask, mask=mask)
        else:
            area_img = fg_mask

        contours, _ = cv2.findContours(area_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (cfg.min_ball_area < area < cfg.max_ball_area):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if not (cfg.ball_min_wh <= w <= cfg.ball_max_wh and cfg.ball_min_wh <= h <= cfg.ball_max_wh):
                continue
            ar = w / float(h) if h > 0 else 0.0
            if not (0.7 <= ar <= 1.4):
                continue
            if len(cnt) >= 5:
                hull_area = cv2.contourArea(cv2.convexHull(cnt))
                if hull_area > 0 and (area / hull_area) < cfg.ball_min_solidity:
                    continue
            center = (x + w // 2, y + h // 2)
            if cv2.pointPolygonTest(court_hull, center, False) < 0:
                continue
            if any(bx < center[0] < bx + bw and by < center[1] < by + bh for bx, by, bw, bh in player_boxes):
                continue
            candidates.append(((x, y, w, h), center, area))

        if not candidates:
            return None
        if last_center is not None and lost_frames < cfg.max_ball_lost_frames:
            near = [
                (box, c, float(np.hypot(c[0] - last_center[0], c[1] - last_center[1])))
                for box, c, _ in candidates
            ]
            near = [n for n in near if n[2] < cfg.max_ball_jump_px]
            if near:
                best = min(near, key=lambda n: n[2])
                return best[0], best[1]
        best_area = max(candidates, key=lambda c: c[2])
        return best_area[0], best_area[1]
