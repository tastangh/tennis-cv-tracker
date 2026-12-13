"""End-to-end headless & interactive tennis court, player, and ball tracking pipeline."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from tennis_tracker.config import CourtGeometryConfig, TrackerConfig
from tennis_tracker.court import CourtDetector
from tennis_tracker.detector import MotionObjectDetector
from tennis_tracker.kalman import PlayerKalmanTracker


@dataclass
class TrackingSummary:
    """Telemetry aggregated over a processed video segment."""

    frames_processed: int = 0
    valid_court_frames: int = 0
    ball_detections: int = 0
    top_player_frames: int = 0
    bottom_player_frames: int = 0
    court_active_series: list[int] = field(default_factory=list)
    ball_detected_series: list[int] = field(default_factory=list)
    player_count_series: list[int] = field(default_factory=list)


class TennisTrackingPipeline:
    """Runs court homography estimation, Kalman player tracking, and ball detection."""

    def __init__(
        self,
        court_config: CourtGeometryConfig | None = None,
        tracker_config: TrackerConfig | None = None,
    ) -> None:
        self.court_config = court_config or CourtGeometryConfig()
        self.tracker_config = tracker_config or TrackerConfig()
        self.court_detector = CourtDetector(self.court_config)
        self.object_detector = MotionObjectDetector(self.tracker_config)

    @staticmethod
    def _court_side(box: tuple[int, int, int, int], h_mat: np.ndarray, center_y: float) -> str | None:
        x, y, w, h = box
        pt = np.array([[[x + w / 2.0, y + h]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, h_mat)
        if out is None or out.size == 0:
            return None
        return "top" if out[0, 0, 1] < center_y else "bottom"

    def run(
        self,
        video_path: Path,
        sketch_path: Path | None = None,
        max_frames: int | None = None,
        snapshot_path: Path | None = None,
        headless: bool = True,
    ) -> TrackingSummary:
        cap = cv2.VideoCapture(str(video_path))
        ret, first = cap.read()
        if not ret:
            raise RuntimeError(f"Could not read video: {video_path}")
        scale = self.tracker_config.target_width / first.shape[1]
        target_h = int(first.shape[0] * scale)
        target_w = self.tracker_config.target_width
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        sketch_base = None
        if sketch_path and sketch_path.exists():
            sketch_base = cv2.resize(cv2.imread(str(sketch_path)), (250, 430))
        dst_sketch = np.array([[25, 35], [225, 35], [225, 395], [25, 395]], dtype=np.float32)
        dst_logic = np.array([[0, 0], [399, 0], [399, 799], [0, 799]], dtype=np.float32)

        bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=16, detectShadows=False)
        trackers: dict[str, PlayerKalmanTracker | None] = {"top": None, "bottom": None}
        last_corners: np.ndarray | None = None
        h_logic: np.ndarray | None = None
        h_sketch: np.ndarray | None = None
        invalid_cnt = 0
        last_ball: tuple[int, int] | None = None
        ball_lost = 0
        ball_trail: deque[tuple[int, int]] = deque(maxlen=10)
        best_snapshot: np.ndarray | None = None
        best_score = -1

        summary = TrackingSummary()
        while cap.isOpened():
            if max_frames is not None and summary.frames_processed >= max_frames:
                break
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (target_w, target_h))
            summary.frames_processed += 1

            y_off = int(frame.shape[0] * 0.2)
            rel = self.court_detector.detect_in_roi(frame[y_off:, :])
            geom_ok = False
            if rel is not None:
                abs_c = rel + [0, y_off]
                if self.court_detector.is_geometry_valid(abs_c):
                    geom_ok = True
                    last_corners = abs_c
                    sy = sorted(abs_c, key=lambda p: p[1])
                    top_c = sorted(sy[:2], key=lambda p: p[0])
                    bot_c = sorted(sy[2:], key=lambda p: p[0])
                    src = np.array([top_c[0], top_c[1], bot_c[1], bot_c[0]], dtype=np.float32)
                    h_logic, _ = cv2.findHomography(src, dst_logic)
                    h_sketch, _ = cv2.findHomography(src, dst_sketch)

            invalid_cnt = 0 if geom_ok else invalid_cnt + 1
            active = invalid_cnt <= self.court_config.invalid_view_threshold and last_corners is not None
            summary.court_active_series.append(1 if active else 0)

            ball_info = None
            if active and last_corners is not None and h_logic is not None:
                summary.valid_court_frames += 1
                padded = last_corners.copy()
                yi = np.argsort(padded[:, 1])
                xi = np.argsort(padded[:, 0])
                padded[yi[:2], 1] -= self.court_config.top_padding_px
                padded[xi[:2], 0] -= self.court_config.horizontal_padding_px
                padded[xi[2:], 0] += self.court_config.horizontal_padding_px
                poly = cv2.convexHull(padded)

                mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                cv2.drawContours(mask, [poly], -1, 255, -1)
                fg_raw = bg.apply(cv2.GaussianBlur(frame, (5, 5), 0), learningRate=0.005)
                fg_court = cv2.bitwise_and(fg_raw, fg_raw, mask=mask)

                for t in trackers.values():
                    if t is not None:
                        t.predict()

                y_bounds = (int(np.min(last_corners[:, 1])), int(np.max(last_corners[:, 1])))
                dets = self.object_detector.detect_players(fg_court, poly, y_bounds)
                by_side: dict[str, list[tuple[int, tuple[int, int, int, int]]]] = {"top": [], "bottom": []}
                for idx, d in enumerate(dets):
                    side = self._court_side(d, h_logic, 400.0)
                    if side in by_side:
                        by_side[side].append((idx, d))

                used: set[int] = set()
                for side, trk in trackers.items():
                    if trk is None:
                        continue
                    best_m = None
                    min_d = self.tracker_config.max_player_jump_px
                    for idx, box in by_side[side]:
                        dist = float(np.hypot(trk.box[0] - box[0], trk.box[1] - box[1]))
                        if dist < min_d:
                            min_d = dist
                            best_m = (idx, box)
                    if best_m is not None:
                        trk.update(best_m[1])
                        used.add(best_m[0])

                for side in ("top", "bottom"):
                    if trackers[side] is None:
                        avail = [(idx, b) for idx, b in by_side[side] if idx not in used]
                        if avail:
                            idx, box = max(avail, key=lambda item: item[1][2] * item[1][3])
                            trackers[side] = PlayerKalmanTracker(box, court_side=side)
                            used.add(idx)
                    elif trackers[side].consecutive_invisible_count > self.tracker_config.max_player_invisible_frames:
                        trackers[side] = None

                p_boxes = [t.box for t in trackers.values() if t is not None]
                ball_info = self.object_detector.detect_ball(
                    fg_court, last_ball, ball_lost, cv2.convexHull(last_corners), p_boxes
                )
                if ball_info is not None:
                    last_ball = ball_info[1]
                    ball_lost = 0
                    ball_trail.append(last_ball)
                    summary.ball_detections += 1
                else:
                    ball_lost += 1
                    if ball_lost > self.tracker_config.max_ball_lost_frames:
                        last_ball = None
                        ball_trail.clear()

            n_players = sum(1 for t in trackers.values() if t is not None)
            if trackers["top"] is not None:
                summary.top_player_frames += 1
            if trackers["bottom"] is not None:
                summary.bottom_player_frames += 1
            summary.ball_detected_series.append(1 if ball_info is not None else 0)
            summary.player_count_series.append(n_players)

            # Capture best annotated snapshot (preferring frame with court + 2 players + ball after warmup)
            if snapshot_path is not None and active and summary.frames_processed >= 60:
                score = n_players * 2 + (3 if ball_info is not None else 0)
                if score > best_score:
                    best_score = score
                    best_snapshot = self._render_snapshot(
                        frame, last_corners, trackers, ball_info, sketch_base, h_sketch, list(ball_trail)
                    )

            if not headless:
                disp = self._render_snapshot(
                    frame, last_corners, trackers, ball_info, sketch_base, h_sketch, list(ball_trail)
                )
                cv2.imshow("Tennis CV Tracker", disp)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        cap.release()
        if not headless:
            cv2.destroyAllWindows()
        if snapshot_path is not None and best_snapshot is not None:
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(snapshot_path), best_snapshot)
        return summary

    @staticmethod
    def _render_snapshot(
        frame: np.ndarray,
        corners: np.ndarray | None,
        trackers: dict[str, PlayerKalmanTracker | None],
        ball_info: tuple[tuple[int, int, int, int], tuple[int, int]] | None,
        sketch_base: np.ndarray | None,
        h_sketch: np.ndarray | None,
        ball_trail: list[tuple[int, int]],
    ) -> np.ndarray:
        canvas = frame.copy()
        if corners is not None:
            cv2.polylines(canvas, [cv2.convexHull(corners)], True, (0, 255, 255), 2)
        colors = {"top": (255, 0, 255), "bottom": (0, 165, 255)}
        for side, trk in trackers.items():
            if trk is not None:
                x, y, w, h = map(int, trk.box)
                cv2.rectangle(canvas, (x, y), (x + w, y + h), colors[side], 2)
                cv2.putText(canvas, f"P_{side}", (x, max(y - 6, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colors[side], 2)
        if ball_info is not None:
            cv2.circle(canvas, ball_info[1], 7, (0, 255, 0), -1)

        if sketch_base is None or h_sketch is None:
            return canvas
        sketch = sketch_base.copy()
        if ball_trail:
            pts = np.array([ball_trail], dtype=np.float32)
            t_pts = cv2.perspectiveTransform(pts, h_sketch)[0]
            for pt in t_pts:
                cv2.circle(sketch, (int(pt[0]), int(pt[1])), 4, (0, 255, 0), -1)
        for side, trk in trackers.items():
            if trk is not None:
                x, y, w, h = trk.box
                pt = cv2.perspectiveTransform(np.array([[[x + w / 2.0, y + h]]], dtype=np.float32), h_sketch)[0, 0]
                cv2.circle(sketch, (int(pt[0]), int(pt[1])), 7, colors[side], -1)
        target_h = canvas.shape[0]
        target_w = int(sketch.shape[1] * (target_h / sketch.shape[0]))
        return cv2.hconcat([canvas, cv2.resize(sketch, (target_w, target_h))])
