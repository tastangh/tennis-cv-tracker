"""Unit and integration tests for tennis_tracker."""

from pathlib import Path

import numpy as np

from tennis_tracker.court import CourtDetector
from tennis_tracker.detector import MotionObjectDetector
from tennis_tracker.kalman import PlayerKalmanTracker
from tennis_tracker.pipeline import TennisTrackingPipeline


def test_kalman_tracker_predict_and_update() -> None:
    trk = PlayerKalmanTracker((100, 100, 40, 80), court_side="bottom")
    trk.predict()
    assert trk.age == 1 and trk.consecutive_invisible_count == 1
    trk.update((108, 102, 40, 80))
    assert trk.consecutive_invisible_count == 0
    assert trk.box == (108, 102, 40, 80)


def test_court_geometry_validator() -> None:
    det = CourtDetector()
    valid_trapezoid = np.array([[220, 120], [580, 120], [720, 420], [80, 420]], dtype=np.int32)
    invalid_rect = np.array([[100, 100], [120, 100], [120, 400], [100, 400]], dtype=np.int32)
    assert det.is_geometry_valid(valid_trapezoid) is True
    assert det.is_geometry_valid(invalid_rect) is False


def test_box_merging_combines_nearby_fragments() -> None:
    merged = MotionObjectDetector.merge_overlapping_boxes([(10, 10, 20, 20), (35, 15, 20, 20), (300, 300, 20, 20)], 30)
    assert len(merged) == 2


def test_headless_video_smoke() -> None:
    video = Path("tennis.mp4")
    if not video.exists():
        return
    summary = TennisTrackingPipeline().run(video, Path("assets/kort.png"), max_frames=60, headless=True)
    assert summary.frames_processed == 60
    assert summary.valid_court_frames > 0
