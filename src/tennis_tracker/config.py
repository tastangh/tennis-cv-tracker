"""Configuration dataclasses for court detection and object tracking."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CourtGeometryConfig:
    """Perspective and geometric validation bounds for tennis court corners."""

    top_bottom_ratio_range: tuple[float, float] = (0.3, 0.98)
    aspect_ratio_range: tuple[float, float] = (1.0, 2.5)
    vertical_line_angle_range: tuple[float, float] = (60.0, 120.0)
    side_height_ratio_range: tuple[float, float] = (0.75, 1.25)
    invalid_view_threshold: int = 5
    top_padding_px: int = 30
    horizontal_padding_px: int = 20


@dataclass(frozen=True)
class TrackerConfig:
    """Video resize, player tracking, and ball contour filter thresholds."""

    target_width: int = 800
    max_player_jump_px: float = 150.0
    max_player_invisible_frames: int = 25
    max_player_height_top: int = 120
    max_player_height_bottom: int = 280
    min_player_area: int = 300
    min_ball_area: float = 8.0
    max_ball_area: float = 100.0
    ball_min_wh: int = 3
    ball_max_wh: int = 25
    ball_min_solidity: float = 0.75
    max_ball_lost_frames: int = 10
    max_ball_jump_px: float = 80.0
    ball_search_padding: int = 50
