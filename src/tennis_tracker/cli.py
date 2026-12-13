"""CLI for headless or interactive tennis court, player, and ball tracking."""

from __future__ import annotations

import argparse
from pathlib import Path

from tennis_tracker.pipeline import TennisTrackingPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tennis-tracker",
        description="OpenCV tennis court homography, Kalman player tracking, and ball detection.",
    )
    parser.add_argument("--video", type=Path, default=Path("tennis.mp4"))
    parser.add_argument("--sketch", type=Path, default=Path("assets/kort.png"))
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--snapshot", type=Path, default=None)
    parser.add_argument("--show", action="store_true", help="Display live OpenCV window")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pipe = TennisTrackingPipeline()
    summary = pipe.run(
        video_path=args.video,
        sketch_path=args.sketch,
        max_frames=args.max_frames,
        snapshot_path=args.snapshot,
        headless=not args.show,
    )
    print(
        f"Processed {summary.frames_processed} frames | "
        f"valid_court={summary.valid_court_frames} ({summary.valid_court_frames/max(summary.frames_processed,1)*100:.1f}%) | "
        f"top_player={summary.top_player_frames} | bottom_player={summary.bottom_player_frames} | "
        f"ball_detections={summary.ball_detections}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
