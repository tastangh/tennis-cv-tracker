# Tennis CV Tracker

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![OpenCV](https://img.shields.io/badge/CV-OpenCV%20%2B%20Kalman-005A9C)
![CI](https://github.com/tastangh/tennis-cv-tracker/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/License-Unlicensed-lightgrey)

Classical computer-vision tennis match analyzer built with OpenCV and NumPy (zero deep-learning weights). Detects tennis court boundaries via CLAHE + probabilistic Hough transform (`HoughLinesP`), validates trapezoidal perspective geometry, projects player and ball coordinates onto a 2D bird's-eye court diagram (`assets/kort.png`) via homography, and tracks top/bottom players with 2D constant-velocity Kalman filters (`[x, y, vx, vy]`) over MOG2 foreground masks.

## Visual Proof

### Live Annotated Output & 2D Homography Court Radar (`tennis.mp4`)
![Tennis Tracking Snapshot](docs/assets/tennis-tracking-snapshot.png)

### Frame-by-Frame Tracking Telemetry (First 300 Frames of `tennis.mp4`)
![Tracking Telemetry](docs/assets/tracking-telemetry.png)

## System Architecture

```mermaid
flowchart LR
    A["Broadcast Video<br/>tennis.mp4"] --> B["CourtDetector<br/>CLAHE + HoughLinesP + Perspective Check"]
    B --> C["Homography & MOG2<br/>Court Mask + Top-Down Projection"]
    C --> D["MotionObjectDetector<br/>Player Merging & Ball Solidity Filter"]
    D --> E["PlayerKalmanTracker<br/>2D Constant-Velocity [x, y, vx, vy]"]
    E --> F["2D Court Radar & CLI<br/>assets/kort.png Overlay"]
```

## Repository Structure

```text
.
├── .github/workflows/ci.yml
├── assets/
│   └── kort.png                              # 2D top-down court diagram template
├── docs/assets/
│   ├── tennis-tracking-snapshot.png
│   └── tracking-telemetry.png
├── src/tennis_tracker/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── court.py
│   ├── detector.py
│   ├── kalman.py
│   └── pipeline.py
├── tests/
│   └── test_tracker.py
├── tennis.mp4                                # Sample broadcast tennis clip
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -e .
pytest -v

# Headless 300-frame benchmark with annotated snapshot output
PYTHONPATH=src python3 -m tennis_tracker.cli \
  --video tennis.mp4 \
  --sketch assets/kort.png \
  --max-frames 300 \
  --snapshot docs/assets/tennis-tracking-snapshot.png

# Interactive live window (requires desktop GUI)
PYTHONPATH=src python3 -m tennis_tracker.cli --video tennis.mp4 --show
```

## Verified Results & Benchmarks

Executed headlessly on the first `300` frames of `tennis.mp4` (`800 px` width resize, MOG2 `history=300`, `varThreshold=16`):

| Telemetry Metric | Measured Result | Rate |
| :--- | :---: | :---: |
| Valid Court Homography Lock | `300 / 300` frames | **100.0%** |
| Bottom Player Kalman Track Active | `298 / 300` frames | **99.3%** |
| Top Player Kalman Track Active | `291 / 300` frames | **97.0%** |
| Motion-Filtered Ball Detections | `153 / 300` frames | **51.0%** |

## Limitations

- **Fixed Broadcast Camera Assumption:** MOG2 background subtraction assumes a mostly stationary broadcast camera; rapid pans or close-up replays trigger the invalid-view gate (`invalid_view_threshold=5` frames) to pause tracking.
- **Fast Ball Motion Blur:** Pure contour-based ball detection (`area 8..100 px`, `solidity >= 0.75`) drops frames when the ball overlaps a player bounding box or crosses high-contrast white court lines.

## License

No `LICENSE` file is currently present in this repository. All rights remain with the author unless an open-source license is added.
