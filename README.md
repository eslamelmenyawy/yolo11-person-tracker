<div align="center">
  <img src="assets/se_logo.svg" alt="logo" width="110"/>

  <h1>YOLO11 Person Tracker</h1>

  <p>Real-time multi-person tracking with persistent IDs, motion trails and live inference telemetry — built on Ultralytics YOLO11 and OpenCV.</p>

  <p>
    <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-blue">
    <img alt="YOLO11" src="https://img.shields.io/badge/Ultralytics-YOLO11-purple">
    <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-4.8%2B-green">
    <img alt="License" src="https://img.shields.io/badge/License-MIT-lightgrey">
  </p>
</div>

---

## Overview

This project detects every person in a video stream (COCO class `0`), assigns each one a **stable ID that persists across frames**, and visualises their movement with a colour-coded bounding box, ID label and a fading motion trail. A live overlay reports the active device (CPU/GPU) and per-frame inference time, and the annotated stream is written to an output video.

Tracking is handled by Ultralytics' built-in tracker (ByteTrack by default), so IDs survive short occlusions and crossing paths without any extra bookkeeping.

## Features

- **Persistent multi-object tracking** — one stable ID per person across the whole clip (ByteTrack / BoT-SORT).
- **Motion trails** — a per-ID trail of the last *N* centre points, drawn with `cv2.polylines`.
- **Deterministic ID colours** — each ID maps to a stable, readable BGR colour.
- **Live telemetry** — on-frame device and inference-time readout (ms/frame).
- **GPU-aware** — runs on CUDA automatically when available, falls back to CPU.
- **Headless or windowed** — optional live preview with `--show`; otherwise runs preview-free for servers.

## Demo

> Add a sample GIF or screenshot here, e.g. `samples/demo.gif`, so the result is visible at a glance.

```
samples/demo.gif
```

## Installation

```bash
git clone https://github.com/eslamelmenyawy/yolo11-person-tracker.git
cd yolo11-person-tracker

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

YOLO11 weights (`yolo11n.pt`, `yolo11s.pt`, …) are downloaded automatically by Ultralytics on first run, so they are intentionally not committed to the repo.

## Usage

```bash
# Track people in a video file and save the annotated result
python person_tracker.py --source path/to/video.mp4 --output tracked.mp4

# Use the smaller/faster model and show a live preview window
python person_tracker.py --source path/to/video.mp4 --weights yolo11n.pt --show
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--source` | *(required)* | Path to the input video file |
| `--output` | `tracked_output.mp4` | Annotated output video path |
| `--weights` | `yolo11s.pt` | YOLO11 model weights |
| `--conf` | `0.25` | Detection confidence threshold |
| `--tail` | `30` | Trail length (centre points kept per ID) |
| `--tracker` | `bytetrack.yaml` | Ultralytics tracker config (`bytetrack.yaml` / `botsort.yaml`) |
| `--show` | off | Show a live preview window (press `q` to quit) |

A Jupyter version is available in [`notebooks/person_tracking.ipynb`](notebooks/person_tracking.ipynb).

## How it works

1. **Detect + track** — each frame is passed to `model.track(..., persist=True, classes=[0])`. `persist=True` keeps the tracker state between frames so IDs stay consistent.
2. **Maintain trails** — the box centre `(cx, cy)` for each ID is pushed into a fixed-length `deque`, giving a rolling trail of recent positions.
3. **Draw** — boxes, ID labels and trails are rendered onto a clean copy of the frame, with one stable colour per ID.
4. **Report + write** — inference time and device are overlaid, the frame is written to the output video, and optionally shown live.

## Project structure

```
yolo11-person-tracker/
├── person_tracker.py              # CLI entry point
├── requirements.txt
├── assets/
│   └── se_logo.svg
├── notebooks/
│   └── person_tracking.ipynb      # original notebook version
├── samples/                       # put demo media here
├── .gitignore
├── LICENSE
└── README.md
```

## Roadmap

- [ ] Line-crossing / region counter (in + out totals)
- [ ] Per-ID dwell time and speed estimation
- [ ] Export tracks to CSV / JSON for downstream analytics
- [ ] Optional multi-class tracking (vehicles, etc.)

## License

Released under the [MIT License](LICENSE).

---

<div align="center">
  Built by <b>Islam Ahmed</b> ·
  <a href="https://www.linkedin.com/in/islam-ahmed-00188015a/">LinkedIn</a> ·
  <a href="https://github.com/eslamelmenyawy">GitHub</a>
</div>
