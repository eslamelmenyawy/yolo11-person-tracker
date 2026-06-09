"""
Real-time person tracking with YOLO11 + persistent IDs and motion trails.

Detects people (COCO class 0), assigns a stable ID to each person across frames
via Ultralytics' built-in tracker, draws a colour-coded bounding box, ID label and
motion trail, and overlays live inference telemetry. Writes an annotated video and
(optionally) shows a live preview window.

Usage:
    python person_tracker.py --source path/to/video.mp4 --output tracked.mp4
"""

import argparse
import time
from collections import defaultdict, deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def color_for_id(tid: int) -> tuple:
    """Stable, bright-ish BGR colour derived from a track id."""
    r = (37 * tid) % 255
    g = (17 * tid) % 255
    b = (83 * tid) % 255
    return (max(b, 60), max(g, 60), max(r, 60))  # avoid very dark colours


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLO11 person tracker with IDs and trails")
    p.add_argument("--source", required=True,
                   help="Path to the input video file")
    p.add_argument("--output", default="tracked_output.mp4",
                   help="Path to the annotated output video")
    p.add_argument("--weights", default="yolo11s.pt",
                   help="YOLO11 weights (yolo11n.pt / yolo11s.pt / yolo11m.pt ...)")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    p.add_argument("--tail", type=int, default=30, help="Trail length (points per ID)")
    p.add_argument("--tracker", default="bytetrack.yaml",
                   help="Ultralytics tracker config (bytetrack.yaml / botsort.yaml)")
    p.add_argument("--show", action="store_true", help="Show a live preview window")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {args.source}")

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    model = YOLO(args.weights).to(device)
    history = defaultdict(lambda: deque(maxlen=args.tail))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        t0 = time.time()
        results = model.track(
            rgb,
            persist=True,          # keep tracker state & IDs across frames
            device=device,
            classes=[0],           # ONLY person
            conf=args.conf,
            tracker=args.tracker,
            agnostic_nms=False,
            verbose=False,
        )
        t1 = time.time()

        res = results[0]
        infer_ms = (
            float(res.speed["inference"])
            if hasattr(res, "speed") and "inference" in res.speed
            else (t1 - t0) * 1000.0
        )

        annotated = frame.copy()

        if (res.boxes is not None) and getattr(res.boxes, "is_track", False) \
                and (res.boxes.id is not None):
            boxes_xywh = res.boxes.xywh.cpu().numpy()   # (cx, cy, w, h)
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()   # (x1, y1, x2, y2)
            ids = res.boxes.id.int().cpu().tolist()

            for (cx, cy, w, h), (x1, y1, x2, y2), tid in zip(boxes_xywh, boxes_xyxy, ids):
                color = color_for_id(tid)
                history[tid].append((int(cx), int(cy)))

                pts = np.array(history[tid], dtype=np.int32).reshape((-1, 1, 2))
                if len(pts) >= 2:
                    cv2.polylines(annotated, [pts], False, color, 2, cv2.LINE_AA)

                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(
                    annotated, f"Person ID {tid}",
                    (int(x1), max(20, int(y1) - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA,
                )

        cv2.putText(
            annotated, f"Device: {device.upper()} | Inference: {infer_ms:.1f} ms",
            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA,
        )

        out.write(annotated)
        if args.show:
            cv2.imshow("YOLO11 Person Tracking (IDs + Trails)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"\n✅ Video saved to: {args.output}")


if __name__ == "__main__":
    main()
