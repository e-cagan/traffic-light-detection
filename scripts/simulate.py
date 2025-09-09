import cv2
import csv
import os
import numpy as np
import torch
from collections import deque, Counter
from ultralytics import YOLO

# Config
VIDEO_PATH = "clip.mp4"
MODEL_PATH = "models/best.pt"  # your trained traffic-light detector
OUT_VIDEO_PATH = "clip_annotated.mp4"  # set to None if you don't want to save
DET_CSV = "detections.csv"
FRAME_CSV = "frame_status.csv"

IMG_SIZE = 640
CONF_THR = 0.15
IOU_THR = 0.60

# Smoothing: take majority over last N frame statuses (e.g., 5)
SMOOTH_WINDOW = 5

# Class-to-message and colors (BGR)
STATUS_MAP = {
    "Red":    ("STOP",  (0, 0, 255)),
    "Yellow": ("READY", (0, 255, 255)),
    "Green":  ("GO",    (0, 255, 0)),
}

# Optional class priority if multiple with similar confidence (higher wins on tie)
CLASS_PRIORITY = {"Red": 3, "Yellow": 2, "Green": 1}

# Utilities
def choose_frame_status(detections):
    """
    Pick a single status for the frame from available traffic-light detections.
    Strategy: highest confidence wins; tie → class priority (Red > Yellow > Green).
    Input: list of tuples (cls_name, conf, (x1,y1,x2,y2))
    Returns: (status_text, color, cls_name, conf) or (None, None, None, None) if no valid detection
    """
    if not detections:
        return None, None, None, None

    # Sort by confidence first, then priority
    detections_sorted = sorted(
        detections,
        key=lambda x: (x[1], CLASS_PRIORITY.get(x[0], 0)),
        reverse=True
    )
    best_cls, best_conf, _ = detections_sorted[0]
    status_text, color = STATUS_MAP[best_cls]
    return status_text, color, best_cls, float(best_conf)


def smooth_status(history_deque):
    """
    Majority vote on recent statuses (string like 'STOP', 'READY', 'GO').
    If tie or None-heavy, return most recent non-None if available.
    """
    vals = [v for v in history_deque if v is not None]
    if not vals:
        return None
    counts = Counter(vals).most_common()
    # If tie, Counter keeps insertion order by first occurrence; that's okay for our use.
    return counts[0][0]


def main():
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(MODEL_PATH, task="detect").to(device)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Optional video writer
    writer = None
    if OUT_VIDEO_PATH is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(OUT_VIDEO_PATH, fourcc, fps, (width, height))

    # Prepare CSVs
    # detections.csv: one row per detection
    with open(DET_CSV, "w", newline="") as f_det, open(FRAME_CSV, "w", newline="") as f_frame:
        det_writer = csv.writer(f_det)
        frame_writer = csv.writer(f_frame)

        det_writer.writerow(["frame_idx", "time_s", "class", "conf", "x1", "y1", "x2", "y2"])
        frame_writer.writerow(["frame_idx", "time_s", "status", "raw_class", "raw_conf"])

        status_hist = deque(maxlen=SMOOTH_WINDOW)

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Inference on the current frame
            results = model.predict(
                frame,
                imgsz=IMG_SIZE,
                conf=CONF_THR,
                iou=IOU_THR,
                device=device,
                verbose=False
            )
            res = results[0]
            annotated = res.plot()  # draw boxes + labels

            # Collect traffic-light detections for this frame
            frame_dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                cls_ids = res.boxes.cls.int().cpu().numpy()

                for (x1, y1, x2, y2), conf, cid in zip(boxes_xyxy, confs, cls_ids):
                    cls_name = model.names[int(cid)]

                    # Log every detection
                    t_sec = frame_idx / fps
                    det_writer.writerow([
                        frame_idx, f"{t_sec:.3f}", cls_name, f"{float(conf):.4f}",
                        int(x1), int(y1), int(x2), int(y2)
                    ])

                    # Only consider our three traffic-light classes for per-frame status
                    if cls_name in STATUS_MAP:
                        frame_dets.append((cls_name, float(conf), (int(x1), int(y1), int(x2), int(y2))))

            # Choose best status for this frame
            status_text, color, raw_cls, raw_conf = choose_frame_status(frame_dets)
            if status_text is not None:
                # Smooth with windowed majority vote
                status_hist.append(status_text)
                smoothed = smooth_status(status_hist)

                # Draw big status on top-left (or above best box if you prefer)
                cv2.putText(
                    annotated,
                    f"{smoothed}",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.6,
                    color,
                    4,
                    cv2.LINE_AA
                )
            else:
                # No traffic light in this frame
                status_hist.append(None)
                smoothed = None

            # Log frame-level status
            t_sec = frame_idx / fps
            frame_writer.writerow([
                frame_idx,
                f"{t_sec:.3f}",
                smoothed if smoothed is not None else "",
                raw_cls if raw_cls is not None else "",
                f"{raw_conf:.4f}" if raw_conf is not None else ""
            ])

            # Show or save
            if writer is not None:
                writer.write(annotated)

            cv2.imshow("Traffic Light Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    print(f"[OK] Detections saved to: {os.path.abspath(DET_CSV)}")
    print(f"[OK] Frame status saved to: {os.path.abspath(FRAME_CSV)}")
    if OUT_VIDEO_PATH is not None:
        print(f"[OK] Annotated video saved to: {os.path.abspath(OUT_VIDEO_PATH)}")

if __name__ == "__main__":
    main()
