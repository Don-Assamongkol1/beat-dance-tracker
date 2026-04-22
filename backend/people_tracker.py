"""
YOLO + OC-SORT person tracking pipeline.

Replaces the RTMW-x pose approach when foot keypoints aren't needed.
YOLO is 10–20× faster per frame than wholebody pose estimation, and
OC-SORT's Kalman filter gives stable track IDs without a calibration window.
"""

import tempfile
import os
import numpy as np
import cv2

_yolo_model = None


def get_yolo():
    """Return a cached YOLO model instance, loading it on first call.

    Lazy-loading avoids paying the import cost on every request and lets the
    module be imported without triggering a GPU/model download at startup.
    """
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        _yolo_model = YOLO('yolov8n.pt')
    return _yolo_model


def track_people(video_bytes: bytes, seconds_to_analyze: float | None = None) -> dict:
    """Run YOLO detection + OC-SORT tracking on every frame of the video.

    Returns normalized per-frame bboxes with stable track IDs so the frontend
    can color-code each person consistently across the full clip without needing
    a calibration window or hand-rolled Hungarian matching.
    """
    from boxmot.trackers.ocsort.ocsort import OcSort

    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as f:
        f.write(video_bytes)
        tmp_path = f.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        max_frames = total_frames
        if seconds_to_analyze is not None:
            max_frames = min(total_frames, int(seconds_to_analyze * fps))

        model = get_yolo()
        # Fresh tracker per call — OcSort is stateful and must not be shared across requests
        tracker = OcSort(det_thresh=0.3, max_age=30, min_hits=2, iou_threshold=0.3)

        frames_list = []
        frame_idx = 0

        while frame_idx < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame, classes=[0], verbose=False, device='mps')

            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                conf = boxes.conf.cpu().numpy().reshape(-1, 1)
                cls = boxes.cls.cpu().numpy().reshape(-1, 1)
                dets = np.hstack([xyxy, conf, cls]).astype(float)
            else:
                dets = np.empty((0, 6))

            tracks = tracker.update(dets, frame)  # shape (M, 8): x1,y1,x2,y2,track_id,conf,cls,det_idx

            persons = []
            for track in tracks:
                x1, y1, x2, y2, track_id = track[0], track[1], track[2], track[3], int(track[4])
                persons.append({
                    'track_id': track_id,
                    'bbox': [
                        round(x1 / width, 4),
                        round(y1 / height, 4),
                        round(x2 / width, 4),
                        round(y2 / height, 4),
                    ],
                    'foot_keypoints': [],
                })

            frames_list.append({'t': round(frame_idx / fps, 4), 'persons': persons})
            frame_idx += 1

        cap.release()

        return {
            'fps': fps,
            'frame_count': frame_idx,
            'width': width,
            'height': height,
            'frames': frames_list,
        }
    finally:
        os.unlink(tmp_path)
