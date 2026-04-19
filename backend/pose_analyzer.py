import logging
import os
import tempfile

import cv2
import numpy as np
from rtmlib import Wholebody

logger = logging.getLogger("beat_tracker")

# COCO-WholeBody indices for ankle + foot detail keypoints
FOOT_KP_INDICES = [15, 16, 17, 18, 19, 20, 21, 22]
FOOT_KP_NAMES = [
    'left_ankle', 'right_ankle',
    'left_big_toe', 'left_small_toe', 'left_heel',
    'right_big_toe', 'right_small_toe', 'right_heel',
]

TARGET_INFERENCE_FPS = 10

_wholebody = None


def _get_model():
    global _wholebody
    if _wholebody is None:
        _wholebody = Wholebody(mode='performance', backend='onnxruntime', device='mps')
    return _wholebody


def _interpolate_frames(sampled: list, total_frames: int, fps: float) -> list:
    """Fill in frames between sampled keyframes via linear interpolation."""
    if not sampled:
        return []

    result = [None] * total_frames

    for entry in sampled:
        result[entry['frame_idx']] = entry

    sampled_indices = [e['frame_idx'] for e in sampled]

    for i in range(total_frames):
        if result[i] is not None:
            continue

        # Find surrounding sampled frames
        before = [s for s in sampled_indices if s <= i]
        after = [s for s in sampled_indices if s >= i]

        if not before:
            result[i] = {**result[after[0]], 't': round(i / fps, 4)}
            continue
        if not after:
            result[i] = {**result[before[-1]], 't': round(i / fps, 4)}
            continue

        i0, i1 = before[-1], after[0]
        t = (i - i0) / (i1 - i0)
        f0, f1 = result[i0], result[i1]

        persons = []
        for p0, p1 in zip(f0['persons'], f1['persons']):
            kps = []
            for (x0, y0, s0), (x1, y1, s1) in zip(p0, p1):
                kps.append([
                    round(x0 + (x1 - x0) * t, 4),
                    round(y0 + (y1 - y0) * t, 4),
                    round(s0 + (s1 - s0) * t, 3),
                ])
            persons.append(kps)

        result[i] = {'t': round(i / fps, 4), 'persons': persons}

    return result


def analyze_pose(video_bytes: bytes) -> dict:
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as f:
        f.write(video_bytes)
        tmp_path = f.name

    try:
        model = _get_model()
        cap = cv2.VideoCapture(tmp_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        sample_every = max(1, round(fps / TARGET_INFERENCE_FPS))
        sampled = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_every == 0:
                logger.info(f"pose: {round(frame_idx / fps, 1)}s processed")
                keypoints, scores = model(frame)

                persons = []
                for person_kps, person_scores in zip(keypoints, scores):
                    foot_kps = []
                    for idx in FOOT_KP_INDICES:
                        x_px, y_px = person_kps[idx]
                        score = float(person_scores[idx])
                        foot_kps.append([
                            round(float(x_px) / width, 4),
                            round(float(y_px) / height, 4),
                            round(score, 3),
                        ])
                    persons.append(foot_kps)

                sampled.append({'frame_idx': frame_idx, 't': round(frame_idx / fps, 4), 'persons': persons})

            frame_idx += 1

        cap.release()

        frames = _interpolate_frames(sampled, frame_idx, fps)

        return {
            'fps': fps,
            'frame_count': frame_idx,
            'width': width,
            'height': height,
            'keypoint_names': FOOT_KP_NAMES,
            'frames': frames,
        }
    finally:
        os.unlink(tmp_path)
