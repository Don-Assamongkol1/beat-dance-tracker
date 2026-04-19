import logging
import os
import tempfile

import cv2
import numpy as np
from rtmlib import Wholebody

logger = logging.getLogger("beat_tracker")

# COCO-WholeBody indices for ankle + foot detail keypoints
FOOT_KP_INDICES = [15, 16, 19, 22]
FOOT_KP_NAMES = ['left_ankle', 'right_ankle', 'left_heel', 'right_heel']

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

        idx_before, idx_after = before[-1], after[0]
        alpha = (i - idx_before) / (idx_after - idx_before)
        frame_a, frame_b = result[idx_before], result[idx_after]

        persons = []
        for person_a, person_b in zip(frame_a['persons'], frame_b['persons']):
            kps = []
            for (x_a, y_a, score_a), (x_b, y_b, score_b) in zip(person_a, person_b):
                kps.append([
                    round(x_a + (x_b - x_a) * alpha, 4),
                    round(y_a + (y_b - y_a) * alpha, 4),
                    round(score_a + (score_b - score_a) * alpha, 3),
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
