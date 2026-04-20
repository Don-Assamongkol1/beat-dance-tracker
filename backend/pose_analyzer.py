import logging
import os
import tempfile

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from rtmlib import Wholebody

logger = logging.getLogger("beat_tracker")

# We use "person" instead of the computer vision term "track" throughout this file.
# A "track" in MOT (multi-object tracking) jargon is just a persistent identity that
# links detections across frames — but "person" is clearer for this use case.

FOOT_KP_INDICES = [15, 16, 19, 22]
FOOT_KP_NAMES = ['left_ankle', 'right_ankle', 'left_heel', 'right_heel']

TARGET_INFERENCE_FPS = 10
CALIBRATION_SECS = 5

_wholebody = None
_reid_extractor = None


def _get_model():
    """Lazy-load the RTMW-x wholebody pose estimation model.

    Cached globally so the heavy ONNX model is only loaded once per process
    rather than on every request.
    """
    global _wholebody
    if _wholebody is None:
        _wholebody = Wholebody(mode='performance', backend='onnxruntime', device='mps')
    return _wholebody


def _get_reid_extractor():
    """Lazy-load the OSNet ReID feature extractor pretrained on MSMT17.

    OSNet is trained specifically to distinguish people by appearance across
    different camera angles and lighting — unlike general image classifiers,
    its embeddings cluster 'same person' close together in vector space,
    which makes dancer re-identification across frames much more reliable.
    """
    global _reid_extractor
    if _reid_extractor is None:
        from torchreid.reid.utils import FeatureExtractor
        _reid_extractor = FeatureExtractor(
            model_name='osnet_x0_25',
            device='cpu',
        )
    return _reid_extractor


def _extract_embedding(frame_bgr, bbox):
    """Extract a normalized 512-d appearance embedding for a detected person crop.

    Used to fingerprint each person by clothing and body shape so we can
    re-identify the same dancer across frames even when tracking IDs change
    due to crossovers or occlusion. FeatureExtractor handles resizing and
    normalization internally, so we only need to pass the raw BGR crop.
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame_bgr.shape[1], x2), min(frame_bgr.shape[0], y2)
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
        return None
    feat = _get_reid_extractor()([crop])  # returns (1, 512) tensor
    feat_np = feat.squeeze(0).cpu().numpy()
    norm = np.linalg.norm(feat_np)
    return feat_np / norm if norm > 0 else feat_np


def _bbox_from_keypoints(kps_133):
    xs, ys = kps_133[:, 0], kps_133[:, 1]
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def _cosine_dist(a, b):
    if a is None or b is None:
        return 1.0
    return float(1.0 - np.dot(a, b))


def _match_detections(persons, detections, iou_w=0.6, emb_w=0.4):
    """Hungarian-match detections to known persons. Returns list of person IDs (or None) per detection."""
    if not persons or not detections:
        return [None] * len(detections)

    cost = np.ones((len(persons), len(detections)))
    for i, person in enumerate(persons):
        for j, det in enumerate(detections):
            iou_dist = 1.0 - _iou(person['bbox'], det['bbox'])
            emb_dist = _cosine_dist(person['embedding'], det['embedding'])
            cost[i, j] = iou_w * iou_dist + emb_w * emb_dist

    row_ind, col_ind = linear_sum_assignment(cost)
    assigned = [None] * len(detections)
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] < 0.85:
            assigned[c] = persons[r]['detected_person_id']
    return assigned


def _interpolate_frames(sampled: list, total_frames: int, fps: float) -> list:
    """Fill frames between sampled keyframes via linear interpolation."""
    if not sampled:
        return []

    result = [None] * total_frames
    for entry in sampled:
        result[entry['frame_idx']] = entry

    sampled_indices = [e['frame_idx'] for e in sampled]

    for i in range(total_frames):
        if result[i] is not None:
            continue

        before = [s for s in sampled_indices if s <= i]
        after = [s for s in sampled_indices if s >= i]

        if not before:
            src = result[after[0]]
            result[i] = {'t': round(i / fps, 4), 'persons': src['persons']}
            continue
        if not after:
            src = result[before[-1]]
            result[i] = {'t': round(i / fps, 4), 'persons': src['persons']}
            continue

        i0, i1 = before[-1], after[0]
        alpha = (i - i0) / (i1 - i0)
        f0, f1 = result[i0], result[i1]

        persons = []
        for p0, p1 in zip(f0['persons'], f1['persons']):
            kps = []
            for (xa, ya, sa), (xb, yb, sb) in zip(p0['foot_kps'], p1['foot_kps']):
                kps.append([
                    round(xa + (xb - xa) * alpha, 4),
                    round(ya + (yb - ya) * alpha, 4),
                    round(sa + (sb - sa) * alpha, 3),
                ])
            bbox = [round(p0['bbox'][k] + (p1['bbox'][k] - p0['bbox'][k]) * alpha, 4) for k in range(4)]
            persons.append({'bbox': bbox, 'foot_kps': kps})

        result[i] = {'t': round(i / fps, 4), 'persons': persons}

    return result


def analyze_pose(video_bytes: bytes, seconds_to_analyze: float | None = None) -> dict:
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
        calibration_end_frame = int(CALIBRATION_SECS * fps)

        persons = []
        persons_by_id = {}
        next_id = 0
        sampled = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if seconds_to_analyze is not None and frame_idx / fps >= seconds_to_analyze:
                break

            if frame_idx % sample_every == 0:
                logger.info(f"pose: {round(frame_idx / fps, 1)}s processed")
                keypoints, scores = model(frame)

                detections = []
                for person_kps, person_scores in zip(keypoints, scores):
                    bbox = _bbox_from_keypoints(person_kps)
                    emb = _extract_embedding(frame, bbox)
                    foot_kps = []
                    for idx in FOOT_KP_INDICES:
                        x_px, y_px = person_kps[idx]
                        sc = float(person_scores[idx])
                        foot_kps.append([
                            round(float(x_px) / width, 4),
                            round(float(y_px) / height, 4),
                            round(sc, 3),
                        ])
                    detections.append({'bbox': bbox, 'embedding': emb, 'foot_kps': foot_kps})

                assigned_ids = _match_detections(persons, detections)

                frame_persons = []
                for j, det in enumerate(detections):
                    detected_person_id = assigned_ids[j]
                    if detected_person_id is None:
                        detected_person_id = next_id
                        next_id += 1
                        person = {'detected_person_id': detected_person_id, 'bbox': det['bbox'], 'embedding': det['embedding'],
                                  'area_sum': 0.0, 'frame_count': 0, 'emb_sum': None}
                        persons.append(person)
                        persons_by_id[detected_person_id] = person

                    person = persons_by_id[detected_person_id]
                    person['bbox'] = det['bbox']
                    if det['embedding'] is not None:
                        person['embedding'] = det['embedding']

                    if frame_idx < calibration_end_frame:
                        bbox = det['bbox']
                        person['area_sum'] += (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                        person['frame_count'] += 1
                        if det['embedding'] is not None:
                            if person['emb_sum'] is None:
                                person['emb_sum'] = det['embedding'].copy()
                            else:
                                person['emb_sum'] += det['embedding']

                    # Store embedding alongside bbox so Phase 2 can match by appearance
                    frame_persons.append({
                        'detected_person_id': detected_person_id,
                        'bbox': det['bbox'],
                        'embedding': det['embedding'],
                        'foot_kps': det['foot_kps'],
                    })

                sampled.append({'frame_idx': frame_idx, 't': round(frame_idx / fps, 4), 'persons': frame_persons})

            frame_idx += 1

        cap.release()

        # Identify the 2 main dancers: highest average bounding box area during calibration
        calibration_persons = sorted(
            [p for p in persons if p['frame_count'] > 0],
            key=lambda p: p['area_sum'] / p['frame_count'],
            reverse=True,
        )
        top_two = calibration_persons[:2]
        logger.info(f"pose: identified dancer detected_person_ids {[p['detected_person_id'] for p in top_two]}")

        # Compute mean appearance embedding and average bbox area for each of the 2 main dancers
        target_embeddings = []
        target_avg_areas = []
        for p in top_two:
            if p['emb_sum'] is not None:
                mean_emb = p['emb_sum'] / p['frame_count']
                norm = np.linalg.norm(mean_emb)
                target_embeddings.append(mean_emb / norm if norm > 0 else mean_emb)
            else:
                target_embeddings.append(None)
            target_avg_areas.append(p['area_sum'] / p['frame_count'] if p['frame_count'] > 0 else 0.0)

        MATCH_THRESHOLD = 0.35  # cosine distance; lower = more similar; tighter = fewer false matches on occlusion
        # Reject candidates whose bbox area is less than this fraction of the dancer's calibrated average.
        # Background people are far away and much smaller — this prevents them from matching when a main dancer is occluded.
        MIN_AREA_FRACTION = 0.4

        # For every frame, identify each dancer by finding the detected person whose
        # embedding is closest to that dancer's stored mean embedding.
        # This works even when detected_person_ids change due to crossovers or occlusion.
        filtered_sampled = []
        for frame_data in sampled:
            persons_out = []
            used_indices = set()
            for dancer_idx, target_emb in enumerate(target_embeddings):
                min_area = target_avg_areas[dancer_idx] * MIN_AREA_FRACTION
                best_idx, best_dist = None, float('inf')
                for i, p in enumerate(frame_data['persons']):
                    if i in used_indices:
                        continue
                    x1, y1, x2, y2 = p['bbox']
                    if (x2 - x1) * (y2 - y1) < min_area:
                        continue
                    dist = _cosine_dist(target_emb, p['embedding'])
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = i

                if best_idx is not None and best_dist < MATCH_THRESHOLD:
                    used_indices.add(best_idx)
                    p = frame_data['persons'][best_idx]
                    x1, y1, x2, y2 = p['bbox']
                    persons_out.append({
                        'bbox': [
                            round(x1 / width, 4), round(y1 / height, 4),
                            round(x2 / width, 4), round(y2 / height, 4),
                        ],
                        'foot_kps': p['foot_kps'],
                    })

            filtered_sampled.append({'frame_idx': frame_data['frame_idx'], 't': frame_data['t'], 'persons': persons_out})

        frames = _interpolate_frames(filtered_sampled, frame_idx, fps)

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
