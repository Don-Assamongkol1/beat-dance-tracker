import logging
import os
import tempfile

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from rtmlib import Wholebody

from pose_analyzer.models import (
    BoundingBox,
    BodyKeypointIndex,
    TARGET_INFERENCE_FPS,
    _BODY_KEYPOINT_OUTPUT_INDEX,
)

logger = logging.getLogger("beat_tracker")

_wholebody = None
_sam2_predictor = None


def get_model():
    """Lazy-load the RTMW-x wholebody pose estimation model.

    Cached globally so the heavy ONNX model is only loaded once per process
    rather than on every request.
    """
    global _wholebody
    if _wholebody is None:
        _wholebody = Wholebody(mode='performance', backend='onnxruntime', device='mps')
    return _wholebody


def get_sam2_predictor():
    """Lazy-load the SAM 2 video predictor on MPS (Apple Silicon GPU).

    PYTORCH_ENABLE_MPS_FALLBACK=1 allows the handful of ops SAM 2 uses that
    lack native MPS kernels to transparently fall back to CPU, while the bulk
    of the model runs on the M-series GPU. Cached globally since model load
    takes several seconds and the weights are large.
    """
    global _sam2_predictor
    if _sam2_predictor is None:
        # os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
        from sam2.build_sam import build_sam2_video_predictor
        checkpoint = os.path.join(os.path.dirname(__file__), '..', 'checkpoints', 'sam2.1_hiera_small.pt')
        config = "configs/sam2.1/sam2.1_hiera_s.yaml"
        _sam2_predictor = build_sam2_video_predictor(config, checkpoint, device='cpu')
        # _sam2_predictor = build_sam2_video_predictor(config, checkpoint, device='mps')
    return _sam2_predictor


def bbox_from_keypoints(all_keypoints) -> BoundingBox:
    """Derive a tight bounding box from a person's detected keypoints.

    RTMW-x does not return an explicit person bbox — the box must be inferred
    from the spatial extent of the keypoints. Used during calibration to rank
    people by apparent size before SAM 2 takes over tracking.
    """
    x_coords, y_coords = all_keypoints[:, 0], all_keypoints[:, 1]
    return BoundingBox(float(x_coords.min()), float(y_coords.min()), float(x_coords.max()), float(y_coords.max()))


def intersection_over_union(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Compute IoU between two bounding boxes for calibration-phase tracking.

    IoU-based matching is sufficient during calibration where we only need to
    accumulate area statistics — we don't need the identity robustness that
    SAM 2 provides in the main analysis phase.
    """
    intersect_x1, intersect_y1 = max(box_a.x1, box_b.x1), max(box_a.y1, box_b.y1)
    intersect_x2, intersect_y2 = min(box_a.x2, box_b.x2), min(box_a.y2, box_b.y2)
    if intersect_x2 <= intersect_x1 or intersect_y2 <= intersect_y1:
        return 0.0
    intersection_area = (intersect_x2 - intersect_x1) * (intersect_y2 - intersect_y1)
    union_area = box_a.area + box_b.area - intersection_area
    return intersection_area / union_area


def _extract_frames_to_dir(video_path: str) -> str:
    """Extract every frame from a video file to a temp directory of zero-padded JPEGs.

    SAM 2's video predictor requires frames as a sorted JPEG directory on Apple Silicon
    because the decord video-file reader has no ARM64 wheel. We reuse the cv2 VideoCapture
    that is already in the caller's process — this is the only way to feed video bytes
    to SAM 2 without a second full-read of the file via a separate library.
    """
    frame_dir = tempfile.mkdtemp(prefix="sam2_frames_")
    cap = cv2.VideoCapture(video_path)
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imwrite(os.path.join(frame_dir, f"{idx:05d}.jpg"), frame)
        idx += 1
    cap.release()
    logger.info(f"sam2: extracted {idx} frames to {frame_dir}")
    return frame_dir


def run_sam2_tracking(video_path: str, init_frame_idx: int, dancer_bboxes_px: list[BoundingBox]) -> dict:
    """Propagate SAM 2 pixel masks for each dancer across the full video.

    Initializes at the calibration-end frame (where dancers are confidently identified)
    then runs both a forward and backward pass so masks cover the entire video including
    frames before calibration ended. Returns a dict mapping frame_idx to a list of
    bool (H, W) masks, one per dancer slot; a slot is None if SAM 2 lost that dancer.
    """
    predictor = get_sam2_predictor()
    masks_by_frame: dict[int, list] = {}
    num_dancers = len(dancer_bboxes_px)

    frame_dir = _extract_frames_to_dir(video_path)

    def _add_prompts(state):
        for obj_id, bbox in enumerate(dancer_bboxes_px):
            box = np.array([bbox.x1, bbox.y1, bbox.x2, bbox.y2], dtype=np.float32)
            predictor.add_new_points_or_box(state, frame_idx=init_frame_idx, obj_id=obj_id, box=box)

    def _store_masks(frame_idx, obj_ids, mask_logits):
        binary = (mask_logits > 0.0).squeeze(1).cpu().numpy()  # (N, H, W) bool
        slots = [None] * num_dancers
        for i, obj_id in enumerate(obj_ids):
            if obj_id < num_dancers:
                slots[obj_id] = binary[i]
        masks_by_frame[frame_idx] = slots

    try:
        with torch.inference_mode():
            # Forward pass: init_frame_idx → end
            state = predictor.init_state(frame_dir)
            _add_prompts(state)
            for frame_idx, obj_ids, mask_logits in predictor.propagate_in_video(state):
                _store_masks(frame_idx, obj_ids, mask_logits)

            # Backward pass: init_frame_idx → 0 (covers calibration frames)
            predictor.reset_state(state)
            _add_prompts(state)
            for frame_idx, obj_ids, mask_logits in predictor.propagate_in_video(state, reverse=True):
                if frame_idx not in masks_by_frame:
                    _store_masks(frame_idx, obj_ids, mask_logits)
    finally:
        import shutil
        shutil.rmtree(frame_dir, ignore_errors=True)

    logger.info(f"sam2: masks generated for {len(masks_by_frame)} frames")
    return masks_by_frame


def apply_mask_and_crop(frame_bgr: np.ndarray, mask: np.ndarray) -> tuple | None:
    """Crop the frame to the tightest rectangle enclosing the dancer's SAM 2 mask.

    Zeroes out all pixels outside the mask within that crop so RTMW-x sees only
    this dancer's pixels — no background, no other dancer body parts bleeding in.
    Returns (cropped_frame, x_offset, y_offset) or None if the mask is empty.
    """
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return None
    y1 = int(np.where(rows)[0][0])
    y2 = int(np.where(rows)[0][-1]) + 1
    x1 = int(np.where(cols)[0][0])
    x2 = int(np.where(cols)[0][-1]) + 1

    crop = frame_bgr[y1:y2, x1:x2].copy()
    crop[~mask[y1:y2, x1:x2]] = 0
    return crop, x1, y1


def mask_to_normalized_bbox(mask: np.ndarray, frame_w: int, frame_h: int) -> list[float]:
    """Convert a SAM 2 pixel mask to a normalized [x1, y1, x2, y2] bounding box.

    Using the mask bounds for the output bbox rather than the keypoint-derived box
    gives a stable, consistent dancer region that doesn't shift when arms are raised.
    """
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    y1 = int(np.where(rows)[0][0])
    y2 = int(np.where(rows)[0][-1]) + 1
    x1 = int(np.where(cols)[0][0])
    x2 = int(np.where(cols)[0][-1]) + 1
    return [round(x1 / frame_w, 4), round(y1 / frame_h, 4), round(x2 / frame_w, 4), round(y2 / frame_h, 4)]


def interpolate_frames(sampled: list, total_frames: int, fps: float) -> list:
    """Fill frames between sampled keyframes via linear interpolation.

    Synthesizes smooth per-frame data from sparse 10 FPS samples so the frontend
    can render at full video frame rate without visible jumps between sample points.
    """
    if not sampled:
        return []

    result = [None] * total_frames
    for entry in sampled:
        result[entry['frame_idx']] = entry

    sampled_indices = [e['frame_idx'] for e in sampled]

    for current_frame_idx in range(total_frames):
        if result[current_frame_idx] is not None:
            continue

        sampled_frames_before = [s for s in sampled_indices if s <= current_frame_idx]
        sampled_frames_after = [s for s in sampled_indices if s >= current_frame_idx]

        if not sampled_frames_before:
            nearest = result[sampled_frames_after[0]]
            result[current_frame_idx] = {'t': round(current_frame_idx / fps, 4), 'persons': nearest['persons'], 'all_persons': nearest['all_persons']}
            continue
        if not sampled_frames_after:
            nearest = result[sampled_frames_before[-1]]
            result[current_frame_idx] = {'t': round(current_frame_idx / fps, 4), 'persons': nearest['persons'], 'all_persons': nearest['all_persons']}
            continue

        prev_idx, next_idx = sampled_frames_before[-1], sampled_frames_after[0]
        alpha = (current_frame_idx - prev_idx) / (next_idx - prev_idx)
        prev_frame, next_frame = result[prev_idx], result[next_idx]

        persons = []
        for prev_person, next_person in zip(prev_frame['persons'], next_frame['persons']):
            def _lerp(prev_list, next_list):
                out = []
                for (x_p, y_p, s_p), (x_n, y_n, s_n) in zip(prev_list, next_list):
                    out.append([
                        round(x_p + (x_n - x_p) * alpha, 4),
                        round(y_p + (y_n - y_p) * alpha, 4),
                        round(s_p + (s_n - s_p) * alpha, 3),
                    ])
                return out

            persons.append({
                'bbox': [round(prev_person['bbox'][k] + (next_person['bbox'][k] - prev_person['bbox'][k]) * alpha, 4) for k in range(4)],
                'foot_keypoints': _lerp(prev_person['foot_keypoints'], next_person['foot_keypoints']),
                'keypoints': _lerp(prev_person['keypoints'], next_person['keypoints']),
            })

        result[current_frame_idx] = {'t': round(current_frame_idx / fps, 4), 'persons': persons, 'all_persons': prev_frame['all_persons']}

    return result


def analyze_skeleton(video_bytes: bytes, seconds_to_analyze: float | None = None, inference_fps: float = TARGET_INFERENCE_FPS) -> dict:
    """Return pose skeletons for every detected person in the video, not just the two main dancers.

    Unlike analyze_pose, this skips SAM 2 entirely and uses lightweight IoU-only tracking
    to assign stable per-person IDs so colors stay consistent across frames.
    """
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as f:
        f.write(video_bytes)
        tmp_path = f.name

    try:
        model = get_model()
        video_capture = cv2.VideoCapture(tmp_path)
        fps = video_capture.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        sample_every = max(1, round(fps / inference_fps))

        tracked_persons = []
        next_track_id = 0
        sampled = []
        frame_idx = 0

        while True:
            frame_read_success, frame = video_capture.read()
            if not frame_read_success:
                break
            if seconds_to_analyze is not None and frame_idx / fps >= seconds_to_analyze:
                break

            if frame_idx % sample_every == 0:
                logger.info(f"skeleton: {round(frame_idx / fps, 1)}s processed")
                all_keypoints, all_scores = model(frame)

                detections = []
                for person_keypoints_array, person_scores_array in zip(all_keypoints, all_scores):
                    bounding_box = bbox_from_keypoints(person_keypoints_array)
                    keypoints = []
                    for body_part in BodyKeypointIndex:
                        x_px, y_px = person_keypoints_array[body_part]
                        keypoint_score = float(person_scores_array[body_part])
                        keypoints.append([
                            round(float(x_px) / width, 4),
                            round(float(y_px) / height, 4),
                            round(keypoint_score, 3),
                        ])
                    foot_keypoints = [
                        keypoints[_BODY_KEYPOINT_OUTPUT_INDEX[BodyKeypointIndex.LEFT_ANKLE]],
                        keypoints[_BODY_KEYPOINT_OUTPUT_INDEX[BodyKeypointIndex.RIGHT_ANKLE]],
                        keypoints[_BODY_KEYPOINT_OUTPUT_INDEX[BodyKeypointIndex.LEFT_HEEL]],
                        keypoints[_BODY_KEYPOINT_OUTPUT_INDEX[BodyKeypointIndex.RIGHT_HEEL]],
                    ]
                    detections.append({'bbox': bounding_box, 'keypoints': keypoints, 'foot_keypoints': foot_keypoints})

                MIN_IOU_TO_MATCH = 0.3
                detection_index_to_track_id = {}

                if tracked_persons and detections:
                    iou_cost_matrix = np.ones((len(tracked_persons), len(detections)))
                    for tracked_person_idx, tracked_person in enumerate(tracked_persons):
                        for detection_idx, detection in enumerate(detections):
                            iou_cost_matrix[tracked_person_idx, detection_idx] = (
                                1.0 - intersection_over_union(tracked_person['bbox'], detection['bbox'])
                            )
                    matched_tracked_indices, matched_detection_indices = linear_sum_assignment(iou_cost_matrix)
                    for tracked_person_idx, detection_idx in zip(matched_tracked_indices, matched_detection_indices):
                        if iou_cost_matrix[tracked_person_idx, detection_idx] < (1.0 - MIN_IOU_TO_MATCH):
                            detection_index_to_track_id[detection_idx] = tracked_persons[tracked_person_idx]['track_id']

                new_tracked_persons = []
                frame_persons = []
                for detection_idx, detection in enumerate(detections):
                    track_id = detection_index_to_track_id.get(detection_idx)
                    if track_id is None:
                        track_id = next_track_id
                        next_track_id += 1
                    new_tracked_persons.append({'track_id': track_id, 'bbox': detection['bbox']})
                    normalized_bbox = detection['bbox'].normalize(width, height)
                    frame_persons.append({
                        'track_id': track_id,
                        'bbox': [round(v, 4) for v in normalized_bbox.as_list()],
                        'keypoints': detection['keypoints'],
                        'foot_keypoints': detection['foot_keypoints'],
                    })

                tracked_persons = new_tracked_persons
                sampled.append({'frame_idx': frame_idx, 't': round(frame_idx / fps, 4), 'persons': frame_persons})

            frame_idx += 1

        video_capture.release()

        result_frames = [None] * frame_idx
        for sampled_frame in sampled:
            result_frames[sampled_frame['frame_idx']] = sampled_frame

        sampled_frame_indices = [sf['frame_idx'] for sf in sampled]

        for current_frame_idx in range(frame_idx):
            if result_frames[current_frame_idx] is not None:
                continue

            sampled_frames_before = [s for s in sampled_frame_indices if s <= current_frame_idx]
            sampled_frames_after  = [s for s in sampled_frame_indices if s >= current_frame_idx]

            if not sampled_frames_before:
                nearest = result_frames[sampled_frames_after[0]]
                result_frames[current_frame_idx] = {'t': round(current_frame_idx / fps, 4), 'persons': nearest['persons']}
                continue
            if not sampled_frames_after:
                nearest = result_frames[sampled_frames_before[-1]]
                result_frames[current_frame_idx] = {'t': round(current_frame_idx / fps, 4), 'persons': nearest['persons']}
                continue

            prev_idx = sampled_frames_before[-1]
            next_idx = sampled_frames_after[0]
            alpha = (current_frame_idx - prev_idx) / (next_idx - prev_idx)
            prev_frame = result_frames[prev_idx]
            next_frame = result_frames[next_idx]

            interpolated_persons = []
            for prev_person, next_person in zip(prev_frame['persons'], next_frame['persons']):
                interpolated_bbox = [
                    round(prev_person['bbox'][k] + (next_person['bbox'][k] - prev_person['bbox'][k]) * alpha, 4)
                    for k in range(4)
                ]
                interpolated_keypoints = []
                for (x_p, y_p, s_p), (x_n, y_n, s_n) in zip(prev_person['keypoints'], next_person['keypoints']):
                    interpolated_keypoints.append([
                        round(x_p + (x_n - x_p) * alpha, 4),
                        round(y_p + (y_n - y_p) * alpha, 4),
                        round(s_p + (s_n - s_p) * alpha, 3),
                    ])
                interpolated_foot_keypoints = []
                for (x_p, y_p, s_p), (x_n, y_n, s_n) in zip(prev_person['foot_keypoints'], next_person['foot_keypoints']):
                    interpolated_foot_keypoints.append([
                        round(x_p + (x_n - x_p) * alpha, 4),
                        round(y_p + (y_n - y_p) * alpha, 4),
                        round(s_p + (s_n - s_p) * alpha, 3),
                    ])
                interpolated_persons.append({
                    'track_id': prev_person['track_id'],
                    'bbox': interpolated_bbox,
                    'keypoints': interpolated_keypoints,
                    'foot_keypoints': interpolated_foot_keypoints,
                })

            result_frames[current_frame_idx] = {'t': round(current_frame_idx / fps, 4), 'persons': interpolated_persons}

        return {
            'fps': fps,
            'frame_count': frame_idx,
            'width': width,
            'height': height,
            'keypoint_names': [member.name.lower() for member in BodyKeypointIndex],
            'frames': result_frames,
        }
    finally:
        os.unlink(tmp_path)


def analyze_pose(video_bytes: bytes, seconds_to_analyze: float | None = None, inference_fps: float = TARGET_INFERENCE_FPS) -> dict:
    """Three-phase dancer tracking: first-frame detection → SAM 2 mask propagation → masked pose estimation.

    Phase 1 runs RTMW-x on the first frame only and picks the two largest detected people as the dancers.
    Phase 2 initializes SAM 2 with those bounding boxes at frame 0 and propagates pixel masks forward
    across the full video. Phase 3 runs RTMW-x on each dancer's masked crop independently, so keypoints
    can never bleed between dancers or background.
    """
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as f:
        f.write(video_bytes)
        tmp_path = f.name

    try:
        model = get_model()
        cap = cv2.VideoCapture(tmp_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        sample_every = max(1, round(fps / inference_fps))

        # ── Phase 1: Pick dancers from first frame ────────────────────────────
        ok, first_frame = cap.read()
        if not ok:
            cap.release()
            return {'fps': fps, 'frame_count': total_frame_count, 'width': width, 'height': height,
                    'keypoint_names': [m.name.lower() for m in BodyKeypointIndex], 'frames': []}

        all_kps, _ = model(first_frame)
        if not all_kps:
            logger.warning("pose: no people detected in first frame")
            cap.release()
            return {'fps': fps, 'frame_count': total_frame_count, 'width': width, 'height': height,
                    'keypoint_names': [m.name.lower() for m in BodyKeypointIndex], 'frames': []}

        dancer_init_bboxes = sorted(
            [bbox_from_keypoints(kps) for kps in all_kps],
            key=lambda b: b.area,
            reverse=True,
        )[:2]
        logger.info(f"pose: identified {len(dancer_init_bboxes)} dancer(s) from first frame, initializing SAM 2 at frame 0")

        # ── Phase 2: SAM 2 mask propagation ───────────────────────────────────
        sam2_masks = run_sam2_tracking(tmp_path, 0, dancer_init_bboxes)

        # ── Phase 3: Masked pose estimation ───────────────────────────────────
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_idx = 0
        sampled = []

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if seconds_to_analyze is not None and frame_idx / fps >= seconds_to_analyze:
                break

            if frame_idx % sample_every == 0:
                logger.info(f"pose main: {round(frame_idx / fps, 1)}s")
                frame_masks = sam2_masks.get(frame_idx, [None] * len(dancer_init_bboxes))
                persons_out = []

                for mask in frame_masks:
                    if mask is None:
                        continue

                    crop_result = apply_mask_and_crop(frame, mask)
                    if crop_result is None:
                        continue
                    crop, x_off, y_off = crop_result

                    crop_kps, crop_scores = model(crop)
                    if len(crop_kps) == 0:
                        continue

                    # If RTMW-x found multiple people in the crop (unlikely with masking),
                    # take the detection with the largest bounding box.
                    if len(crop_kps) > 1:
                        best_i = max(range(len(crop_kps)), key=lambda i: bbox_from_keypoints(crop_kps[i]).area)
                    else:
                        best_i = 0

                    kps = crop_kps[best_i]
                    sc  = crop_scores[best_i]

                    norm_kps = []
                    for body_part in BodyKeypointIndex:
                        x_px, y_px = kps[body_part]
                        norm_kps.append([
                            round((float(x_px) + x_off) / width, 4),
                            round((float(y_px) + y_off) / height, 4),
                            round(float(sc[body_part]), 3),
                        ])

                    foot_kps = [
                        norm_kps[_BODY_KEYPOINT_OUTPUT_INDEX[BodyKeypointIndex.LEFT_ANKLE]],
                        norm_kps[_BODY_KEYPOINT_OUTPUT_INDEX[BodyKeypointIndex.RIGHT_ANKLE]],
                        norm_kps[_BODY_KEYPOINT_OUTPUT_INDEX[BodyKeypointIndex.LEFT_HEEL]],
                        norm_kps[_BODY_KEYPOINT_OUTPUT_INDEX[BodyKeypointIndex.RIGHT_HEEL]],
                    ]

                    persons_out.append({
                        'bbox': mask_to_normalized_bbox(mask, width, height),
                        'keypoints': norm_kps,
                        'foot_keypoints': foot_kps,
                    })

                sampled.append({
                    'frame_idx': frame_idx,
                    't': round(frame_idx / fps, 4),
                    'persons': persons_out,
                    'all_persons': [],
                })

            frame_idx += 1

        cap.release()

        frames = interpolate_frames(sampled, frame_idx, fps)
        return {
            'fps': fps,
            'frame_count': frame_idx,
            'width': width,
            'height': height,
            'keypoint_names': [m.name.lower() for m in BodyKeypointIndex],
            'frames': frames,
        }
    finally:
        os.unlink(tmp_path)
