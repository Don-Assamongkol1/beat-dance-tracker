import logging
import os
import tempfile
from dataclasses import dataclass, field
from enum import IntEnum

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from rtmlib import Wholebody

logger = logging.getLogger("beat_tracker")


@dataclass
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates (x1, y1) top-left, (x2, y2) bottom-right.

    Keeps box geometry in named fields so call sites don't need to remember index order,
    and centralizes area calculation and normalization to avoid repeated inline arithmetic.
    """

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def normalize(self, width: int, height: int) -> "BoundingBox":
        return BoundingBox(self.x1 / width, self.y1 / height, self.x2 / width, self.y2 / height)

    def as_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]


@dataclass
class Person:
    """State accumulated for a detected person during the calibration window.

    Only used in Phase 1 (first CALIBRATION_SECS seconds). Its sole purpose is to
    accumulate enough observations to compute a stable mean appearance embedding and
    average bounding box size, which are then used in Phase 2 to re-identify dancers
    for the rest of the video.
    """

    detected_person_id: int                  # unique ID assigned when this person is first seen
    bounding_box: BoundingBox                # most recently observed bounding box (pixel coords)
    embedding: np.ndarray | None             # most recently observed OSNet appearance embedding
    area_sum: float = 0.0                    # sum of bounding box areas across calibration frames; used to rank dancers by size
    frame_count: int = 0                     # number of calibration frames this person appeared in
    weight_sum: float = 0.0                    # sum of per-frame confidence weights; used as the denominator for the weighted mean embedding
    embedding_sum: np.ndarray = field(default_factory=lambda: np.zeros(EMBEDDING_DIM))  # confidence-weighted sum of embeddings; divide by weight_sum to get mean


# We use "person" instead of the computer vision term "track" throughout this file.
# A "track" in MOT (multi-object tracking) jargon is just a persistent identity that
# links detections across frames — but "person" is clearer for this use case.

class BodyKeypointIndex(IntEnum):
    """Maps semantic body-part names to their position in the COCO-WholeBody 133-keypoint array.

    Using IntEnum so values can be used directly as array indices without casting,
    while still being readable by name throughout the pipeline.
    """
    NOSE           = 0
    LEFT_SHOULDER  = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW     = 7
    RIGHT_ELBOW    = 8
    LEFT_WRIST     = 9
    RIGHT_WRIST    = 10
    LEFT_HIP       = 11
    RIGHT_HIP      = 12
    LEFT_KNEE      = 13
    RIGHT_KNEE     = 14
    LEFT_ANKLE     = 15
    RIGHT_ANKLE    = 16
    LEFT_HEEL      = 19
    RIGHT_HEEL     = 22

# Maps each enum member to its 0-based position in the keypoints output array
# (i.e., the index you use to slice into the list returned per person)
_BODY_KEYPOINT_OUTPUT_INDEX = {member: idx for idx, member in enumerate(BodyKeypointIndex)}

# TARGET_INFERENCE_FPS = 5
TARGET_INFERENCE_FPS = 10
# TARGET_INFERENCE_FPS = 20
CALIBRATION_SECS = 5
EMBEDDING_DIM = 512  # fixed output dimension of OSNet x1_0

_wholebody = None
_reid_extractor = None


def get_model():
    """Lazy-load the RTMW-x wholebody pose estimation model.

    Cached globally so the heavy ONNX model is only loaded once per process
    rather than on every request.
    """
    global _wholebody
    if _wholebody is None:
        _wholebody = Wholebody(mode='performance', backend='onnxruntime', device='mps')
    return _wholebody



def get_reid_extractor():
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
            model_name='osnet_x1_0',
            device='cpu',
        )
    return _reid_extractor


def extract_embedding(frame_bgr, bbox):
    """Extract a normalized 512-d appearance embedding for a detected person crop.

    Used to fingerprint each person by clothing and body shape so we can
    re-identify the same dancer across frames even when tracking IDs change
    due to crossovers or occlusion. FeatureExtractor handles resizing and
    normalization internally, so we only need to pass the raw BGR crop.
    """
    x1, y1, x2, y2 = int(bbox.x1), int(bbox.y1), int(bbox.x2), int(bbox.y2)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame_bgr.shape[1], x2), min(frame_bgr.shape[0], y2)
    person_crop = frame_bgr[y1:y2, x1:x2]
    if person_crop.size == 0 or person_crop.shape[0] < 10 or person_crop.shape[1] < 10:
        return None
    embedding_tensor = get_reid_extractor()([person_crop])  # returns (1, 512) tensor
    embedding_array = embedding_tensor.squeeze(0).cpu().numpy()
    embedding_norm = np.linalg.norm(embedding_array)
    return embedding_array / embedding_norm if embedding_norm > 0 else embedding_array


def bbox_from_keypoints(all_keypoints) -> BoundingBox:
    x_coords, y_coords = all_keypoints[:, 0], all_keypoints[:, 1]
    return BoundingBox(float(x_coords.min()), float(y_coords.min()), float(x_coords.max()), float(y_coords.max()))


def intersection_over_union(box_a, box_b):
    # IoU = Intersection over Union: overlapping area divided by combined area, 0–1.
    # Used to match detections across consecutive frames — a high overlap means the
    # same person is likely in both boxes. Breaks during crossovers, fast movement,
    # or when a dancer briefly leaves frame, which is why appearance embedding takes
    # over as the primary signal in Phase 2.
    intersect_x1, intersect_y1 = max(box_a.x1, box_b.x1), max(box_a.y1, box_b.y1)
    intersect_x2, intersect_y2 = min(box_a.x2, box_b.x2), min(box_a.y2, box_b.y2)
    if intersect_x2 <= intersect_x1 or intersect_y2 <= intersect_y1:
        return 0.0
    intersection_area = (intersect_x2 - intersect_x1) * (intersect_y2 - intersect_y1)
    union_area = box_a.area + box_b.area - intersection_area
    return intersection_area / union_area


def cosine_distance(embedding_a, embedding_b):
    if embedding_a is None or embedding_b is None:
        return 1.0
    return float(1.0 - np.dot(embedding_a, embedding_b))


def match_detections(persons, detections, intersection_over_union_weight=0.6, embedding_weight=0.4):
    """Hungarian-match detections to known persons. Returns list of person IDs (or None) per detection."""
    if not persons or not detections:
        return [None] * len(detections)

    cost_matrix = np.ones((len(persons), len(detections)))
    for person_idx, person in enumerate(persons):
        for detection_idx, detection in enumerate(detections):
            intersection_over_union_distance = 1.0 - intersection_over_union(person.bounding_box, detection['bbox'])
            appearance_embedding_distance = cosine_distance(person.embedding, detection['embedding'])
            cost_matrix[person_idx, detection_idx] = (
                intersection_over_union_weight * intersection_over_union_distance
                + embedding_weight * appearance_embedding_distance
            )

    matched_person_indices, matched_detection_indices = linear_sum_assignment(cost_matrix)
    assigned_person_ids = [None] * len(detections)
    for person_idx, detection_idx in zip(matched_person_indices, matched_detection_indices):
        if cost_matrix[person_idx, detection_idx] < 0.85:
            assigned_person_ids[detection_idx] = persons[person_idx].detected_person_id
    return assigned_person_ids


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
            nearest_sampled_frame = result[sampled_frames_after[0]]
            result[current_frame_idx] = {'t': round(current_frame_idx / fps, 4), 'persons': nearest_sampled_frame['persons'], 'all_persons': nearest_sampled_frame['all_persons']}
            continue
        if not sampled_frames_after:
            nearest_sampled_frame = result[sampled_frames_before[-1]]
            result[current_frame_idx] = {'t': round(current_frame_idx / fps, 4), 'persons': nearest_sampled_frame['persons'], 'all_persons': nearest_sampled_frame['all_persons']}
            continue

        prev_sampled_frame_idx, next_sampled_frame_idx = sampled_frames_before[-1], sampled_frames_after[0]
        interpolation_alpha = (current_frame_idx - prev_sampled_frame_idx) / (next_sampled_frame_idx - prev_sampled_frame_idx)
        prev_sampled_frame, next_sampled_frame = result[prev_sampled_frame_idx], result[next_sampled_frame_idx]

        persons = []
        for prev_person, next_person in zip(prev_sampled_frame['persons'], next_sampled_frame['persons']):
            def _lerp_keypoint_list(prev_list, next_list):
                result = []
                for (x_prev, y_prev, score_prev), (x_next, y_next, score_next) in zip(prev_list, next_list):
                    result.append([
                        round(x_prev + (x_next - x_prev) * interpolation_alpha, 4),
                        round(y_prev + (y_next - y_prev) * interpolation_alpha, 4),
                        round(score_prev + (score_next - score_prev) * interpolation_alpha, 3),
                    ])
                return result

            interpolated_foot_keypoints = _lerp_keypoint_list(prev_person['foot_keypoints'], next_person['foot_keypoints'])
            interpolated_keypoints = _lerp_keypoint_list(prev_person['keypoints'], next_person['keypoints'])
            interpolated_bbox = [
                round(prev_person['bbox'][k] + (next_person['bbox'][k] - prev_person['bbox'][k]) * interpolation_alpha, 4)
                for k in range(4)
            ]
            persons.append({'bbox': interpolated_bbox, 'foot_keypoints': interpolated_foot_keypoints, 'keypoints': interpolated_keypoints})

        result[current_frame_idx] = {'t': round(current_frame_idx / fps, 4), 'persons': persons, 'all_persons': prev_sampled_frame['all_persons']}

    return result


def analyze_skeleton(video_bytes: bytes, seconds_to_analyze: float | None = None, inference_fps: float = TARGET_INFERENCE_FPS) -> dict:
    """Return pose skeletons for every detected person in the video, not just the two main dancers.

    Unlike analyze_pose, this skips the OSNet ReID pipeline entirely and uses lightweight
    IoU-only tracking to assign stable per-person IDs so colors stay consistent across frames.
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

        tracked_persons = []   # list of {'track_id': int, 'bbox': BoundingBox}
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

                # IoU-only Hungarian matching to assign stable track IDs across frames.
                # No appearance embedding is used here — position overlap alone is sufficient
                # since skeleton mode doesn't need the identity robustness that dancer re-ID requires.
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

        # Interpolate between sampled frames to produce smooth full-frame-rate output.
        # track_id is carried forward from the previous sampled frame; bbox and keypoints are lerped.
        result_frames = [None] * frame_idx
        for sampled_frame in sampled:
            result_frames[sampled_frame['frame_idx']] = sampled_frame

        sampled_frame_indices = [sampled_frame['frame_idx'] for sampled_frame in sampled]

        for current_frame_idx in range(frame_idx):
            if result_frames[current_frame_idx] is not None:
                continue

            sampled_frames_before = [s for s in sampled_frame_indices if s <= current_frame_idx]
            sampled_frames_after  = [s for s in sampled_frame_indices if s >= current_frame_idx]

            if not sampled_frames_before:
                nearest_sampled_frame = result_frames[sampled_frames_after[0]]
                result_frames[current_frame_idx] = {'t': round(current_frame_idx / fps, 4), 'persons': nearest_sampled_frame['persons']}
                continue
            if not sampled_frames_after:
                nearest_sampled_frame = result_frames[sampled_frames_before[-1]]
                result_frames[current_frame_idx] = {'t': round(current_frame_idx / fps, 4), 'persons': nearest_sampled_frame['persons']}
                continue

            prev_sampled_frame_idx = sampled_frames_before[-1]
            next_sampled_frame_idx = sampled_frames_after[0]
            interpolation_alpha = (current_frame_idx - prev_sampled_frame_idx) / (next_sampled_frame_idx - prev_sampled_frame_idx)
            prev_sampled_frame = result_frames[prev_sampled_frame_idx]
            next_sampled_frame = result_frames[next_sampled_frame_idx]

            interpolated_persons = []
            for prev_person, next_person in zip(prev_sampled_frame['persons'], next_sampled_frame['persons']):
                interpolated_bbox = [
                    round(prev_person['bbox'][k] + (next_person['bbox'][k] - prev_person['bbox'][k]) * interpolation_alpha, 4)
                    for k in range(4)
                ]
                interpolated_keypoints = []
                for (x_prev, y_prev, score_prev), (x_next, y_next, score_next) in zip(prev_person['keypoints'], next_person['keypoints']):
                    interpolated_keypoints.append([
                        round(x_prev + (x_next - x_prev) * interpolation_alpha, 4),
                        round(y_prev + (y_next - y_prev) * interpolation_alpha, 4),
                        round(score_prev + (score_next - score_prev) * interpolation_alpha, 3),
                    ])
                interpolated_foot_keypoints = []
                for (x_prev, y_prev, score_prev), (x_next, y_next, score_next) in zip(prev_person['foot_keypoints'], next_person['foot_keypoints']):
                    interpolated_foot_keypoints.append([
                        round(x_prev + (x_next - x_prev) * interpolation_alpha, 4),
                        round(y_prev + (y_next - y_prev) * interpolation_alpha, 4),
                        round(score_prev + (score_next - score_prev) * interpolation_alpha, 3),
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
        calibration_end_frame = int(CALIBRATION_SECS * fps)

        persons = []
        persons_by_id = {}
        next_id = 0
        sampled = []
        frame_idx = 0

        while True:
            frame_read_success, frame = video_capture.read()
            if not frame_read_success:
                break
            if seconds_to_analyze is not None and frame_idx / fps >= seconds_to_analyze:
                break

            if frame_idx % sample_every == 0:
                logger.info(f"pose: {round(frame_idx / fps, 1)}s processed")
                keypoints, scores = model(frame)

                detections = []
                for person_kps, person_scores in zip(keypoints, scores):
                    bbox = bbox_from_keypoints(person_kps)
                    appearance_embedding = extract_embedding(frame, bbox)
                    keypoints = []
                    for body_part in BodyKeypointIndex:
                        x_px, y_px = person_kps[body_part]
                        score = float(person_scores[body_part])
                        keypoints.append([
                            round(float(x_px) / width, 4),
                            round(float(y_px) / height, 4),
                            round(score, 3),
                        ])
                    foot_keypoints = [
                        keypoints[_BODY_KEYPOINT_OUTPUT_INDEX[BodyKeypointIndex.LEFT_ANKLE]],
                        keypoints[_BODY_KEYPOINT_OUTPUT_INDEX[BodyKeypointIndex.RIGHT_ANKLE]],
                        keypoints[_BODY_KEYPOINT_OUTPUT_INDEX[BodyKeypointIndex.LEFT_HEEL]],
                        keypoints[_BODY_KEYPOINT_OUTPUT_INDEX[BodyKeypointIndex.RIGHT_HEEL]],
                    ]
                    mean_all_keypoint_confidence = float(person_scores.mean())
                    detections.append({'bbox': bbox, 'embedding': appearance_embedding, 'foot_keypoints': foot_keypoints, 'keypoints': keypoints, 'mean_all_keypoint_confidence': mean_all_keypoint_confidence})

                assigned_ids = match_detections(persons, detections)

                frame_persons = []
                for detection_idx, detection in enumerate(detections):
                    detected_person_id = assigned_ids[detection_idx]
                    if detected_person_id is None:
                        detected_person_id = next_id
                        next_id += 1
                        person = Person(
                            detected_person_id=detected_person_id,
                            bounding_box=detection['bbox'],
                            embedding=detection['embedding'],
                        )
                        persons.append(person)
                        persons_by_id[detected_person_id] = person

                    person = persons_by_id[detected_person_id]
                    person.bounding_box = detection['bbox']
                    if detection['embedding'] is not None:
                        person.embedding = detection['embedding']

                    if frame_idx < calibration_end_frame:
                        person.area_sum += detection['bbox'].area
                        person.frame_count += 1
                        if detection['embedding'] is not None:
                            weight = detection['mean_all_keypoint_confidence']
                            person.weight_sum += weight
                            person.embedding_sum += weight * detection['embedding']

                    # Store embedding alongside bbox so Phase 2 can match by appearance
                    frame_persons.append({
                        'detected_person_id': detected_person_id,
                        'bbox': detection['bbox'],
                        'embedding': detection['embedding'],
                        'foot_keypoints': detection['foot_keypoints'],
                        'keypoints': detection['keypoints'],
                    })

                all_persons_serialized = [
                    {
                        'person_id': fp['detected_person_id'],
                        'bbox': [round(v, 4) for v in fp['bbox'].normalize(width, height).as_list()],
                    }
                    for fp in frame_persons
                ]
                sampled.append({'frame_idx': frame_idx, 't': round(frame_idx / fps, 4), 'persons': frame_persons, 'all_persons': all_persons_serialized})

            frame_idx += 1

        video_capture.release()

        # Identify the 2 main dancers: highest average bounding box area during calibration
        calibration_persons = sorted(
            [p for p in persons if p.frame_count > 0],
            key=lambda p: p.area_sum / p.frame_count,
            reverse=True,
        )
        top_two_dancers = calibration_persons[:2]
        logger.info(f"pose: identified dancer detected_person_ids {[p.detected_person_id for p in top_two_dancers]}")

        # Compute mean appearance embedding and average bbox area for each of the 2 main dancers
        dancer_mean_embeddings = []
        dancer_calibration_avg_areas = []
        for dancer in top_two_dancers:
            mean_appearance_embedding = dancer.embedding_sum / dancer.weight_sum
            embedding_norm = np.linalg.norm(mean_appearance_embedding)
            dancer_mean_embeddings.append(mean_appearance_embedding / embedding_norm if embedding_norm > 0 else mean_appearance_embedding)
            dancer_calibration_avg_areas.append(dancer.area_sum / dancer.frame_count)

        # Maximum cosine distance allowed for a detection to be accepted as a match for a known dancer.
        # Range is roughly 0–1: 0.0 = identical, ~0.1–0.2 = same person different frame, ~0.4+ = different people.
        # Lower = stricter; raise if dancers are being dropped, lower if background people are being matched.
        MAX_DANCER_EMBEDDING_DISTANCE = 0.35

        # Minimum bounding box area a detection must have, expressed as a fraction of that dancer's
        # average bbox area during calibration. Background people are smaller because they're further away —
        # this rejects them before even checking appearance. Raise to be stricter about size.
        MIN_DANCER_BBOX_AREA_AS_FRACTION_OF_CALIBRATION_AVERAGE = 0.6

        # For every frame, identify each dancer by finding the detected person whose
        # embedding is closest to that dancer's stored mean embedding.
        # This works even when detected_person_ids change due to crossovers or occlusion.
        filtered_sampled = []
        for frame_data in sampled:
            matched_dancers = []
            used_detection_indices = set()
            for dancer_idx, dancer_mean_embedding in enumerate(dancer_mean_embeddings):
                min_bbox_area = dancer_calibration_avg_areas[dancer_idx] * MIN_DANCER_BBOX_AREA_AS_FRACTION_OF_CALIBRATION_AVERAGE
                best_matching_detection_idx, best_cosine_distance = None, float('inf')
                for candidate_idx, candidate_person in enumerate(frame_data['persons']):
                    if candidate_idx in used_detection_indices:
                        continue
                    if candidate_person['bbox'].area < min_bbox_area:
                        continue
                    cosine_dist = cosine_distance(dancer_mean_embedding, candidate_person['embedding'])
                    if cosine_dist < best_cosine_distance:
                        best_cosine_distance = cosine_dist
                        best_matching_detection_idx = candidate_idx

                if best_matching_detection_idx is not None and best_cosine_distance < MAX_DANCER_EMBEDDING_DISTANCE:
                    used_detection_indices.add(best_matching_detection_idx)
                    matched_person = frame_data['persons'][best_matching_detection_idx]
                    normalized = matched_person['bbox'].normalize(width, height)
                    matched_dancers.append({
                        'bbox': [round(v, 4) for v in normalized.as_list()],
                        'foot_keypoints': matched_person['foot_keypoints'],
                        'keypoints': matched_person['keypoints'],
                    })

            filtered_sampled.append({'frame_idx': frame_data['frame_idx'], 't': frame_data['t'], 'persons': matched_dancers, 'all_persons': frame_data['all_persons']})

        frames = interpolate_frames(filtered_sampled, frame_idx, fps)

        return {
            'fps': fps,
            'frame_count': frame_idx,
            'width': width,
            'height': height,
            'keypoint_names': [member.name.lower() for member in BodyKeypointIndex],
            'frames': frames,
        }
    finally:
        os.unlink(tmp_path)
