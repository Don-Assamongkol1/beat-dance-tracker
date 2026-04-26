from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

TARGET_INFERENCE_FPS = 10
CALIBRATION_SECS = 5
EMBEDDING_DIM = 512  # fixed output dimension of OSNet x1_0
MIN_DANCER_BBOX_HEIGHT_FRACTION = 0.75
# Cosine distance cutoff for dancer re-identification. At 0.6 the box jumped to background
# people during occlusion; 0.35 is the confirmed working value. Lower = stricter.
MAX_DANCER_EMBEDDING_DISTANCE = 0.35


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
    area_sum: float = 0.0                    # sum of bounding box areas across calibration frames
    height_sum: float = 0.0                  # sum of shoulder-to-ankle heights (normalized 0–1)
    frame_count: int = 0                     # number of calibration frames this person appeared in
    weight_sum: float = 0.0                  # sum of per-frame confidence weights
    embedding_sum: np.ndarray = field(default_factory=lambda: np.zeros(EMBEDDING_DIM))


@dataclass
class DancerProfile:
    """Stable identity fingerprint for one dancer, derived from the calibration window.

    Built once after Phase 1 closes; used in Phase 2 to match each dancer to detected
    people frame-by-frame, independent of how tracking IDs shift over time.
    """

    mean_embedding: np.ndarray       # L2-normalized mean OSNet embedding across calibration frames
    calibration_avg_height: float    # average shoulder-to-ankle height during calibration; used for height gate


# We use "person" instead of the computer vision term "track" throughout this package.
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
