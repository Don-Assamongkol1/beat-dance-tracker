from dataclasses import dataclass
from enum import IntEnum

TARGET_INFERENCE_FPS = 10
CALIBRATION_SECS = 5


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

    Only used in Phase 1 (first CALIBRATION_SECS seconds). Its purpose is to accumulate
    enough observations to compute a stable average bounding box size, which is used to
    rank candidates and select the two main dancers before SAM 2 takes over tracking.
    """

    detected_person_id: int    # unique ID assigned when this person is first seen
    bounding_box: BoundingBox  # most recently observed bounding box (pixel coords)
    area_sum: float = 0.0      # sum of bounding box areas across calibration frames
    frame_count: int = 0       # number of calibration frames this person appeared in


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
