import asyncio
from typing import Optional

from fastapi import APIRouter, File, Form, UploadFile

import people_tracker
import pose_analyzer

router = APIRouter()


@router.post("/api/pose")
async def pose(video: UploadFile = File(...), seconds_to_analyze: Optional[float] = Form(None), inference_fps: Optional[float] = Form(None)):
    """Run RTMW-x wholebody pose estimation on a video. Returns per-frame foot keypoints."""
    video_bytes = await video.read()

    def _run():
        kwargs = {} if inference_fps is None else {"inference_fps": inference_fps}
        return pose_analyzer.analyze_pose(video_bytes, seconds_to_analyze, **kwargs)

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _run)
    return result


@router.post("/api/skeleton")
async def skeleton(video: UploadFile = File(...), seconds_to_analyze: Optional[float] = Form(None), inference_fps: Optional[float] = Form(None)):
    """Pose estimation returning skeletons for every detected person, not just the two main dancers."""
    video_bytes = await video.read()

    def _run():
        kwargs = {} if inference_fps is None else {"inference_fps": inference_fps}
        return pose_analyzer.analyze_skeleton(video_bytes, seconds_to_analyze, **kwargs)

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _run)
    return result


@router.post("/api/oc-sort")
async def track_people_route(video: UploadFile = File(...), seconds_to_analyze: Optional[float] = Form(None)):
    """YOLO person detection + OC-SORT tracking. Returns per-frame bboxes with stable track IDs."""
    video_bytes = await video.read()

    def _run():
        return people_tracker.track_people(video_bytes, seconds_to_analyze)

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _run)
    return result
