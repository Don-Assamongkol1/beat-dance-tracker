import asyncio
import io
import logging
import tempfile
import os
import time
from typing import Optional
from fastapi import FastAPI, Form, Request, UploadFile, File, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import jobs
import audio_analyzer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("beat_tracker")

app = FastAPI()


@app.middleware("http")
async def log_requests(request: Request, call_next):
    logger.info(f"→ {request.method} {request.url.path}")
    start = time.time()
    response = await call_next(request)
    elapsed = (time.time() - start) * 1000
    logger.info(f"← {request.method} {request.url.path} {response.status_code} ({elapsed:.0f}ms)")
    return response

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:5174"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/analyze")
async def analyze(audio: UploadFile = File(...)):
    audio_bytes = await audio.read()
    job_id = jobs.create_job()
    asyncio.create_task(audio_analyzer.analyze_audio(job_id, audio_bytes))
    return {"jobId": job_id}


@app.get("/api/status/{job_id}")
async def status(job_id: str):
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"status": job["status"], "step": job.get("step")}


@app.get("/api/result/{job_id}")
async def result(job_id: str):
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "done":
        raise HTTPException(status_code=400, detail="Job not done yet")
    return job["result"]


@app.get("/api/drums/{job_id}")
async def drums(job_id: str):
    wav_bytes = jobs.get_drums(job_id)
    if not wav_bytes:
        raise HTTPException(status_code=404, detail="Drums stem not found")
    return Response(content=wav_bytes, media_type="audio/wav")


@app.post("/api/analyze-librosa")
async def analyze_librosa(audio: UploadFile = File(...)):
    """Lightweight endpoint: librosa beat detection only, no demucs/madmom."""
    import librosa
    import numpy as np

    audio_bytes = await audio.read()

    def _run():
        # Write to a temp file so librosa can read it
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name
        try:
            y, sr = librosa.load(tmp_path, sr=None, mono=True)
            tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
            beat_times = [round(float(t), 4)
                          for t in librosa.frames_to_time(beat_frames, sr=sr)]
            return {
                "bpm": round(float(tempo.flat[0])),
                "beats": beat_times,
            }
        finally:
            os.unlink(tmp_path)

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _run)
    return result


@app.post("/api/analyze-madmom")
async def analyze_madmom(audio: UploadFile = File(...)):
    """Madmom neural beat + downbeat tracker. Returns beats and native downbeats."""
    import numpy as np
    audio_bytes = await audio.read()

    beats_per_bar = 8

    def _run():
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name
        try:
            from madmom.features.downbeats import RNNDownBeatProcessor, DBNDownBeatTrackingProcessor
            proc = DBNDownBeatTrackingProcessor(beats_per_bar=[beats_per_bar], fps=100)
            act = RNNDownBeatProcessor()(tmp_path)
            raw = proc(act)  # [[time, beat_in_bar], ...]  beat_in_bar = 1..8
            beats = [round(float(t), 4) for t, _ in raw]
            downbeats = [round(float(t), 4) for t, b in raw if int(b) == 1]
            if len(beats) > 1:
                bpm = round(60.0 / float(np.median(np.diff(beats))))
            else:
                bpm = 0
            return {"beats": beats, "downbeats": downbeats, "bpm": bpm}
        finally:
            os.unlink(tmp_path)

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _run)
    return result


@app.post("/api/pose")
async def pose(video: UploadFile = File(...), seconds_to_analyze: Optional[float] = Form(None), inference_fps: Optional[float] = Form(None)):
    """Run RTMW-x wholebody pose estimation on a video. Returns per-frame foot keypoints."""
    video_bytes = await video.read()

    def _run():
        import pose_analyzer
        kwargs = {} if inference_fps is None else {"inference_fps": inference_fps}
        return pose_analyzer.analyze_pose(video_bytes, seconds_to_analyze, **kwargs)

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _run)
    return result


@app.post("/api/skeleton")
async def skeleton(video: UploadFile = File(...), seconds_to_analyze: Optional[float] = Form(None), inference_fps: Optional[float] = Form(None)):
    """Pose estimation returning skeletons for every detected person, not just the two main dancers."""
    video_bytes = await video.read()

    def _run():
        import pose_analyzer
        kwargs = {} if inference_fps is None else {"inference_fps": inference_fps}
        return pose_analyzer.analyze_skeleton(video_bytes, seconds_to_analyze, **kwargs)

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _run)
    return result


@app.post("/api/oc-sort")
async def track_people_route(video: UploadFile = File(...), seconds_to_analyze: Optional[float] = Form(None)):
    """YOLO person detection + OC-SORT tracking. Returns per-frame bboxes with stable track IDs."""
    video_bytes = await video.read()

    def _run():
        import people_tracker
        return people_tracker.track_people(video_bytes, seconds_to_analyze)

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _run)
    return result


@app.get("/api/dev/{name}")
async def dev_video(name: str):
    """Serve any video from test-data/ by stem name, without needing a hardcoded route per file.

    Matches the first file in test-data/ whose stem equals {name}, so adding a
    new test clip is as simple as dropping it in the folder.
    """
    import pathlib
    from fastapi.responses import FileResponse
    test_data = pathlib.Path(__file__).parent.parent / "test-data"
    matches = [f for f in test_data.iterdir() if f.stem == name and f.is_file()]
    if not matches:
        raise HTTPException(status_code=404, detail=f"{name} not found in test-data/")
    return FileResponse(str(matches[0]), media_type="video/mp4")


class CorrectBody(BaseModel):
    shift: int


@app.post("/api/correct/{job_id}")
async def correct(job_id: str, body: CorrectBody):
    updated = jobs.apply_shift(job_id, body.shift)
    if updated is None:
        raise HTTPException(status_code=404, detail="Job not found or not done")
    return updated
