import asyncio
import os
import tempfile

from fastapi import APIRouter, File, HTTPException, Response, UploadFile
from pydantic import BaseModel

import audio_analyzer
from services import jobs

router = APIRouter()


@router.post("/api/analyze")
async def analyze(audio: UploadFile = File(...)):
    audio_bytes = await audio.read()
    job_id = jobs.create_job()
    asyncio.create_task(audio_analyzer.analyze_audio(job_id, audio_bytes))
    return {"jobId": job_id}


@router.get("/api/status/{job_id}")
async def status(job_id: str):
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"status": job["status"], "step": job.get("step")}


@router.get("/api/result/{job_id}")
async def result(job_id: str):
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "done":
        raise HTTPException(status_code=400, detail="Job not done yet")
    return job["result"]


@router.get("/api/drums/{job_id}")
async def drums(job_id: str):
    wav_bytes = jobs.get_drums(job_id)
    if not wav_bytes:
        raise HTTPException(status_code=404, detail="Drums stem not found")
    return Response(content=wav_bytes, media_type="audio/wav")


@router.post("/api/analyze-librosa")
async def analyze_librosa(audio: UploadFile = File(...)):
    """Lightweight endpoint: librosa beat detection only, no demucs/madmom."""
    import librosa

    audio_bytes = await audio.read()

    def _run():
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


@router.post("/api/analyze-madmom")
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


class CorrectBody(BaseModel):
    shift: int


@router.post("/api/correct/{job_id}")
async def correct(job_id: str, body: CorrectBody):
    updated = jobs.apply_shift(job_id, body.shift)
    if updated is None:
        raise HTTPException(status_code=404, detail="Job not found or not done")
    return updated
