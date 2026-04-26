import asyncio
import tempfile
import os
import shutil
import collections
import collections.abc
import numpy as np
import soundfile as sf
from services import jobs

# madmom compatibility patches — must run before madmom is imported anywhere.
# 1. collections.abc aliases removed from collections in Python 3.10
for _name in ('Callable', 'Iterable', 'Iterator', 'Mapping', 'MutableMapping',
              'MutableSequence', 'Sequence', 'Set'):
    if not hasattr(collections, _name):
        setattr(collections, _name, getattr(collections.abc, _name))

# 2. np.float / np.int / np.complex / np.bool aliases removed in NumPy 1.24
import numpy as _np
for _attr, _builtin in (('float', float), ('int', int), ('complex', complex), ('bool', bool)):
    if not hasattr(_np, _attr):
        setattr(_np, _attr, _builtin)


async def analyze_audio(job_id: str, audio_bytes: bytes):
    jobs.set_job_step(job_id, "separating_stems")
    try:
        loop = asyncio.get_event_loop()
        result, drums_wav = await loop.run_in_executor(None, _run_analysis, job_id, audio_bytes)
        jobs.set_job_done(job_id, result, drums_wav)
    except Exception as e:
        import traceback
        traceback.print_exc()
        jobs.set_job_error(job_id, str(e))


def _run_analysis(job_id: str, audio_bytes: bytes) -> tuple[dict, bytes]:
    tmpdir = tempfile.mkdtemp()
    try:
        # Write uploaded audio to temp WAV
        input_path = os.path.join(tmpdir, "input.wav")
        with open(input_path, "wb") as f:
            f.write(audio_bytes)

        # ── Step 1: Demucs stem separation ──────────────────────────────────
        import demucs.separate
        demucs.separate.main(["--out", tmpdir, "--mp3", "--two-stems", "drums", input_path])

        # Demucs writes to: {tmpdir}/htdemucs/input/drums.mp3
        drums_path = os.path.join(tmpdir, "htdemucs", "input", "drums.mp3")
        if not os.path.exists(drums_path):
            # Fallback: look for any drums file
            for root, _, files in os.walk(tmpdir):
                for fname in files:
                    if "drums" in fname:
                        drums_path = os.path.join(root, fname)
                        break

        # Read drums WAV bytes for frontend
        drums_wav_path = os.path.join(tmpdir, "drums.wav")
        drums_audio, sr = sf.read(drums_path)
        if drums_audio.ndim > 1:
            drums_audio = drums_audio.mean(axis=1)  # downmix to mono
        sf.write(drums_wav_path, drums_audio, sr)
        with open(drums_wav_path, "rb") as f:
            drums_wav = f.read()

        # ── Step 2: madmom downbeat detection ───────────────────────────────
        # Update step (best effort — job may not expose this mid-executor)
        _jobs_set_step(job_id, "detecting_beats")

        from madmom.features.downbeats import RNNDownBeatProcessor, DBNDownBeatTrackingProcessor
        proc = DBNDownBeatTrackingProcessor(beats_per_bar=[4], fps=100)
        act = RNNDownBeatProcessor()(drums_path)
        raw_beats = proc(act)  # [[time, beat_in_bar], ...]  beat_in_bar = 1..4

        # ── Step 3: Map to salsa 8-count ────────────────────────────────────
        beats = []
        raw_beats_out = []
        bar_number = 0
        beat_times = []

        for time, beat_in_bar in raw_beats:
            beat_in_bar = int(beat_in_bar)
            if beat_in_bar == 1:
                bar_number += 1
            phrase_half = (bar_number - 1) % 2   # 0 → counts 1-4, 1 → counts 5-8
            salsa_count = beat_in_bar + phrase_half * 4
            beat_times.append(float(time))
            beats.append({
                "time": round(float(time), 4),
                "count": salsa_count,
                "confidence": 0.9,
            })
            raw_beats_out.append({
                "time": round(float(time), 4),
                "beat_in_bar": beat_in_bar,  # 1-4, raw from madmom
            })

        # Estimate BPM from median inter-beat interval
        if len(beat_times) > 1:
            intervals = np.diff(beat_times)
            bpm = round(60.0 / float(np.median(intervals)))
        else:
            bpm = 0

        # ── Step 4: librosa beat detection on full audio ─────────────────────
        import librosa
        y, sr = librosa.load(input_path, sr=None, mono=True)
        librosa_tempo, librosa_frames = librosa.beat.beat_track(y=y, sr=sr)
        librosa_beat_times = [round(float(t), 4)
                              for t in librosa.frames_to_time(librosa_frames, sr=sr)]
        librosa_bpm = round(float(librosa_tempo))

        return {
            "bpm": bpm,
            "beats": beats,
            "raw_beats": raw_beats_out,
            "librosa_beats": librosa_beat_times,
            "librosa_bpm": librosa_bpm,
        }, drums_wav

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _jobs_set_step(job_id: str, step: str):
    """Best-effort step update from inside executor thread."""
    try:
        jobs.set_job_step(job_id, step)
    except Exception:
        pass
