# Beat Dance Tracker — Claude Context

## What This App Does

Personal salsa On2 practice tool. The user uploads a dance video; the app detects beats from the audio and shows a synchronized 1-8 count below the video so they can check whether their steps land on the correct beats.

## Architecture

- **Frontend**: React + Vite + Tailwind CSS (`frontend/`)
- **Backend**: FastAPI + Python (`backend/`) — beat detection (madmom + librosa) and pose estimation

## Key Files

- `frontend/src/App.jsx` — root component; owns all analysis state (beats, pose), triggers backend calls, renders waveform + controls
- `frontend/src/VideoPlayer.jsx` — video upload/player + canvas overlay that draws foot keypoints and dancer bounding boxes in real time
- `frontend/src/WaveformDisplay.jsx` — waveform + beat marker visualization
- `backend/main.py` — FastAPI routes: `/api/analyze-madmom`, `/api/analyze-librosa`, `/api/pose`, `/api/dev/test-video`
- `backend/pose_analyzer.py` — full pose pipeline: RTMW-x model, OSNet ReID, Hungarian matching, dancer identification, interpolation
- `backend/analyzer.py` — madmom + demucs audio analysis (job-based)
- `backend/jobs.py` — in-memory job store for async audio analysis

## Beat Grid Format

All beat data (hardcoded now, API response later) uses this shape:

```json
{
  "bpm": 180,
  "beats": [
    { "time": 0.334, "count": 1, "confidence": 0.9 },
    { "time": 0.667, "count": 2, "confidence": 0.88 }
  ]
}
```

`count` is always 1-8. Beat 1 starts a new 8-count phrase.

## Build Phases

1. **Done** — Video upload + player
2. **Done** — Beat counter UI (hardcoded data)
3. **Done** — FastAPI backend + real beat detection (madmom + librosa)
4. **Done** — Manual beat correction (shift, double-downbeats toggle)
5. **Done** — Foot tracking overlay (RTMW-x pose + OSNet ReID dancer identification)
6. Polish (loop region)
7. Demucs stem separation (optional, only if beat quality is poor)

## Pose API Response Format

`POST /api/pose` returns:
```json
{
  "fps": 30.0,
  "frame_count": 300,
  "width": 1920,
  "height": 1080,
  "keypoint_names": ["left_ankle", "right_ankle", "left_heel", "right_heel"],
  "frames": [
    {
      "t": 0.0,
      "persons": [
        {
          "bbox": [0.1, 0.05, 0.4, 0.95],
          "foot_kps": [[0.15, 0.9, 0.95], [0.25, 0.91, 0.93], [0.14, 0.92, 0.9], [0.24, 0.93, 0.88]]
        }
      ]
    }
  ]
}
```

- `bbox` and `foot_kps` coordinates are normalized 0–1 (relative to video width/height)
- `persons` array is always length 0–2; index 0 = dancer 1 (green), index 1 = dancer 2 (orange)
- `foot_kps` order: `[left_ankle, right_ankle, left_heel, right_heel]` — matches `FOOT_KP_INDICES = [15, 16, 19, 22]` in COCO-WholeBody

## Pose Tuning Notes

- `MATCH_THRESHOLD = 0.35` in `pose_analyzer.py` — cosine distance cutoff for dancer re-identification. At 0.6 the box jumped to background people during occlusion; 0.35 is the confirmed working value. Lower = stricter match required to draw a box.
- `CALIBRATION_SECS = 5` — how long the first phase runs to build dancer embeddings. Extend if dancers aren't clearly visible in the first 5s.

## Dependency Gotchas

- **`numpy<1.24`** — required by madmom; do not upgrade
- **torchreid import**: use `from torchreid.reid.utils import FeatureExtractor` — the top-level `torchreid.utils` path does not exist
- **torchreid extra deps**: requires `gdown` and `tensorboard` to be installed separately
- **MPS backend**: pose model runs on `device='mps'`; ReID extractor runs on `device='cpu'` (MPS doesn't support all OSNet ops)

## Salsa On2 Context

- On2 means the break step falls on beat 2 (and 6)
- An 8-count phrase is two bars of 4/4 music
- Beats 1 and 5 are the "strong" downbeats — highlighted differently in `BeatCounter.jsx`
- Beat misalignment by 4 ("flip phrase") is a common issue madmom may produce — hence the Flip Phrase correction button in Phase 5

## Python Code Style

Every Python function must have a docstring of at least 2 lines explaining **why** the function exists — not just what it does. The docstring should describe the purpose and motivation, not restate the function name.

Example:
```python
def _extract_embedding(frame_bgr, bbox):
    """Extract a normalized appearance embedding for a detected person crop.

    Used to fingerprint each person by clothing and body shape so we can
    re-identify the same dancer across frames even when tracking IDs change
    due to crossovers or occlusion.
    """
```

```

## Dev Test Loop

### Starting the servers

If the backend or frontend are not running, start them using the **Bash tool with `run_in_background: true`**, then poll until they respond:

**Backend:**
```bash
cd backend && uv run uvicorn main:app --reload 2>&1 | tee /tmp/beat-tracker.log
```
Poll `http://localhost:8000/api/dev/test-video` with curl until it responds before proceeding.

**Frontend:**
```bash
cd frontend && npm run dev
```
Poll `http://localhost:5173` with curl until it responds before proceeding.

### Running the test

After making code changes, load both test videos side by side automatically:

```
open "http://localhost:5173?dev=linda-mujer" && open -n "http://localhost:5173?dev=fast-song"
```

- `?dev=linda-mujer` — loads `linda-mujer-10-seconds.mov`, auto-enables foot tracking, runs pose analysis immediately
- `?dev=fast-song` — loads `fast-song-10-seconds.mov`, same behavior

To check for backend errors after a test run, read `/tmp/beat-tracker.log`.
