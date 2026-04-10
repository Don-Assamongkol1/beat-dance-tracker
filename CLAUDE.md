# Beat Dance Tracker — Claude Context

## What This App Does

Personal salsa On2 practice tool. The user uploads a dance video; the app detects beats from the audio and shows a synchronized 1-8 count below the video so they can check whether their steps land on the correct beats.

## Architecture

- **Frontend**: React + Vite + Tailwind CSS (`frontend/`)
- **Backend**: FastAPI + Python (`backend/`) — added in Phase 3. Uses `librosa` for beat detection (madmom was the original plan but is incompatible with Python 3.13)

The frontend is the only thing built so far. The beat counter currently uses a hardcoded beat grid (150 bpm) — it will be replaced with real data from the backend in Phase 3.

## Key Files

- `frontend/src/App.jsx` — root component, owns the hardcoded beat grid and video state
- `frontend/src/VideoPlayer.jsx` — file input + HTML5 `<video>` element
- `frontend/src/BeatCounter.jsx` — 1-8 row UI, `requestAnimationFrame` loop reading `video.currentTime`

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
3. **Next** — FastAPI backend scaffold + fake `/api/analyze` response
4. Real beat detection with `madmom`
5. Manual beat correction (shift +1/-1, flip phrase)
6. Polish (playback speed, loop region)
7. Demucs stem separation (optional, only if beat quality is poor)

## Salsa On2 Context

- On2 means the break step falls on beat 2 (and 6)
- An 8-count phrase is two bars of 4/4 music
- Beats 1 and 5 are the "strong" downbeats — highlighted differently in `BeatCounter.jsx`
- Beat misalignment by 4 ("flip phrase") is a common issue madmom may produce — hence the Flip Phrase correction button in Phase 5

## Running Locally

```bash
# Frontend
cd frontend && npm install && npm run dev

# Backend (Phase 3+)
cd backend && source venv/bin/activate && uvicorn main:app --reload
```
