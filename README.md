# Beat Dance Tracker

A personal web app for practicing salsa On2 timing. Upload a dance video and see a live 1-8 beat counter below the video so you can check whether your steps land on the right beats.

---

## Video Processing Algorithm

```
User uploads video
        |
        v
+-----------------------------------------------+
|  STEP 1: Frame Sampling                        |
|  Drop frames to target 10fps                  |
|  (every 3rd frame for 30fps video,            |
|   every 6th for 60fps)                        |
+-----------------------------------------------+
        |
        | one image per sample
        v
+-----------------------------------------------+
|  STEP 2: RTMW-x Pose Model  (expensive)       |
|  Input:  full frame image                     |
|  Output: 133 keypoints + confidence scores    |
|          for every detected person            |
+-----------------------------------------------+
        |
        | keypoints for N persons
        v
+-----------------------------------------------+
|  STEP 3: Bounding Box Derivation  (free)      |
|  min/max x and y across all 133 keypoints     |
|  gives a tight box around each person         |
+-----------------------------------------------+
        |
        | one image crop per person
        v
+-----------------------------------------------+
|  STEP 4: OSNet ReID Model  (fast, ~5ms/crop)  |
|  Input:  128x256px crop of each person        |
|  Output: 512-number fingerprint vector        |
|          encoding clothing color + texture    |
+-----------------------------------------------+
        |
        | fingerprint per person
        v
+-----------------------------------------------+
|  STEP 5: Hungarian Matching                   |
|  Combines position overlap (60%) +            |
|  fingerprint similarity (40%) to assign       |
|  stable IDs across frames                     |
+-----------------------------------------------+
        |
        | stable person IDs
        v
+-----------------------------------------------+
|  STEP 6: Dancer Identification                |
|  (first 5 seconds only)                       |
|  Rank persons by average bounding box area    |
|  Top 2 = main dancers (closest to camera)     |
|  Lock their fingerprints as targets           |
+-----------------------------------------------+
        |
        | 2 target fingerprints
        v
+-----------------------------------------------+
|  STEP 7: Filter + Extract Foot Keypoints      |
|  Keep only persons matching target prints     |
|  Extract 8 foot keypoints per dancer:         |
|  ankles, toes, heels (normalized 0-1 coords) |
+-----------------------------------------------+
        |
        | foot keypoints for 2 dancers only
        v
+-----------------------------------------------+
|  STEP 8: Interpolation                        |
|  Fill skipped frames with linearly            |
|  interpolated keypoint positions so the       |
|  overlay stays smooth at full video fps       |
+-----------------------------------------------+
        |
        v
  JSON response to frontend
  { fps, frame_count, frames: [{ t, persons: [{ bbox, foot_kps }] }] }
        |
        v
+-----------------------------------------------+
|  FRONTEND: Canvas Overlay                     |
|  RAF loop syncs to video.currentTime          |
|  Draws bounding box around each dancer        |
|  Draws colored dots on foot keypoints         |
|  (green = dancer 1, blue = dancer 2)          |
+-----------------------------------------------+
```

---

## How to Run Locally

### Prerequisites

- Node.js 18+
- Python 3.10+ (required from Phase 3 onward)

### Frontend (required for all phases)

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173) in your browser.

### Backend (required from Phase 3 onward)

```bash
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

The backend runs at [http://localhost:8000](http://localhost:8000).

---

## What's Built (Current Status)

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Video upload + HTML5 player | Done |
| 2 | Beat counter UI (hardcoded 150 bpm) | Done |
| 3 | FastAPI backend + fake beat grid | Done |
| 4 | Real beat detection with librosa (madmom incompatible with Python 3.13) | Done |
| 5 | Manual beat correction UI | Done |
| 6 | Polish (speed control, loop region) | Pending |
| 7 | Demucs stem separation (optional) | Pending |

---

## Project Structure

```
beat-dance-tracker/
├── frontend/
│   ├── src/
│   │   ├── App.jsx            # Root component, hardcoded beat grid
│   │   ├── VideoPlayer.jsx    # Video upload + HTML5 player
│   │   └── BeatCounter.jsx    # 1-8 counter row synced to video.currentTime
│   └── vite.config.js
├── backend/                   # Added in Phase 3
│   ├── main.py
│   ├── analyzer.py
│   ├── jobs.py
│   └── requirements.txt
├── CLAUDE.md
└── README.md
```
