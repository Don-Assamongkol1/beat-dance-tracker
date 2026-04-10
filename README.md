# Beat Dance Tracker

A personal web app for practicing salsa On2 timing. Upload a dance video and see a live 1-8 beat counter below the video so you can check whether your steps land on the right beats.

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
