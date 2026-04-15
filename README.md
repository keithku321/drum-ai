# 🥁 DrumAI — Automatic Drum Transcription & Editor

Upload any song → AI isolates the drums → transcribes every hit → interactive editor lets you modify and export.

---

## Architecture

```
Frontend (React + TypeScript + Vite)
    │  WebSocket progress stream
    │  REST upload / score API
    ▼
Backend (FastAPI + Celery + Redis)
    ├─ Step 1: Demucs htdemucs_ft    — drum separation
    ├─ Step 2: librosa + madmom ADT  — onset detection & classification
    └─ Step 3: Formatter             — DrumScore JSON
```

---

## Quick Start (Docker — recommended)

```bash
# 1. Clone / unzip
cd drum-ai

# 2. Start all services
docker compose up --build

# 3. Open frontend (separate terminal)
cd frontend
npm install
npm run dev
# → http://localhost:5173
```

---

## Manual Setup

### Backend

```bash
cd backend

# Python 3.11+ recommended
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# Install in the right order (madmom needs numpy first)
pip install numpy==1.26.4
pip install -r requirements.txt

# Start Redis (or use Docker)
docker run -d -p 6379:6379 redis:7-alpine

# Start Celery worker (separate terminal)
celery -A celery_worker.celery_app worker --loglevel=info --concurrency=2

# Start FastAPI server
uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
cp .env.example .env.local     # adjust VITE_API_URL if needed
npm run dev
# → http://localhost:5173
```

---

## Editor Controls

| Action              | How                                          |
|---------------------|----------------------------------------------|
| Add a note          | Select ✏️ Draw tool → click on the grid       |
| Delete a note       | Select 🗑 Erase tool → click on a note        |
| Select notes        | Select ↖️ Select tool → drag a rectangle      |
| Delete selection    | Press `Delete` or `Backspace`                |
| Scroll timeline     | Mouse wheel (horizontal scroll)              |
| Change BPM          | Edit the BPM field in the toolbar            |
| Play / Pause / Stop | Transport buttons in the toolbar             |
| Export MIDI         | Toolbar → Export MIDI                        |
| Save score          | Toolbar → Save (persists to backend)         |

**Low-confidence hits** (amber overlay) are notes the AI is less certain about — check these first when cleaning up the transcription.

---

## DrumScore JSON Format

The API returns (and accepts) this schema:

```json
{
  "meta": {
    "title": "Song Name",
    "bpm": 120,
    "time_signature": [4, 4],
    "subdivisions_per_beat": 4,
    "total_bars": 16,
    "duration_sec": 32.0
  },
  "instruments": {
    "kick":  { "label": "Kick", "midi_note": 36, "color": "#E85D24" },
    "snare": { "label": "Snare", "midi_note": 38, "color": "#3B8BD4" }
  },
  "events": [
    {
      "id": "evt_a1b2c3d4",
      "instrument": "kick",
      "time_sec": 0.0,
      "bar": 1, "beat": 1, "subdivision": 1,
      "duration_sec": 0.05,
      "velocity": 110,
      "confidence": 0.97
    }
  ]
}
```

---

## API Endpoints

| Method | Path              | Description                              |
|--------|-------------------|------------------------------------------|
| POST   | `/upload`         | Upload audio → returns `task_id`         |
| GET    | `/status/{id}`    | Poll task status (no-WebSocket fallback) |
| WS     | `/ws/{id}`        | Real-time progress stream                |
| GET    | `/score/{id}`     | Retrieve DrumScore JSON                  |
| POST   | `/score/{id}`     | Save edited score from frontend          |
| GET    | `/health`         | Health check                             |

---

## Project Structure

```
drum-ai/
├── backend/
│   ├── app/
│   │   ├── main.py              FastAPI app + WebSocket
│   │   ├── tasks.py             Celery async pipeline task
│   │   ├── schemas.py           Pydantic models
│   │   └── pipeline/
│   │       ├── separator.py     Step 1 — Demucs
│   │       ├── transcriber.py   Step 2 — ADT
│   │       └── formatter.py     Step 3 — DrumScore JSON
│   ├── celery_worker.py
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── main.tsx
│   │   ├── App.tsx
│   │   ├── types/drum.ts        TypeScript interfaces
│   │   ├── services/api.ts      HTTP + WS + MIDI export
│   │   ├── hooks/
│   │   │   ├── useWebSocket.ts  Progress socket hook
│   │   │   └── usePlayback.ts   Tone.js playback hook
│   │   ├── components/
│   │   │   ├── UploadPanel.tsx
│   │   │   ├── ProgressBar.tsx
│   │   │   ├── Toolbar.tsx
│   │   │   ├── PianoRoll.tsx    Canvas-based drum editor ★
│   │   │   └── DrumEditor.tsx
│   │   └── styles/globals.css
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts
│   └── tsconfig.json
└── docker-compose.yml
```

---

## Technology Stack

| Layer          | Technology                           |
|----------------|--------------------------------------|
| Audio separation | Demucs v4 `htdemucs_ft`            |
| Beat tracking  | madmom RNNBeatProcessor              |
| Onset detection | librosa (band-pass per instrument)  |
| MIDI / format  | pretty_midi, music21                 |
| Backend API    | FastAPI + uvicorn                    |
| Task queue     | Celery + Redis                       |
| Frontend       | React 18 + TypeScript + Vite         |
| Audio playback | Tone.js 14 (Web Audio API)           |
| Drum editor    | HTML5 Canvas (custom)                |

---

## Roadmap / Improvement ideas

- [ ] Swing quantisation option
- [ ] Per-note velocity editing (drag up/down on a note)
- [ ] MusicXML / PDF sheet music export via `music21`
- [ ] Multi-track view (bass, melody overlaid on the roll)
- [ ] Fine-tune the ADT classifier with a labelled dataset (ENST-Drums, MDB-Drums)
- [ ] GPU acceleration for Demucs (set `--device cuda` in separator.py)
# Drum AI

## Benchmark

最穩的 benchmark 跑法是直接用 Docker 跑，不要依賴本機 Python 套件。

在專案根目錄執行：

```powershell
.\run-benchmark.ps1
```

如果你的 benchmark 資料集不在預設位置，可以指定：

```powershell
.\run-benchmark.ps1 -DatasetDir "C:\Users\User\Downloads\掉比AI\benchmark_dataset"
```

如果之後要跑 CRNN：

```powershell
.\run-benchmark.ps1 -Backend crnn -Checkpoint "C:\Users\User\Downloads\drum-ai\backend\checkpoints\best_model.pt"
```

結果會寫回資料集資料夾內的：

- `benchmark_results/rule/`
- `benchmark_results/crnn/`
