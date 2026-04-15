"""
FastAPI application.
Endpoints:
  POST /upload         → receive audio, enqueue Celery task, return task_id
  GET  /status/{id}    → return cached task state (for polling fallback)
  GET  /ws/{id}        → WebSocket real-time progress stream
  POST /export/midi    → convert DrumScore JSON to MIDI and return as download
  GET  /health         → health check
"""
import json
import asyncio
import uuid
import shutil
import os
from pathlib import Path
from typing import Optional

import redis.asyncio as aioredis
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, JSONResponse

from .tasks import run_pipeline_task, REDIS_URL, WORK_DIR
from .pipeline.formatter import export_midi

app = FastAPI(
    title="Drum AI API",
    description="Upload audio → separate drums → transcribe → return DrumScore JSON",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/tmp/drum_ai_uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".aac", ".m4a"}
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload_audio(
    file: UploadFile = File(...),
    title: Optional[str] = None,
):
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported format: {ext}. Allowed: {ALLOWED_EXTENSIONS}")

    task_id = uuid.uuid4().hex
    save_path = UPLOAD_DIR / f"{task_id}{ext}"

    # Stream to disk with size check
    written = 0
    with open(save_path, "wb") as out:
        while chunk := await file.read(1024 * 256):
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                save_path.unlink(missing_ok=True)
                raise HTTPException(413, "File too large (max 200 MB)")
            out.write(chunk)

    # Dispatch to Celery worker (non-blocking)
    run_pipeline_task.delay(task_id, str(save_path), title or Path(file.filename).stem)

    return {
        "task_id":  task_id,
        "status":   "queued",
        "filename": file.filename,
    }


@app.get("/status/{task_id}")
async def get_status(task_id: str):
    """Polling fallback for environments without WebSocket support."""
    r = await aioredis.from_url(REDIS_URL, decode_responses=True)
    raw = await r.get(f"task_state:{task_id}")
    await r.aclose()
    if raw is None:
        raise HTTPException(404, "Task not found")
    return json.loads(raw)


@app.get("/score/{task_id}")
async def get_score(task_id: str):
    """Return the saved DrumScore JSON for a completed task."""
    score_path = WORK_DIR / task_id / "drum_score.json"
    if not score_path.is_file():
        raise HTTPException(404, "Score not found")
    return JSONResponse(content=json.loads(score_path.read_text()))


@app.post("/score/{task_id}")
async def save_score(task_id: str, drum_score: dict):
    """Persist an edited DrumScore JSON so the frontend can load it later."""
    work_dir = WORK_DIR / task_id
    work_dir.mkdir(parents=True, exist_ok=True)
    score_path = work_dir / "drum_score.json"
    score_path.write_text(json.dumps(drum_score, indent=2))
    return {"task_id": task_id, "status": "saved"}


@app.websocket("/ws/{task_id}")
async def websocket_progress(websocket: WebSocket, task_id: str):
    """
    Subscribe to Redis Pub/Sub channel `task:{task_id}` and
    forward every progress message to the browser.
    """
    await websocket.accept()
    r = await aioredis.from_url(REDIS_URL, decode_responses=True)

    # If the task already finished, send the cached state immediately
    cached = await r.get(f"task_state:{task_id}")
    if cached:
        await websocket.send_text(cached)
        data = json.loads(cached)
        if data.get("stage") in ("done", "error"):
            await websocket.close()
            await r.aclose()
            return

    pubsub = r.pubsub()
    await pubsub.subscribe(f"task:{task_id}")

    try:
        async for message in pubsub.listen():
            if message["type"] == "message":
                payload = message["data"]
                await websocket.send_text(payload)
                state = json.loads(payload)
                if state.get("stage") in ("done", "error"):
                    break
    except WebSocketDisconnect:
        pass
    finally:
        await pubsub.unsubscribe(f"task:{task_id}")
        await r.aclose()


@app.post("/export/midi")
async def export_midi_endpoint(drum_score: dict):
    """Accept a DrumScore JSON body, return a MIDI file download."""
    try:
        midi_bytes = export_midi(drum_score)
    except Exception as ex:
        raise HTTPException(500, str(ex))
    title = drum_score.get("meta", {}).get("title", "drum_score")
    filename = f"{title.replace(' ', '_')}.mid"
    return Response(
        content=midi_bytes,
        media_type="audio/midi",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
