"""
tasks.py — Celery task that runs the full ADT pipeline.

Pipeline:
  1. separator.separate()    — Demucs drum stem isolation
  2. transcriber.transcribe() — onset detection + classification
  3. formatter.build_score() — DrumScore JSON construction
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from celery import Celery
from celery.utils.log import get_task_logger

from app.pipeline.separator import separate
from app.pipeline.transcriber import transcribe
from app.pipeline.formatter import build_score

logger = get_task_logger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
WORK_DIR = os.getenv("WORK_DIR", "/tmp/work")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "/tmp/uploads")

celery_app = Celery("drum_ai", broker=REDIS_URL, backend=REDIS_URL)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    result_expires=3600,
    worker_prefetch_multiplier=1,   # Important: audio tasks are CPU-heavy
)


@celery_app.task(bind=True, name="tasks.run_pipeline",
                 max_retries=1, soft_time_limit=600)
def run_pipeline(self, task_id: str, audio_path: str, title: str = "Untitled"):
    """
    Full drum transcription pipeline.

    Sends WebSocket-style state updates via the Celery result backend so
    the FastAPI server can stream progress to the frontend.
    """
    work_dir = Path(WORK_DIR) / task_id
    work_dir.mkdir(parents=True, exist_ok=True)
    score_path = work_dir / "score.json"

    def _update(step: str, pct: int, message: str):
        self.update_state(
            state="PROGRESS",
            meta={"step": step, "progress": pct, "message": message},
        )
        logger.info("[%s] %s – %d%%", task_id, message, pct)

    try:
        # ── Step 1: Separation ────────────────────────────────────────────────
        _update("separation", 5, "Isolating drum stem with Demucs …")
        drum_stem = separate(audio_path, str(work_dir))
        _update("separation", 35, "Drum stem ready.")

        # ── Step 2: Transcription ─────────────────────────────────────────────
        _update("transcription", 40, "Detecting and classifying drum hits …")
        events = transcribe(drum_stem)
        _update("transcription", 75, f"Found {len(events)} drum events.")

        # ── Step 3: Format ────────────────────────────────────────────────────
        _update("formatting", 80, "Building score …")
        score = build_score(events, drum_stem, title=title)
        _update("formatting", 90, "Score built.")

        # ── Persist ───────────────────────────────────────────────────────────
        score_path.write_text(json.dumps(score, indent=2))
        _update("done", 100, "Transcription complete.")

        return {
            "status": "done",
            "score_path": str(score_path),
            "event_count": len(events),
        }

    except Exception as exc:
        logger.exception("Pipeline failed for task %s", task_id)
        self.update_state(
            state="FAILURE",
            meta={"step": "error", "progress": 0, "message": str(exc)},
        )
        raise
