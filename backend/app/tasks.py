"""
Celery async tasks for the drum AI pipeline.
Progress is pushed to Redis as pub/sub messages so the FastAPI
WebSocket endpoint can relay them to the browser in real-time.
"""

import json
import os
import threading
import time
from pathlib import Path

import redis
from celery import Celery

from .pipeline.formatter import build_drum_score
from .pipeline.separator import get_audio_info, separate_drums
from .pipeline.transcriber import detect_bpm_and_beats, transcribe_drums

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
celery_app = Celery("drum_ai", broker=REDIS_URL, backend=REDIS_URL)
redis_client = redis.from_url(REDIS_URL, decode_responses=True)

WORK_DIR = Path(os.getenv("WORK_DIR", "/tmp/drum_ai_work"))
TRANSCRIBER_BACKEND = os.getenv("TRANSCRIBER_BACKEND", "rule").strip().lower()
CRNN_CHECKPOINT = os.getenv("CRNN_CHECKPOINT", "/backend/checkpoints/best_model.pt")
CRNN_DEVICE = os.getenv("CRNN_DEVICE", "auto")


def _push(task_id: str, stage: str, progress: int, message: str = "", data: dict | None = None):
    """Publish a progress event to Redis channel `task:{task_id}`."""
    payload = json.dumps(
        {
            "task_id": task_id,
            "stage": stage,
            "progress": progress,
            "message": message,
            "data": data,
        }
    )
    redis_client.publish(f"task:{task_id}", payload)
    redis_client.set(f"task_state:{task_id}", payload, ex=3600)


def _transcribe_events(drum_path: str):
    if TRANSCRIBER_BACKEND == "crnn":
        from .ml.infer import transcribe as transcribe_with_crnn

        bpm, _ = detect_bpm_and_beats(drum_path)
        events = transcribe_with_crnn(
            drum_path,
            bpm=bpm,
            checkpoint_path=CRNN_CHECKPOINT,
            device=CRNN_DEVICE,
        )
        return events, bpm

    return transcribe_drums(drum_path)


@celery_app.task(bind=True, name="run_pipeline")
def run_pipeline_task(self, task_id: str, audio_path: str, title: str = ""):
    work_dir = WORK_DIR / task_id
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        _push(task_id, "separating", 5, "Starting drum separation...")

        separation_result: dict[str, str] = {}
        separation_error: dict[str, Exception] = {}

        def _run_separation():
            try:
                separation_result["drum_path"] = separate_drums(audio_path, str(work_dir / "demucs"))
            except Exception as exc:  # pragma: no cover - propagated below
                separation_error["error"] = exc

        separation_thread = threading.Thread(target=_run_separation, daemon=True)
        separation_thread.start()

        started_at = time.monotonic()
        while separation_thread.is_alive():
            elapsed = int(time.monotonic() - started_at)
            progress = min(30, 5 + elapsed // 12)
            if elapsed < 60:
                message = f"Separating drums... {elapsed}s elapsed."
            else:
                minutes = elapsed // 60
                seconds = elapsed % 60
                message = (
                    f"Separating drums... {minutes}m {seconds:02d}s elapsed. "
                    "CPU mode can take several minutes."
                )
            _push(task_id, "separating", progress, message)
            separation_thread.join(timeout=8)

        if "error" in separation_error:
            raise separation_error["error"]

        drum_path = separation_result["drum_path"]
        audio_info = get_audio_info(drum_path)
        _push(task_id, "separating", 35, "Drum stem isolated.")

        _push(task_id, "transcribing", 40, "Running onset detection and drum transcription...")
        events, bpm = _transcribe_events(drum_path)
        _push(task_id, "transcribing", 80, f"Found {len(events)} drum events at {bpm:.1f} BPM.")

        _push(task_id, "formatting", 85, "Building DrumScore JSON...")
        score = build_drum_score(
            events=events,
            bpm=bpm,
            duration_sec=audio_info["duration_sec"],
            title=title or Path(audio_path).stem,
            source_file=Path(audio_path).name,
        )

        result_path = work_dir / "drum_score.json"
        result_path.write_text(json.dumps(score, indent=2))

        _push(task_id, "done", 100, "Pipeline complete!", data=score)

    except Exception as ex:
        import traceback

        _push(task_id, "error", 0, f"Pipeline error: {ex}", data={"traceback": traceback.format_exc()})
        raise
