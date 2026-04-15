"""
formatter.py — Step 3: Convert raw DrumEvents → DrumScore JSON

Handles:
  - BPM / beat grid estimation from event timing
  - Bar/beat/subdivision assignment
  - Score metadata construction
"""
from __future__ import annotations

import logging
import math
import uuid
from typing import Any, Dict, List, Optional

import librosa
import numpy as np

from .transcriber import DrumEvent, INSTRUMENTS

logger = logging.getLogger(__name__)

DEFAULT_SUBDIVISIONS = 4  # 16th-note grid


def _estimate_bpm(events: List[DrumEvent],
                  drum_stem_path: str) -> float:
    """
    Estimate BPM from the drum stem using madmom's RNNBeatProcessor,
    falling back to librosa beat tracking if madmom is unavailable.
    """
    try:
        import madmom
        from madmom.features.beats import RNNBeatProcessor, BeatTrackingProcessor

        proc = RNNBeatProcessor()(drum_stem_path)
        beats = BeatTrackingProcessor(fps=100)(proc)
        if len(beats) >= 2:
            intervals = np.diff(beats)
            median_interval = float(np.median(intervals))
            if median_interval > 0:
                return round(60.0 / median_interval, 1)
    except Exception as exc:
        logger.warning("madmom BPM estimation failed (%s); falling back to librosa.", exc)

    # librosa fallback
    y, sr = librosa.load(drum_stem_path, sr=22_050, mono=True)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    return float(round(float(np.atleast_1d(tempo)[0]), 1))


def _snap_to_grid(time_sec: float,
                  bpm: float,
                  subdivisions: int = DEFAULT_SUBDIVISIONS
                  ) -> tuple[int, int, int]:
    """
    Return (bar, beat, subdivision) for a time position.
    All values are 1-indexed.
    """
    beat_duration = 60.0 / bpm
    subdiv_duration = beat_duration / subdivisions
    beats_per_bar = 4

    total_subdivisions = time_sec / subdiv_duration
    total_subdivisions_int = int(round(total_subdivisions))

    beat_abs = total_subdivisions_int // subdivisions
    subdiv = (total_subdivisions_int % subdivisions) + 1
    bar = (beat_abs // beats_per_bar) + 1
    beat = (beat_abs % beats_per_bar) + 1

    return bar, beat, subdiv


def build_score(events: List[DrumEvent],
                drum_stem_path: str,
                title: str = "Untitled",
                bpm: Optional[float] = None) -> Dict[str, Any]:
    """
    Build the full DrumScore JSON dict from a list of DrumEvents.

    Parameters
    ----------
    events : list of DrumEvent
    drum_stem_path : str
        Path to drum stem (used for duration + BPM estimation).
    title : str
        Song title for metadata.
    bpm : float, optional
        Pre-computed BPM; estimated if not provided.

    Returns
    -------
    dict
        DrumScore JSON-serialisable dict.
    """
    if not events:
        logger.warning("No drum events to format.")

    # ── BPM ──────────────────────────────────────────────────────────────────
    if bpm is None or bpm <= 0:
        logger.info("Estimating BPM …")
        bpm = _estimate_bpm(events, drum_stem_path)
    logger.info("BPM: %.1f", bpm)

    # ── Duration ─────────────────────────────────────────────────────────────
    import soundfile as sf
    info = sf.info(drum_stem_path)
    duration_sec = float(info.duration)

    beats_per_bar = 4
    beat_duration = 60.0 / bpm
    total_bars = math.ceil(duration_sec / (beat_duration * beats_per_bar))

    # ── Events ───────────────────────────────────────────────────────────────
    formatted_events = []
    for ev in sorted(events, key=lambda e: e.time_sec):
        bar, beat, subdiv = _snap_to_grid(ev.time_sec, bpm,
                                           DEFAULT_SUBDIVISIONS)
        formatted_events.append({
            "id": ev.id,
            "instrument": ev.instrument,
            "time_sec": round(ev.time_sec, 4),
            "bar": bar,
            "beat": beat,
            "subdivision": subdiv,
            "duration_sec": ev.duration_sec,
            "velocity": ev.velocity,
            "confidence": round(ev.confidence, 3),
        })

    return {
        "meta": {
            "title": title,
            "bpm": bpm,
            "time_signature": [4, 4],
            "subdivisions_per_beat": DEFAULT_SUBDIVISIONS,
            "total_bars": total_bars,
            "duration_sec": round(duration_sec, 3),
        },
        "instruments": INSTRUMENTS,
        "events": formatted_events,
    }
