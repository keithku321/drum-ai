"""Step 3: format transcribed events into DrumScore JSON and MIDI."""

from __future__ import annotations

import io
import math
import uuid
from typing import List, Tuple

from .transcriber import DrumEvent, INSTRUMENTS


def _time_to_grid(
    time_sec: float,
    bpm: float,
    time_sig_num: int = 4,
    subdivisions: int = 4,
) -> Tuple[int, int, int]:
    beat_dur = 60.0 / bpm if bpm > 0 else 0.5
    sub_dur = beat_dur / subdivisions
    total_subs = int(round(time_sec / sub_dur))

    subs_per_bar = time_sig_num * subdivisions
    bar = (total_subs // subs_per_bar) + 1
    beat_in_bar = ((total_subs // subdivisions) % time_sig_num) + 1
    sub = (total_subs % subdivisions) + 1
    return bar, beat_in_bar, sub


def build_drum_score(
    events: List[DrumEvent],
    bpm: float,
    duration_sec: float,
    title: str = "Untitled",
    time_sig: Tuple[int, int] = (4, 4),
    subdivisions: int = 4,
    source_file: str = "",
) -> dict:
    time_sig_num, _ = time_sig
    beat_dur = 60.0 / bpm if bpm > 0 else 0.5
    bar_dur = beat_dur * time_sig_num
    total_bars = max(1, math.ceil(duration_sec / bar_dur))

    instruments = {
        key: {
            "label": str(value["label"]),
            "midi_note": int(value["midi_note"]),
            "color": str(value["color"]),
        }
        for key, value in INSTRUMENTS.items()
    }

    event_list = []
    for event in events:
        bar, beat, sub = _time_to_grid(event.time_sec, bpm, time_sig_num, subdivisions)
        event_list.append(
            {
                "id": event.id or f"evt_{uuid.uuid4().hex[:10]}",
                "instrument": event.instrument,
                "time_sec": round(event.time_sec, 4),
                "bar": bar,
                "beat": beat,
                "subdivision": sub,
                "duration_sec": round(event.duration_sec, 4),
                "velocity": event.velocity,
                "confidence": event.confidence,
            }
        )

    return {
        "meta": {
            "title": title,
            "bpm": round(bpm, 2),
            "time_signature": list(time_sig),
            "subdivisions_per_beat": subdivisions,
            "total_bars": total_bars,
            "duration_sec": round(duration_sec, 3),
            "source_file": source_file,
        },
        "instruments": instruments,
        "events": event_list,
    }


def export_midi(drum_score: dict) -> bytes:
    try:
        import pretty_midi
    except ImportError as exc:
        raise RuntimeError("pretty_midi is required for MIDI export") from exc

    bpm = drum_score["meta"]["bpm"]
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    drum_track = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")

    for event in drum_score["events"]:
        instrument_key = event["instrument"]
        instrument_info = drum_score["instruments"].get(instrument_key, {})
        note_num = instrument_info.get("midi_note", 38)
        start = event["time_sec"]
        end = start + event.get("duration_sec", 0.04)
        velocity = event.get("velocity", 80)

        drum_track.notes.append(
            pretty_midi.Note(
                velocity=int(velocity),
                pitch=int(note_num),
                start=float(start),
                end=float(end),
            )
        )

    midi.instruments.append(drum_track)
    buf = io.BytesIO()
    midi.write(buf)
    return buf.getvalue()
