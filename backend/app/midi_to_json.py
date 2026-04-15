"""Convert drum MIDI files to benchmark-friendly JSON."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


PITCH_TO_INSTRUMENT = {
    35: "kick",
    36: "kick",
    37: "rim",
    38: "snare",
    40: "snare",
    41: "tom_lo",
    43: "tom_lo",
    42: "hihat_closed",
    44: "hihat_closed",
    45: "tom_mid",
    47: "tom_mid",
    46: "hihat_open",
    48: "tom_hi",
    50: "tom_hi",
    49: "crash",
    52: "crash",
    55: "crash",
    57: "crash",
    51: "ride",
    53: "ride",
    59: "ride",
    54: "tambourine",
    56: "cowbell",
}

DEFAULT_TEMPO_US_PER_QUARTER = 500_000
PERCUSSION_CHANNEL = 9


@dataclass(frozen=True)
class MidiEvent:
    tick: int
    kind: str
    data: Tuple[int, ...]


def _read_uint16(data: bytes, offset: int) -> Tuple[int, int]:
    return int.from_bytes(data[offset:offset + 2], "big"), offset + 2


def _read_uint32(data: bytes, offset: int) -> Tuple[int, int]:
    return int.from_bytes(data[offset:offset + 4], "big"), offset + 4


def _read_varlen(data: bytes, offset: int) -> Tuple[int, int]:
    value = 0
    while True:
        byte = data[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if not (byte & 0x80):
            return value, offset


def _parse_track(chunk: bytes) -> List[MidiEvent]:
    events: List[MidiEvent] = []
    offset = 0
    tick = 0
    running_status: int | None = None

    while offset < len(chunk):
        delta, offset = _read_varlen(chunk, offset)
        tick += delta

        status = chunk[offset]
        if status < 0x80:
            if running_status is None:
                raise ValueError("Running status encountered before any status byte")
            status = running_status
        else:
            offset += 1
            running_status = status if status < 0xF0 else None

        if status == 0xFF:
            meta_type = chunk[offset]
            offset += 1
            length, offset = _read_varlen(chunk, offset)
            payload = chunk[offset:offset + length]
            offset += length
            if meta_type == 0x51 and length == 3:
                tempo = int.from_bytes(payload, "big")
                events.append(MidiEvent(tick=tick, kind="tempo", data=(tempo,)))
            continue

        if status in (0xF0, 0xF7):
            length, offset = _read_varlen(chunk, offset)
            offset += length
            continue

        event_type = status & 0xF0
        channel = status & 0x0F

        if event_type in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
            data1 = chunk[offset]
            data2 = chunk[offset + 1]
            offset += 2
        elif event_type in (0xC0, 0xD0):
            data1 = chunk[offset]
            data2 = 0
            offset += 1
        else:
            raise ValueError(f"Unsupported MIDI status byte: 0x{status:02X}")

        if event_type == 0x90 and data2 > 0:
            events.append(MidiEvent(tick=tick, kind="note_on", data=(channel, data1, data2)))

    return events


def _parse_midi(path: Path) -> Tuple[int, List[MidiEvent]]:
    data = path.read_bytes()
    offset = 0

    if data[offset:offset + 4] != b"MThd":
        raise ValueError(f"{path} is not a valid MIDI file")
    offset += 4

    header_len, offset = _read_uint32(data, offset)
    header = data[offset:offset + header_len]
    offset += header_len

    midi_format, header_offset = _read_uint16(header, 0)
    n_tracks, header_offset = _read_uint16(header, header_offset)
    division, _ = _read_uint16(header, header_offset)
    if division & 0x8000:
        raise ValueError("SMPTE time division is not supported")

    ticks_per_quarter = division
    events: List[MidiEvent] = []

    for _ in range(n_tracks):
        if data[offset:offset + 4] != b"MTrk":
            raise ValueError("Invalid MIDI track chunk")
        offset += 4
        track_len, offset = _read_uint32(data, offset)
        track_data = data[offset:offset + track_len]
        offset += track_len
        events.extend(_parse_track(track_data))

    if midi_format not in (0, 1):
        raise ValueError(f"Unsupported MIDI format: {midi_format}")

    return ticks_per_quarter, sorted(events, key=lambda event: (event.tick, event.kind))


def _build_tempo_map(events: Iterable[MidiEvent]) -> List[Tuple[int, int]]:
    tempo_map = [(0, DEFAULT_TEMPO_US_PER_QUARTER)]
    seen = {0}
    for event in events:
        if event.kind != "tempo":
            continue
        tempo = event.data[0]
        if event.tick in seen:
            tempo_map = [(tick, value) if tick != event.tick else (tick, tempo) for tick, value in tempo_map]
        else:
            tempo_map.append((event.tick, tempo))
            seen.add(event.tick)
    return sorted(tempo_map, key=lambda item: item[0])


def _tick_to_seconds(tick: int, ticks_per_quarter: int, tempo_map: List[Tuple[int, int]]) -> float:
    elapsed = 0.0
    current_tick, current_tempo = tempo_map[0]

    for next_tick, next_tempo in tempo_map[1:]:
        if tick <= next_tick:
            delta_ticks = tick - current_tick
            return elapsed + (delta_ticks / ticks_per_quarter) * (current_tempo / 1_000_000.0)
        delta_ticks = next_tick - current_tick
        elapsed += (delta_ticks / ticks_per_quarter) * (current_tempo / 1_000_000.0)
        current_tick, current_tempo = next_tick, next_tempo

    delta_ticks = tick - current_tick
    return elapsed + (delta_ticks / ticks_per_quarter) * (current_tempo / 1_000_000.0)


def convert_midi(path: Path, prefer_channel_10: bool = True) -> Dict:
    ticks_per_quarter, events = _parse_midi(path)
    tempo_map = _build_tempo_map(events)

    note_events = [event for event in events if event.kind == "note_on"]
    if prefer_channel_10 and any(event.data[0] == PERCUSSION_CHANNEL for event in note_events):
        note_events = [event for event in note_events if event.data[0] == PERCUSSION_CHANNEL]

    output_events = []
    for event in note_events:
        _, pitch, velocity = event.data
        instrument = PITCH_TO_INSTRUMENT.get(pitch)
        if instrument is None:
            continue
        output_events.append(
            {
                "instrument": instrument,
                "time_sec": round(_tick_to_seconds(event.tick, ticks_per_quarter, tempo_map), 4),
                "velocity": velocity,
                "pitch": pitch,
            }
        )

    output_events.sort(key=lambda item: (item["time_sec"], item["instrument"], item["pitch"]))
    bpm = round(60_000_000.0 / tempo_map[0][1], 2)
    duration_sec = round(
        _tick_to_seconds(max((event.tick for event in note_events), default=0), ticks_per_quarter, tempo_map),
        3,
    )

    return {
        "meta": {
            "title": path.stem,
            "source_file": str(path),
            "bpm": bpm,
            "duration_sec": duration_sec,
            "ticks_per_quarter": ticks_per_quarter,
            "exporter": "midi_to_json",
        },
        "events": output_events,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert drum MIDI to DrumScore JSON")
    parser.add_argument("input", help="Path to .mid or .midi")
    parser.add_argument("--output", help="Destination .json path")
    parser.add_argument(
        "--all-channels",
        action="store_true",
        help="Do not restrict to channel 10 even if percussion notes exist there",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_suffix(".ground_truth.json")
    converted = convert_midi(input_path, prefer_channel_10=not args.all_channels)
    output_path.write_text(json.dumps(converted, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(converted['events'])} events -> {output_path}")


if __name__ == "__main__":
    main()
