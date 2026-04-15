"""Convert MuseScore drum scores (.mscz/.mscx) to benchmark-friendly JSON."""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


DURATION_MAP = {
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
    "64th": 0.0625,
}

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
}


@dataclass
class ScoreEvent:
    instrument: str
    quarter_pos: float
    time_sec: float = 0.0


def _read_score_xml(path: Path) -> ET.Element:
    if path.suffix.lower() == ".mscx":
        return ET.parse(path).getroot()

    if path.suffix.lower() != ".mscz":
        raise ValueError(f"Unsupported file type: {path.suffix}")

    with zipfile.ZipFile(path, "r") as zf:
        mscx_names = [name for name in zf.namelist() if name.lower().endswith(".mscx")]
        if not mscx_names:
            raise ValueError(f"No .mscx payload found in {path}")
        with zf.open(mscx_names[0]) as handle:
            return ET.parse(handle).getroot()


def _fraction_to_quarters(text: str) -> float:
    num, den = text.split("/", 1)
    return float(num) * 4.0 / float(den)


def _duration_in_quarters(node: ET.Element, default_measure_quarters: float) -> float:
    duration_type = (node.findtext("durationType") or "").strip()
    if duration_type == "measure":
        duration_text = node.findtext("duration")
        return _fraction_to_quarters(duration_text) if duration_text else default_measure_quarters

    if duration_type not in DURATION_MAP:
        duration_text = node.findtext("duration")
        if duration_text:
            return _fraction_to_quarters(duration_text)
        raise ValueError(f"Unsupported durationType: {duration_type}")

    base = DURATION_MAP[duration_type]
    dots = int(node.findtext("dots") or "0")
    multiplier = sum(0.5**index for index in range(dots + 1))
    return base * multiplier


def _infer_instrument_from_name(name: str) -> Optional[str]:
    lowered = name.lower()
    if "side stick" in lowered or "rim" in lowered:
        return "rim"
    if "bass" in lowered or "kick" in lowered:
        return "kick"
    if "snare" in lowered:
        return "snare"
    if "pedal hi-hat" in lowered or "closed" in lowered:
        return "hihat_closed"
    if "open" in lowered and "hi-hat" in lowered:
        return "hihat_open"
    if "hi-hat" in lowered:
        return "hihat_closed"
    if "floor tom" in lowered:
        return "tom_lo"
    if "mid tom" in lowered or "中低" in name or "低）" in name:
        return "tom_mid"
    if "high tom" in lowered or "高" in name:
        return "tom_hi"
    if "tom" in lowered:
        return "tom_mid"
    if "ride" in lowered:
        return "ride"
    if "crash" in lowered or "splash" in lowered or "chinese" in lowered or "碎音鈸" in name:
        return "crash"
    return None


def _build_pitch_map(root: ET.Element) -> Dict[int, Optional[str]]:
    pitch_map: Dict[int, Optional[str]] = {}
    for drum in root.findall(".//Part/Instrument/Drum"):
        pitch = int(drum.attrib["pitch"])
        instrument = PITCH_TO_INSTRUMENT.get(pitch)
        if instrument is None:
            instrument = _infer_instrument_from_name(drum.findtext("name") or "")
        pitch_map[pitch] = instrument
    return pitch_map


def _find_drum_staff_id(root: ET.Element) -> str:
    for part in root.findall(".//Part"):
        instrument = part.find("Instrument")
        staff = part.find("Staff")
        is_drum_part = False

        if instrument is not None:
            instrument_id = (instrument.findtext("instrumentId") or "").strip().lower()
            if instrument.findtext("useDrumset") == "1" or instrument_id.startswith("drum."):
                is_drum_part = True

        if not is_drum_part and staff is not None:
            staff_type = staff.find("StaffType")
            if staff_type is not None and (staff_type.attrib.get("group") or "").strip().lower() == "percussion":
                is_drum_part = True

        if not is_drum_part:
            continue

        if staff is not None and "id" in staff.attrib:
            return staff.attrib["id"]

        if "id" in part.attrib:
            return part.attrib["id"]
    raise ValueError("No drum staff found in MuseScore file")


def _collect_events(root: ET.Element) -> Tuple[List[ScoreEvent], List[Tuple[float, float]], float]:
    staff_id = _find_drum_staff_id(root)
    pitch_map = _build_pitch_map(root)
    # MuseScore 4.0.x duplicates the Staff id: one inside <Part> (no measures,
    # just instrument definitions) and one at the Score level (actual notes).
    # findall + picking the one with Measure children handles both old and new formats.
    staff = None
    for candidate in root.findall(f".//Staff[@id='{staff_id}']"):
        if candidate.findall("Measure"):
            staff = candidate
            break
    if staff is None:
        raise ValueError(f"Staff id {staff_id} not found (or has no Measure elements)")

    current_sig_n = 4
    current_sig_d = 4
    measure_start = 0.0
    tempo_events: List[Tuple[float, float]] = []
    score_events: List[ScoreEvent] = []

    for measure in staff.findall("Measure"):
        measure_quarters = (
            _fraction_to_quarters(measure.attrib["len"])
            if "len" in measure.attrib
            else current_sig_n * 4.0 / current_sig_d
        )

        for voice in measure.findall("voice"):
            voice_offset = 0.0
            for child in list(voice):
                tag = child.tag
                if tag == "TimeSig":
                    sig_n = child.findtext("sigN")
                    sig_d = child.findtext("sigD")
                    if sig_n and sig_d:
                        current_sig_n = int(sig_n)
                        current_sig_d = int(sig_d)
                    continue
                if tag == "Tempo":
                    tempo_value = child.findtext("tempo")
                    if tempo_value:
                        tempo_events.append((measure_start + voice_offset, float(tempo_value)))
                    continue
                if tag not in {"Chord", "Rest"}:
                    continue

                duration = _duration_in_quarters(child, measure_quarters)

                if tag == "Chord":
                    onset = measure_start + voice_offset
                    for note in child.findall("Note"):
                        pitch_text = note.findtext("pitch")
                        if not pitch_text:
                            continue
                        pitch = int(pitch_text)
                        instrument = pitch_map.get(pitch) or PITCH_TO_INSTRUMENT.get(pitch)
                        if instrument is None:
                            continue
                        score_events.append(ScoreEvent(instrument=instrument, quarter_pos=onset))

                voice_offset += duration

        measure_start += measure_quarters

    if not tempo_events:
        tempo_events = [(0.0, 2.0)]

    tempo_events = sorted(tempo_events, key=lambda item: item[0])
    if tempo_events[0][0] > 0:
        tempo_events.insert(0, (0.0, 2.0))

    return score_events, tempo_events, measure_start


def _quarter_to_seconds(position: float, tempo_events: List[Tuple[float, float]]) -> float:
    elapsed = 0.0
    current_pos, current_qps = tempo_events[0]

    if current_pos > 0:
        elapsed += current_pos / current_qps

    for next_pos, next_qps in tempo_events[1:]:
        if position <= next_pos:
            return elapsed + (position - current_pos) / current_qps
        elapsed += (next_pos - current_pos) / current_qps
        current_pos, current_qps = next_pos, next_qps

    return elapsed + (position - current_pos) / current_qps


def convert_musescore(path: Path) -> dict:
    root = _read_score_xml(path)
    events, tempo_events, total_quarters = _collect_events(root)

    for event in events:
        event.time_sec = round(_quarter_to_seconds(event.quarter_pos, tempo_events), 4)

    output_events = [
        {"instrument": event.instrument, "time_sec": event.time_sec}
        for event in sorted(events, key=lambda item: (item.time_sec, item.instrument))
    ]

    bpm = round(float(tempo_events[0][1] * 60.0), 2)
    total_duration_sec = round(_quarter_to_seconds(total_quarters, tempo_events), 3)
    return {
        "meta": {
            "title": path.stem,
            "source_file": str(path),
            "bpm": bpm,
            "duration_sec": total_duration_sec,
            "exporter": "musescore_to_json",
        },
        "events": output_events,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert MuseScore drum score to JSON")
    parser.add_argument("input", help="Path to .mscz or .mscx")
    parser.add_argument("--output", help="Destination .json path")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_suffix(".ground_truth.json")

    converted = convert_musescore(input_path)
    output_path.write_text(json.dumps(converted, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(converted['events'])} events -> {output_path}")


if __name__ == "__main__":
    main()
